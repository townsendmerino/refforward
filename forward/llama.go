// Package forward is a reference implementation of the Llama-family decoder
// forward pass, in float64 and plain loops, over Hugging Face checkpoints.
//
// It exists to be trusted, not to be fast: each step is written the way a paper or
// the Hugging Face modeling code states it, so a reader can check it line by line,
// and it shares no code with any engine it is used to check. Weights stay in their
// stored dtype (F32, BF16 or F16) and are converted to float64 a row at a time, which
// is exact, so the only rounding is float64 arithmetic. Every floating-point product
// feeding +, -, += or -= is wrapped in float64(...) to forbid compiler FMA fusion,
// and all transcendental functions go through internal/fmath so outputs are
// bit-identical on every architecture (see docs/plan.md).
//
// Supported decoder families are llama, qwen2, qwen3, mistral (full and sliding
// window), phi3, internlm2, internlm3, dense granite, smollm3, ministral3, olmo3,
// spark2_5, the text decoders of glm_ocr, qwen2_5_vl, and qwen3_vl, cohere,
// cohere2, gpt2, plus sparse MoE decoders mixtral, qwen2_moe, qwen3_moe,
// glm4_moe, flint, llama4 (text), and laguna. Family differences map onto shared,
// named mechanisms on llamaLayer: fused, grouped, or zero-copy transposed Conv1D
// views (phi3, internlm2, spark2_5, glm_ocr, gpt2, llama4), learned absolute
// position embeddings (gpt2), per-layer query head counts (laguna), per-layer
// sliding-window and chunked causal masks (mistral, ministral3, olmo3, smollm3,
// qwen3, spark2_5, qwen2_5_vl, cohere2, mixtral, qwen2_moe, qwen3_moe, flint,
// llama4, laguna), learned per-head attention sinks (flint), per-layer RoPE
// on/off (smollm3, cohere2, flint, llama4 NoPE; gpt2), partial RoPE on a prefix
// of head_dim (spark2_5, glm_ocr, glm4_moe, laguna), YaRN inverse frequencies
// and attention scaling (ministral3, olmo3, laguna), GPT-J/complex pairwise RoPE
// (cohere, cohere2, llama4) and three-stream M-RoPE in chunked (qwen2_5_vl),
// interleaved (qwen3_vl), and pairwise (glm_ocr) layouts, per-head (qwen3,
// qwen3_vl, qwen3_moe, glm4_moe, flint, laguna), whole-vector (olmo3), and
// post-RoPE parameter-free L2 (llama4) QK-norm, RMSNorm vs LayerNorm with bias
// (gpt2) or bias-free LayerNorm (cohere, cohere2), post-only (olmo3), 4-norm
// sandwich (glm_ocr), and parallel attn+MLP (cohere, cohere2) norm placement,
// per-head sigmoid (spark2_5) and per-head/per-element softplus (laguna)
// attention output gating, exact-erf GeGLU (spark2_5) and non-gated tanh-GELU
// MLP (gpt2), sparse MoE FFN with shared routing/dispatch (softmax or sigmoid
// top-k, optional renormalization, logit softcap, e_score_correction_bias,
// group-limited top-k, routed scaling factor, input-weighted routing, and
// ungated or sigmoid-gated shared experts), position-dependent query scaling
// (ministral3, llama4 NoPE temperature tuning), Granite scalar multipliers, and
// Cohere logit_scale.
package forward

import (
	"fmt"
	"time"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

// llamaLayer holds one decoder layer's weights and per-layer attention/RoPE
// settings in the common causal decoder shape. Optional norms and biases are
// nil when unused. Matrices are views into the checkpoint, never copies.
type llamaLayer struct {
	attnPreNorm        []float64 // pre-attention norm weight (NormPre, NormSandwich, NormParallel)
	attnPreNormBias    []float64 // optional pre-attention LayerNorm bias (GPT-2 ln_1)
	attnPostNorm       []float64 // post-attention RMSNorm before residual add (NormPostOnly, NormSandwich)
	qWeight            weightMatrix
	qBias              []float64
	kWeight            weightMatrix
	kBias              []float64
	vWeight            weightMatrix
	vBias              []float64
	oWeight            weightMatrix
	oBias              []float64
	attnGateWeight     weightMatrix       // attention output gate (Spark 2.5 / Laguna g_proj)
	attnGateAct        config.AttnGateAct // AttnGateNone when unused
	attnGatePerElement bool               // true for Laguna per-element gating ([qDim, hidden])
	attnSinks          []float64          // optional per-head learned softmax sink logits (Flint)
	qNorm              []float64          // optional QK-RMSNorm on Q ([head_dim] or [qDim])
	kNorm              []float64          // optional QK-RMSNorm on K ([head_dim] or [kvDim])
	mlpPreNorm         []float64          // pre-MLP norm weight (NormPre, NormSandwich)
	mlpPreNormBias     []float64          // optional pre-MLP LayerNorm bias (GPT-2 ln_2)
	mlpPostNorm        []float64          // post-MLP RMSNorm before residual add (NormPostOnly, NormSandwich)
	gateWeight         weightMatrix
	upWeight           weightMatrix // up_proj for gated MLP, or c_fc for non-gated MLP (GPT-2)
	upBias             []float64    // optional bias for up/c_fc (GPT-2)
	downWeight         weightMatrix
	downBias           []float64        // optional bias for down/c_proj (GPT-2)
	moe                *decoderMoELayer // non-nil on sparse MoE layers

	numHeads       int                // per-layer query head count (Laguna supports varying head counts)
	slidingWindow  int                // 0 means no sliding-window restriction
	chunkSize      int                // 0 means no chunked-attention restriction (Llama 4)
	useRoPE        bool               // false skips RoPE on this layer (SmolLM3/Cohere2/Flint/Llama 4 NoPE, GPT-2)
	invFreq        []float64          // per-layer RoPE inverse frequencies (len = rotaryDim/2)
	ropeAttnFactor float64            // cos/sin multiplier (1.0 except YaRN)
	mropeLayout    config.MRoPELayout // 1D NeoX, 1D/3-stream pairwise (GPT-J/GLM-OCR/Llama 4), or chunked/interleaved M-RoPE
	mropeStreams   []int              // per-pair position stream (0=T, 1=H, 2=W); nil for 1D RoPE
}

// Model holds a loaded decoder checkpoint with weight matrices backed by raw
// safetensors views and small 1D vectors (norms, biases) decoded to float64.
type Model struct {
	cfg           config.Llama
	store         *safetensors.Store
	embedTokens   safetensors.View
	posEmbed      safetensors.View // learned absolute position embeddings (GPT-2 wpe)
	layers        []llamaLayer
	finalNorm     []float64
	finalNormBias []float64 // optional final LayerNorm bias (GPT-2 ln_f)
	lmHead        weightMatrix
	closed        bool // weight views point into unmapped memory once set
}

// Config returns the resolved model configuration.
func (m *Model) Config() config.Llama {
	return m.cfg
}

// LastLogits runs a full-sequence causal forward pass on inputIDs and returns
// the last position's vocabulary logits.
func (m *Model) LastLogits(inputIDs []int) ([]float64, error) {
	return m.LastLogitsWithProgress(inputIDs, nil)
}

// LastLogitsWithProgress is like LastLogits, invoking onProgress (if non-nil)
// after each layer and once the forward pass completes.
func (m *Model) LastLogitsWithProgress(inputIDs []int, onProgress ProgressFunc) ([]float64, error) {
	return m.lastLogits(inputIDs, 1, 1, time.Now(), onProgress)
}

// LastLogitsWithPositions runs a full-sequence causal forward pass on inputIDs
// using explicit three-stream (temporal, height, width) position IDs for each
// token. For 1D-RoPE models, stream 0 is used; for M-RoPE models, each rotary
// frequency pair reads its assigned stream.
func (m *Model) LastLogitsWithPositions(inputIDs []int, positions [][3]int) ([]float64, error) {
	if m.closed {
		return nil, fmt.Errorf("model is closed")
	}
	if len(inputIDs) == 0 {
		return nil, fmt.Errorf("inputIDs must be non-empty")
	}
	if len(positions) != len(inputIDs) {
		return nil, fmt.Errorf("positions length (%d) != inputIDs length (%d)", len(positions), len(inputIDs))
	}
	x, err := m.embed(inputIDs)
	if err != nil {
		return nil, err
	}
	return m.forwardEmbeds(x, positions, 1, 1, time.Now(), nil)
}

// defaultPositions builds scalar positions [pos, pos, pos] for a text-only
// sequence where temporal, height, and width streams all equal the token index.
func defaultPositions(seqLen int) [][3]int {
	pos := make([][3]int, seqLen)
	for i := range seqLen {
		pos[i] = [3]int{i, i, i}
	}
	return pos
}

// lastLogits runs one full-sequence forward pass on text token IDs and returns
// the logits for the token that would follow the last input.
func (m *Model) lastLogits(inputIDs []int, step, totalSteps int, start time.Time, onProgress ProgressFunc) ([]float64, error) {
	if m.closed {
		return nil, fmt.Errorf("model is closed")
	}
	if len(inputIDs) == 0 {
		return nil, fmt.Errorf("inputIDs must be non-empty")
	}
	x, err := m.embed(inputIDs)
	if err != nil {
		return nil, err
	}
	return m.forwardEmbeds(x, defaultPositions(len(inputIDs)), step, totalSteps, start, onProgress)
}

// forwardEmbeds runs the decoder stack over pre-embedded hidden states x and
// explicit 3-stream positions, returning the last position's vocabulary logits.
// step and totalSteps only label progress events; start is when the enclosing
// call began, for their Elapsed field.
//
// The pass runs one layer at a time over the whole sequence. Each layer applies
// pre-norm (NormPre: pre norms set, post norms nil), post-only norm (NormPostOnly:
// pre norms nil, post norms set), or a 4-norm sandwich (NormSandwich: all four
// norms set):
//
//	for each layer:
//	    x += ResidualMultiplier * normIf(attention(normIf(x, attnPreNorm)), attnPostNorm)
//	    x += ResidualMultiplier * normIf(mlp(normIf(x, mlpPreNorm)), mlpPostNorm)
//	logits = lmHead(rmsNorm(x[last])) / LogitsScaling
//
// The scalars are 1.0 for every family except granite (see config.Llama).
func (m *Model) forwardEmbeds(x [][]float64, positions [][3]int, step, totalSteps int, start time.Time, onProgress ProgressFunc) ([]float64, error) {
	if m.closed {
		return nil, fmt.Errorf("model is closed")
	}
	seqLen := len(x)
	if seqLen == 0 {
		return nil, fmt.Errorf("input sequence must be non-empty")
	}
	if len(positions) != seqLen {
		return nil, fmt.Errorf("positions length (%d) != sequence length (%d)", len(positions), seqLen)
	}
	if m.cfg.LearnedPosEmbed {
		if err := m.addLearnedPosEmbed(x, positions); err != nil {
			return nil, err
		}
	}
	// Dynamic NTK scaling only changes the RoPE base once the sequence outgrows the
	// trained context, so inside that window it is plain RoPE. Past it, refuse rather
	// than silently produce unscaled positions.
	for _, lc := range m.cfg.Layers {
		if lc.UseRoPE && lc.RoPE.Type == "dynamic" && seqLen > m.cfg.MaxPositionEmbeddings {
			return nil, fmt.Errorf("dynamic NTK RoPE for seq_len=%d > max_position_embeddings=%d is not implemented", seqLen, m.cfg.MaxPositionEmbeddings)
		}
	}
	emit := func(kind ProgressKind, layer int) {
		if onProgress != nil {
			onProgress(Progress{
				Kind: kind, Step: step, TotalSteps: totalSteps,
				Layer: layer, TotalLayers: len(m.layers),
				SeqLen: seqLen, Elapsed: time.Since(start),
			})
		}
	}

	for l := range m.layers {
		layer := &m.layers[l]
		if m.cfg.NormPlacement == config.NormParallel {
			// Parallel attention + MLP sharing one input_layernorm (Cohere, Cohere2):
			// hidden = residual + attn(norm(residual)) + mlp(norm(residual)).
			h := m.normIf(x, layer.attnPreNorm, layer.attnPreNormBias)
			attnOut := m.attention(layer, h, positions)
			mlpOut := m.mlp(layer, h)
			addScaled(x, attnOut, m.cfg.ResidualMultiplier)
			addScaled(x, mlpOut, m.cfg.ResidualMultiplier)
		} else {
			attnOut := m.attention(layer, m.normIf(x, layer.attnPreNorm, layer.attnPreNormBias), positions)
			addScaled(x, m.normIf(attnOut, layer.attnPostNorm, nil), m.cfg.ResidualMultiplier)
			mlpOut := m.mlp(layer, m.normIf(x, layer.mlpPreNorm, layer.mlpPreNormBias))
			addScaled(x, m.normIf(mlpOut, layer.mlpPostNorm, nil), m.cfg.ResidualMultiplier)
		}
		emit(ProgressLayer, l+1)
	}

	// Only the last position's logits are needed, so the final norm and the LM head
	// (the largest matrix in a small model) run on one vector.
	finalHidden := m.applyNorm(x[seqLen-1], m.finalNorm, m.finalNormBias)
	logits := linear(finalHidden, m.lmHead, nil, m.cfg.VocabSize, m.cfg.HiddenSize)
	if m.cfg.LogitScale != 1.0 {
		for i := range logits {
			logits[i] *= m.cfg.LogitScale
		}
	}
	if m.cfg.LogitsScaling != 1.0 {
		for i := range logits {
			logits[i] /= m.cfg.LogitsScaling
		}
	}
	emit(ProgressStep, len(m.layers))
	return logits, nil
}

// addLearnedPosEmbed adds GPT-2's learned absolute position embedding row wpe[pos]
// to x[i] in place, using stream 0 of positions[i].
func (m *Model) addLearnedPosEmbed(x [][]float64, positions [][3]int) error {
	hSize := m.cfg.HiddenSize
	posRow := make([]float64, hSize)
	for i, p := range positions {
		pid := p[0]
		if pid < 0 || pid >= m.cfg.MaxPositionEmbeddings {
			return fmt.Errorf("position id %d at index %d out of range [0, %d)", pid, i, m.cfg.MaxPositionEmbeddings)
		}
		if err := m.posEmbed.DecodeFloat64(posRow, pid*hSize); err != nil {
			return fmt.Errorf("decode position embedding %d: %w", pid, err)
		}
		for d := range hSize {
			x[i][d] += posRow[d]
		}
	}
	return nil
}

// embed looks up each token's embedding row, decoding only the rows used, and
// applies EmbeddingMultiplier.
func (m *Model) embed(inputIDs []int) ([][]float64, error) {
	hSize := m.cfg.HiddenSize
	x := make([][]float64, len(inputIDs))
	for pos, id := range inputIDs {
		if id < 0 || id >= m.cfg.VocabSize {
			return nil, fmt.Errorf("token id %d at pos %d out of vocab range [0, %d)", id, pos, m.cfg.VocabSize)
		}
		row := make([]float64, hSize)
		if err := m.embedTokens.DecodeFloat64(row, id*hSize); err != nil {
			return nil, fmt.Errorf("decode embedding row %d: %w", id, err)
		}
		for i := range row {
			row[i] *= m.cfg.EmbeddingMultiplier
		}
		x[pos] = row
	}
	return x, nil
}

// applyNorm applies the model's configured normalization (RMSNorm, LayerNorm
// with bias, or bias-free LayerNorm) to a single vector.
func (m *Model) applyNorm(v, w, b []float64) []float64 {
	if m.cfg.NormKind == config.NormRMS {
		return rmsNorm(v, w, m.cfg.RMSNormEps)
	}
	return layerNorm(v, w, b, m.cfg.LayerNormEps)
}

// normIf applies the model's norm with weight w (and optional bias b) to every
// position when w is non-nil, or returns x unchanged when this norm slot is
// absent for the model's NormPlacement.
func (m *Model) normIf(x [][]float64, w, b []float64) [][]float64 {
	if w == nil {
		return x
	}
	out := make([][]float64, len(x))
	for pos := range x {
		out[pos] = m.applyNorm(x[pos], w, b)
	}
	return out
}

// attention is causal grouped-query self-attention over h, returning the output
// projection for every position.
//
// Query head hd reads key/value head hd/groupSize, so groups of consecutive query
// heads share one K/V head (groupSize 1 is ordinary multi-head attention). After
// projecting Q, K and V, the block applies optional QK-RMSNorm (per-head on
// Qwen3/Qwen3-VL, whole-vector on Olmo 3), optional per-layer RoPE (standard,
// partial, YaRN, or 3-stream M-RoPE; skipped on SmolLM3 NoPE layers), optional
// post-RoPE query scaling (Ministral 3), scaled dot-product attention over
// causalWindowStart(pos, slidingWindow)..pos inclusive, and optional head-wise
// sigmoid output gating (Spark 2.5) before the output projection.
func (m *Model) attention(layer *llamaLayer, h [][]float64, positions [][3]int) [][]float64 {
	seqLen := len(h)
	hSize := m.cfg.HiddenSize
	nHeads := layer.numHeads
	nKV := m.cfg.NumKeyValueHeads
	headDim := m.cfg.HeadDim
	qDim := nHeads * headDim
	kvDim := nKV * headDim
	groupSize := nHeads / nKV

	qs := linearBatch(h, layer.qWeight, layer.qBias, qDim, hSize)
	ks := linearBatch(h, layer.kWeight, layer.kBias, kvDim, hSize)
	vs := linearBatch(h, layer.vWeight, layer.vBias, kvDim, hSize)

	applyQKNorm(qs, layer.qNorm, m.cfg.QKNorm, nHeads, headDim, m.cfg.RMSNormEps)
	applyQKNorm(ks, layer.kNorm, m.cfg.QKNorm, nKV, headDim, m.cfg.RMSNormEps)

	if layer.useRoPE {
		for pos := range seqLen {
			applyRoPE(qs[pos], nHeads, headDim, positions[pos], layer.invFreq, layer.ropeAttnFactor, layer.mropeLayout, layer.mropeStreams)
			applyRoPE(ks[pos], nKV, headDim, positions[pos], layer.invFreq, layer.ropeAttnFactor, layer.mropeLayout, layer.mropeStreams)
		}
		if m.cfg.QKNorm == config.QKNormL2 {
			applyL2QKNorm(qs, nHeads, headDim, m.cfg.RMSNormEps)
			applyL2QKNorm(ks, nKV, headDim, m.cfg.RMSNormEps)
		}
	} else if m.cfg.AttnTempTuning {
		scaleNoPEQueries(qs, m.cfg.AttnTempFloorScale, m.cfg.AttnTempScale)
	}
	scaleQueriesByPosition(qs, m.cfg.AttnQueryBeta, m.cfg.AttnQueryOrigPos)

	attnOuts := make([][]float64, seqLen)
	for pos := range seqLen {
		attnOut := make([]float64, qDim)
		start := attnWindowStart(pos, layer.slidingWindow, layer.chunkSize)
		nKeys := pos - start + 1
		scores := make([]float64, nKeys)
		for hd := range nHeads {
			kvHead := hd / groupSize
			qHead := qs[pos][hd*headDim : (hd+1)*headDim]
			for k := range nKeys {
				t := start + k
				kHead := ks[t][kvHead*headDim : (kvHead+1)*headDim]
				scores[k] = dot(qHead, kHead) * m.cfg.AttentionScale
			}
			if layer.attnSinks != nil {
				softmaxWithSinkInPlace(scores, layer.attnSinks[hd])
			} else {
				softmaxInPlace(scores)
			}
			outHead := attnOut[hd*headDim : (hd+1)*headDim]
			for k := range nKeys {
				w := scores[k]
				t := start + k
				vHead := vs[t][kvHead*headDim : (kvHead+1)*headDim]
				for d := range headDim {
					outHead[d] += float64(w * vHead[d])
				}
			}
		}
		attnOuts[pos] = attnOut
	}
	if layer.attnGateAct != config.AttnGateNone {
		applyAttnOutputGate(attnOuts, h, layer.attnGateWeight, layer.attnGateAct, layer.attnGatePerElement, nHeads, headDim, hSize)
	}
	return linearBatch(attnOuts, layer.oWeight, layer.oBias, hSize, qDim)
}

// mlp is the feed-forward block: sparse MoE when layer.moe is set, a non-gated
// dense MLP down(act(up(h))) with optional biases (GPT-2), or a gated GLU MLP
// down(act(gate(h)) * up(h)) (SwiGLU for most families, exact-erf GeGLU for Spark 2.5).
func (m *Model) mlp(layer *llamaLayer, h [][]float64) [][]float64 {
	if layer.moe != nil {
		return m.moeMLP(layer.moe, h)
	}
	inter := m.cfg.IntermediateSize
	if m.cfg.NonGatedMLP {
		mids := linearBatch(h, layer.upWeight, layer.upBias, inter, m.cfg.HiddenSize)
		for pos := range mids {
			for i := range inter {
				mids[pos][i] = applyAct(mids[pos][i], m.cfg.HiddenAct)
			}
		}
		return linearBatch(mids, layer.downWeight, layer.downBias, m.cfg.HiddenSize, inter)
	}
	return evalGatedMLP(h, layer.gateWeight, layer.upWeight, layer.downWeight, m.cfg.HiddenSize, inter, m.cfg.HiddenAct)
}

// addScaled adds s*delta to x in place at every position: a residual connection.
func addScaled(x, delta [][]float64, s float64) {
	for pos := range x {
		for i := range x[pos] {
			x[pos][i] += float64(delta[pos][i] * s)
		}
	}
}
