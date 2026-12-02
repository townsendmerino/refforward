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
// Supported families are llama, qwen2, qwen3, mistral (full and sliding window),
// phi3, internlm2, internlm3, dense granite, smollm3, ministral3, olmo3, spark2_5,
// and the text decoders of glm_ocr, qwen2_5_vl, and qwen3_vl. Family differences
// map onto shared, named mechanisms on llamaLayer: fused or grouped QKV/MLP views
// (phi3, internlm2, spark2_5, glm_ocr), per-layer sliding-window causal masks
// (mistral, ministral3, olmo3, smollm3, qwen3, spark2_5, qwen2_5_vl), per-layer
// RoPE on/off (smollm3 NoPE), partial RoPE on a prefix of head_dim (spark2_5,
// glm_ocr), YaRN inverse frequencies and attention scaling (ministral3, olmo3),
// three-stream M-RoPE in chunked (qwen2_5_vl), interleaved (qwen3_vl), and
// pairwise (glm_ocr) layouts, per-head (qwen3, qwen3_vl) and whole-vector (olmo3)
// QK-RMSNorm, post-only (olmo3) and 4-norm sandwich (glm_ocr) norm placement,
// head-wise sigmoid attention output gating and exact-erf GeGLU (spark2_5),
// position-dependent query scaling (ministral3), and scalar multipliers (granite).
package forward

import (
	"fmt"
	"slices"
	"time"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

// ProgressKind identifies the granularity of a Progress event.
type ProgressKind int

const (
	// ProgressLayer is emitted after each transformer layer completes.
	ProgressLayer ProgressKind = iota
	// ProgressStep is emitted after each full-sequence forward pass completes.
	ProgressStep
)

// Progress describes forward-pass progress reported to an optional callback.
type Progress struct {
	Kind        ProgressKind
	Step        int           // 1-based forward pass index
	TotalSteps  int           // total forward passes in this call
	Layer       int           // 1-based layer index
	TotalLayers int           // total layers in the model
	SeqLen      int           // sequence length of the current forward pass
	Elapsed     time.Duration // elapsed time since the call began
}

// ProgressFunc is an optional callback invoked as forward passes progress.
type ProgressFunc func(Progress)

// llamaLayer holds one decoder layer's weights and per-layer attention/RoPE
// settings in the common Llama shape. Optional norms and biases are nil when
// unused. Matrices are views into the checkpoint, never copies.
type llamaLayer struct {
	attnPreNorm    []float64 // pre-attention RMSNorm (NormPre, NormSandwich)
	attnPostNorm   []float64 // post-attention RMSNorm before residual add (NormPostOnly, NormSandwich)
	qWeight        weightMatrix
	qBias          []float64
	kWeight        weightMatrix
	kBias          []float64
	vWeight        weightMatrix
	vBias          []float64
	oWeight        weightMatrix
	oBias          []float64
	attnGateWeight weightMatrix // head-wise sigmoid attention output gate (Spark 2.5 g_proj)
	hasAttnGate    bool
	qNorm          []float64 // optional QK-RMSNorm on Q ([head_dim] or [qDim])
	kNorm          []float64 // optional QK-RMSNorm on K ([head_dim] or [kvDim])
	mlpPreNorm     []float64 // pre-MLP RMSNorm (NormPre, NormSandwich)
	mlpPostNorm    []float64 // post-MLP RMSNorm before residual add (NormPostOnly, NormSandwich)
	gateWeight     weightMatrix
	upWeight       weightMatrix
	downWeight     weightMatrix

	slidingWindow  int                // 0 means full causal attention (0..pos)
	useRoPE        bool               // false skips RoPE on this layer (SmolLM3 NoPE)
	invFreq        []float64          // per-layer RoPE inverse frequencies (len = rotaryDim/2)
	ropeAttnFactor float64            // cos/sin multiplier (1.0 except YaRN)
	mropeLayout    config.MRoPELayout // 1D NeoX or chunked/interleaved/pairwise M-RoPE
	mropeStreams   []int              // per-pair position stream (0=T, 1=H, 2=W); nil for 1D RoPE
}

// Model holds a loaded decoder checkpoint with weight matrices backed by raw
// safetensors views and small 1D vectors (norms, biases) decoded to float64.
type Model struct {
	cfg         config.Llama
	store       *safetensors.Store
	embedTokens safetensors.View
	layers      []llamaLayer
	finalNorm   []float64
	lmHead      weightMatrix
	closed      bool // weight views point into unmapped memory once set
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
		attnOut := m.attention(layer, m.normIf(x, layer.attnPreNorm), positions)
		addScaled(x, m.normIf(attnOut, layer.attnPostNorm), m.cfg.ResidualMultiplier)
		mlpOut := m.mlp(layer, m.normIf(x, layer.mlpPreNorm))
		addScaled(x, m.normIf(mlpOut, layer.mlpPostNorm), m.cfg.ResidualMultiplier)
		emit(ProgressLayer, l+1)
	}

	// Only the last position's logits are needed, so the final norm and the LM head
	// (the largest matrix in a small model) run on one vector.
	finalHidden := rmsNorm(x[seqLen-1], m.finalNorm, m.cfg.RMSNormEps)
	logits := linear(finalHidden, m.lmHead, nil, m.cfg.VocabSize, m.cfg.HiddenSize)
	for i := range logits {
		logits[i] /= m.cfg.LogitsScaling
	}
	emit(ProgressStep, len(m.layers))
	return logits, nil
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

// normIf applies RMSNorm with weight w to every position when w is non-nil, or
// returns x unchanged when this norm slot is absent for the model's NormPlacement.
func (m *Model) normIf(x [][]float64, w []float64) [][]float64 {
	if w == nil {
		return x
	}
	out := make([][]float64, len(x))
	for pos := range x {
		out[pos] = rmsNorm(x[pos], w, m.cfg.RMSNormEps)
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
	nHeads := m.cfg.NumAttentionHeads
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
	}
	scaleQueriesByPosition(qs, m.cfg.AttnQueryBeta, m.cfg.AttnQueryOrigPos)

	attnOuts := make([][]float64, seqLen)
	for pos := range seqLen {
		attnOut := make([]float64, qDim)
		start := causalWindowStart(pos, layer.slidingWindow)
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
			softmaxInPlace(scores)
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
	if layer.hasAttnGate {
		applyHeadwiseOutputGate(attnOuts, h, layer.attnGateWeight, nHeads, headDim, hSize)
	}
	return linearBatch(attnOuts, layer.oWeight, layer.oBias, hSize, qDim)
}

// mlp is the gated feed-forward block: down(act(gate(h)) * up(h)), with SiLU
// (SwiGLU) for most families and exact-erf GELU (GeGLU) for Spark 2.5.
func (m *Model) mlp(layer *llamaLayer, h [][]float64) [][]float64 {
	inter := m.cfg.IntermediateSize
	gates := linearBatch(h, layer.gateWeight, nil, inter, m.cfg.HiddenSize)
	ups := linearBatch(h, layer.upWeight, nil, inter, m.cfg.HiddenSize)
	mids := make([][]float64, len(h))
	if m.cfg.HiddenAct == config.ActGELU {
		for pos := range h {
			mid := make([]float64, inter)
			for i := range inter {
				mid[i] = gelu(gates[pos][i]) * ups[pos][i]
			}
			mids[pos] = mid
		}
	} else {
		for pos := range h {
			mid := make([]float64, inter)
			for i := range inter {
				mid[i] = silu(gates[pos][i]) * ups[pos][i]
			}
			mids[pos] = mid
		}
	}
	return linearBatch(mids, layer.downWeight, nil, m.cfg.HiddenSize, inter)
}

// addScaled adds s*delta to x in place at every position: a residual connection.
func addScaled(x, delta [][]float64, s float64) {
	for pos := range x {
		for i := range x[pos] {
			x[pos][i] += float64(delta[pos][i] * s)
		}
	}
}

// GreedyContinue computes promptIDs' last-position logits and then generates
// nNew greedy tokens by re-running the full-sequence forward at each step.
func (m *Model) GreedyContinue(promptIDs []int, nNew int) ([]float64, []int, error) {
	return m.GreedyContinueWithProgress(promptIDs, nNew, nil)
}

// GreedyContinueWithProgress is like GreedyContinue, invoking onProgress
// (if non-nil) after each layer and each forward pass.
func (m *Model) GreedyContinueWithProgress(promptIDs []int, nNew int, onProgress ProgressFunc) ([]float64, []int, error) {
	if nNew < 0 {
		return nil, nil, fmt.Errorf("nNew must be non-negative, got %d", nNew)
	}
	start := time.Now()
	totalSteps := max(1, nNew)

	lastLogits, err := m.lastLogits(promptIDs, 1, totalSteps, start, onProgress)
	if err != nil {
		return nil, nil, err
	}
	cont := make([]int, 0, nNew)
	if nNew == 0 {
		return lastLogits, cont, nil
	}

	cur := slices.Clone(promptIDs)
	next := Argmax(lastLogits)
	cont = append(cont, next)
	cur = append(cur, next)

	for step := 2; step <= nNew; step++ {
		logits, err := m.lastLogits(cur, step, totalSteps, start, onProgress)
		if err != nil {
			return nil, nil, err
		}
		next = Argmax(logits)
		cont = append(cont, next)
		cur = append(cur, next)
	}
	return lastLogits, cont, nil
}
