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
// window), phi3 (full and sliding window), internlm2, internlm3, dense granite,
// smollm3, ministral3 (standalone or mistral3 VL wrapper), olmo3, spark2_5, the
// text decoders of glm_ocr, qwen2_5_vl, qwen3_vl, qwen3_asr, and voxtral,
// cohere, cohere2, gpt2, gemma, gemma2, gemma3 (text), gemma4 (text: dense,
// MoE, K=V, and E-model PLE/KV-sharing), sparse MoE decoders mixtral, qwen2_moe
// (implemented with synthetic tests, not yet anchored), qwen3_moe, glm4_moe,
// flint, llama4 (text), and laguna, Multi-head Latent Attention (MLA) decoders
// deepseek_v2 (implemented with synthetic tests, not yet anchored), deepseek_v3,
// and kimi_k2, plus hybrid decoders lfm2 (short-convolution + attention),
// granitemoehybrid (Mamba-2 + attention + MoE/shared MLP), nemotron_h
// (single-op Mamba-2 / NoPE attention / non-gated relu^2 MLP & MoE), qwen3_next,
// qwen3_5 (text), qwen3_5_moe (text), and olmo_hybrid (Gated DeltaNet +
// attention), and bailing_hybrid (Kimi Delta Attention + MLA), and the dense
// decoders arcee, seed_oss, ernie4_5, helium, glm, glm4, stablelm, olmo, olmo2,
// exaone4, hunyuan_v1_dense, starcoder2, gpt_bigcode, qwen (Qwen 1), and
// aion_instruct (c12_load.go), the sparse MoE decoders granitemoe, olmoe,
// dots1, and hunyuan_v1_moe, the three-layer-type hybrid lfm3 (lfm3.go:
// lfm2's short convolution, with full and sliding attention under per-head QK
// norm, zero-tail partial RoPE per layer type, a per-head sigmoid output gate,
// and optional sandwich norms), olmicro (NoPE Gated DeltaNet + gated
// attention, 4-norm sandwich on every layer, scaled and RMS-normalized
// embeddings), llama-nsa (Llama with Native Sparse Attention: gated
// compressed, selected and sliding-window branches, nsa.go), and qwen4_moe
// (qwen4.go: hyper-connection residual streams, indexed attention, hashed
// n-gram per-layer embeddings). Family
// differences map onto shared, named mechanisms on llamaLayer: fused, grouped,
// or zero-copy transposed Conv1D views (phi3, internlm2, spark2_5, glm_ocr,
// gpt2, llama4), learned absolute position embeddings (gpt2), sqrt(hidden)
// embedding scaling (gemma, gemma2, gemma3, gemma4), per-layer query head counts
// (laguna) and per-layer KV head counts / head_dim / double-wide MLP widths
// (gemma4), Multi-head Latent Attention with optional q-LoRA bottleneck,
// compressed KV latent with RMSNorm, decoupled RoPE on qk_rope_head_dim (V2
// complex-form pairwise, V3/Kimi/bailing_hybrid rope_interleave
// pair-to-half-split, or NeoX), separate v_head_dim, optional head-wise sigmoid
// output gating (bailing_hybrid), and YaRN mscale_all_dim attention scaling
// (deepseek_v2, deepseek_v3, kimi_k2, bailing_hybrid), per-layer depthwise
// causal short convolution interleaved with full GQA attention (lfm2), per-layer
// Mamba-2 selective state space mixers (causal depthwise conv1d + SiLU,
// sequential float64 scan with A_log/D/dt_bias/time_step_limit/n_groups,
// whole-vector or grouped gated RMSNorm) interleaved with attention, MLP, or MoE
// blocks (granitemoehybrid, nemotron_h), single-op-per-block layout with
// non-gated relu^2 dense/MoE FFN and optional MoE latent projections
// (nemotron_h), per-layer Gated DeltaNet linear attention (depthwise causal
// conv1d + SiLU, grouped value heads, L2 Q/K norm, optional negative-eigenvalue
// write-gate scaling, sequential gated delta-rule recurrence, and per-head gated
// RMSNorm) interleaved with full GQA attention (qwen3_next, qwen3_5,
// qwen3_5_moe, olmo_hybrid), per-layer Kimi Delta Attention with per-stream
// causal conv+SiLU, L2 QK norm, lower-bound per-channel decay, sequential
// delta-rule recurrence, and sigmoid-gated RMSNorm interleaved with MLA
// (bailing_hybrid), per-layer sliding-window and chunked causal masks (mistral,
// ministral3, phi3, olmo3, smollm3, qwen3, spark2_5, qwen2_5_vl, cohere2,
// mixtral, qwen2_moe, qwen3_moe, flint, llama4, laguna, gemma2, gemma3, gemma4),
// learned per-head attention sinks (flint), per-layer RoPE on/off (smollm3,
// cohere2, flint, llama4 NoPE; granitemoehybrid position_embedding_type=nope;
// olmo_hybrid NoPE when rope_theta is null; gpt2), per-layer dual RoPE thetas
// (gemma3, gemma4), linear RoPE scaling (gemma3), partial RoPE on a prefix of
// head_dim (spark2_5, glm_ocr, glm4_moe, laguna, qwen3_next, qwen3_5,
// qwen3_5_moe) and proportional partial RoPE over full head_dim (gemma4), YaRN
// inverse frequencies and attention scaling (ministral3, olmo3, laguna,
// deepseek_v2, deepseek_v3, kimi_k2, bailing_hybrid), GPT-J/complex pairwise
// RoPE (cohere, cohere2, llama4, deepseek_v2) and three-stream M-RoPE in chunked
// (qwen2_5_vl), interleaved (qwen3_vl, qwen3_5, qwen3_5_moe), and pairwise
// (glm_ocr) layouts, per-head (qwen3, qwen3_vl, qwen3_asr, qwen3_moe, glm4_moe,
// flint, laguna, gemma3, gemma4, lfm2, qwen3_next, qwen3_5, qwen3_5_moe),
// whole-vector (olmo3, olmo_hybrid), and post-RoPE parameter-free L2 (llama4)
// QK-norm, weightless per-head V-norm and K=V global attention (gemma4),
// cross-layer KV sharing (gemma4 E-models), RMSNorm vs add-one RMSNorm (gemma,
// gemma2, gemma3, qwen3_next, qwen3_5, qwen3_5_moe) vs LayerNorm with bias
// (gpt2) or bias-free LayerNorm (cohere, cohere2), post-only (olmo3, olmo_hybrid
// full-attention layers), 4-norm sandwich (glm_ocr, gemma2, gemma3, gemma4), and
// parallel attn+MLP (cohere, cohere2) norm placement, attention and final logit
// softcapping (gemma2, gemma4), query_pre_attn_scalar scaling (gemma2, gemma3),
// per-head sigmoid (spark2_5), per-element fused-Q sigmoid (qwen3_next, qwen3_5,
// qwen3_5_moe), and per-head/per-element softplus (laguna) attention output
// gating, exact-erf GeGLU (spark2_5), tanh-approximate GeGLU (gemma, gemma2,
// gemma3, gemma4), and non-gated tanh-GELU MLP (gpt2), sparse MoE FFN with
// shared routing/dispatch (softmax or sigmoid top-k, optional renormalization,
// logit softcap, e_score_correction_bias, group-limited top-k with per-group max
// or top-2 sum, routed scaling factor, input-weighted routing, per-expert
// scaling, and ungated/sigmoid-gated shared experts or parallel dense+MoE
// branches on gemma4), per-layer embeddings (PLE) and layer_scalar (gemma4),
// position-dependent query scaling (ministral3, llama4 NoPE temperature tuning),
// Granite scalar multipliers, and Cohere logit_scale.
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
	attnGateWeight     weightMatrix       // attention output gate (Spark 2.5 / Laguna g_proj, Qwen3-Next fused q_proj)
	attnGateBias       []float64          // optional attention output gate bias (Qwen3-Next when attention_bias=true)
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
	downBias           []float64           // optional bias for down/c_proj (GPT-2)
	moe                *decoderMoELayer    // non-nil on C3/C7/C8 sparse MoE layers
	mla                *mlaLayer           // non-nil on C7 MLA layers (DeepSeek V2/V3, Kimi K2)
	shortConv          *shortConvLayer     // non-nil on C8 LFM2 short-convolution layers
	mamba2             *mamba2Layer        // non-nil on C8 Mamba-2 SSM layers (GraniteMoeHybrid, Nemotron-H)
	deltaNet           *gatedDeltaNetLayer // non-nil on C8 Gated DeltaNet linear-attention layers
	isMLPOnly          bool                // true on Nemotron-H dense MLP single-op layers
	gemma4MoE          *gemma4MoEBlock     // non-nil on Gemma 4 parallel dense+MoE layers
	ple                *gemmaPLELayer      // non-nil on Gemma 4 E-model PLE layers
	layerScalar        float64             // Gemma 4 per-layer output multiplier
	kda                *kdaLayer           // non-nil on C8 bailing_hybrid KDA layers
	nsaGateWeight      weightMatrix        // llama-nsa g_proj ([3*heads, hidden]): compressed, selected, sliding gate per head
	qwen4              *qwen4Layer         // non-nil on every qwen4_moe layer (hyper-connections, PLE, indexer)
	mhcAttn            *mhcRouter          // non-nil on sensenova_loop MHC layers (attention/linear_attn router)
	mhcFFN             *mhcRouter          // non-nil on sensenova_loop MHC layers (MLP router)

	numHeads         int                // per-layer query head count (Laguna supports varying head counts)
	numKVHeads       int                // per-layer KV head count (Gemma 4 global layers)
	headDim          int                // per-layer head dim (Gemma 4 dual head dims)
	intermediateSize int                // per-layer dense MLP width (Gemma 4 double-wide MLP)
	vFromK           bool               // Gemma 4 K=V global layers (V = v_norm(k_proj))
	isKVShared       bool               // Gemma 4 cross-layer KV sharing
	kvShareSource    int                // source layer index when isKVShared is true
	slidingWindow    int                // 0 means no sliding-window restriction
	chunkSize        int                // 0 means no chunked-attention restriction (Llama 4)
	useRoPE          bool               // false skips RoPE on this layer (SmolLM3/Cohere2/Flint/Llama 4 NoPE, GPT-2)
	invFreq          []float64          // per-layer RoPE inverse frequencies (len = rotaryDim/2 or headDim/2)
	ropeAttnFactor   float64            // cos/sin multiplier (1.0 except YaRN)
	mropeLayout      config.MRoPELayout // 1D NeoX, 1D/3-stream pairwise (GPT-J/GLM-OCR/Llama 4), or chunked/interleaved M-RoPE
	mropeStreams     []int              // per-pair position stream (0=T, 1=H, 2=W); nil for 1D RoPE
}

// Model holds a loaded decoder checkpoint with weight matrices backed by raw
// safetensors views and small 1D vectors (norms, biases) decoded to float64.
type Model struct {
	cfg           config.Llama
	basePfx       string
	store         *safetensors.Store
	embedTokens   safetensors.View
	embedNorm     []float64        // RMSNorm weight on the scaled token embeddings (olmicro embed_norm)
	posEmbed      safetensors.View // learned absolute position embeddings (GPT-2 wpe)
	ple           *gemmaPLEModel   // optional Gemma 4 model-level PLE weights
	layers        []llamaLayer
	finalNorm     []float64
	finalNormBias []float64 // optional final LayerNorm bias (GPT-2 ln_f)
	lmHead        weightMatrix
	qwen4Mixer    *qwen4HyperConnection // qwen4_moe final stream mixer, in place of a final norm
	inkling2      *inkling2LoopModel    // inkling2_loop looped AttnRes / MoE model state
	closed        bool                  // weight views point into unmapped memory once set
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
	return m.forwardEmbedsWithIDs(x, inputIDs, positions, nil, nil, 1, 1, time.Now(), nil)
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
	return m.forwardEmbedsWithIDs(x, inputIDs, defaultPositions(len(inputIDs)), nil, nil, step, totalSteps, start, onProgress)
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
	return m.forwardEmbedsWithIDs(x, nil, positions, nil, nil, step, totalSteps, start, onProgress)
}

func (m *Model) forwardEmbedsWithIDs(x [][]float64, inputIDs []int, positions [][3]int, bidirSpans [][2]int, patches []EmbedPatch, step, totalSteps int, start time.Time, onProgress ProgressFunc) ([]float64, error) {
	hidden, err := m.forwardHidden(x, inputIDs, positions, bidirSpans, patches, step, totalSteps, start, onProgress)
	if err != nil {
		return nil, err
	}
	// Only the last position's logits are needed, so the final norm and the LM head
	// (the largest matrix in a small model) run on one vector.
	logits := m.projectLogits(hidden[len(hidden)-1])
	if onProgress != nil {
		onProgress(Progress{
			Kind: ProgressStep, Step: step, TotalSteps: totalSteps,
			Layer: len(m.layers), TotalLayers: len(m.layers),
			SeqLen: len(hidden), Elapsed: time.Since(start),
		})
	}
	return logits, nil
}

// forwardHidden runs the transformer layer stack over pre-embedded hidden states
// x (mutating x in place) and returns the pre-final-norm sequence states.
func (m *Model) forwardHidden(x [][]float64, inputIDs []int, positions [][3]int, bidirSpans [][2]int, patches []EmbedPatch, step, totalSteps int, start time.Time, onProgress ProgressFunc) ([][]float64, error) {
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
	if m.qwen4Mixer != nil {
		return m.forwardQwen4(x, inputIDs, positions, bidirSpans, patches, step, totalSteps, start, onProgress)
	}
	if m.inkling2 != nil {
		return m.forwardInkling2Loop(x, positions, bidirSpans, patches, step, totalSteps, start, onProgress)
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
		if lc.UseRoPE && lc.RoPE.NTKSeqLen > 0 && seqLen > lc.RoPE.NTKSeqLen {
			return nil, fmt.Errorf("NTK-scaled RoPE and log-n attention for seq_len=%d > seq_length=%d are not implemented", seqLen, lc.RoPE.NTKSeqLen)
		}
	}

	if m.cfg.NSA.Enabled() && len(bidirSpans) > 0 {
		return nil, fmt.Errorf("bidirectional spans are not implemented for Native Sparse Attention (%s)", m.cfg.ModelType)
	}

	var pleInputs [][][]float64
	if m.ple != nil {
		var err error
		pleInputs, err = m.computePLEInputs(inputIDs, x)
		if err != nil {
			return nil, err
		}
	}

	isKVSource := make([]bool, len(m.layers))
	for l := range m.layers {
		if m.layers[l].isKVShared {
			isKVSource[m.layers[l].kvShareSource] = true
		}
	}
	savedK := make([][][]float64, len(m.layers))
	savedV := make([][][]float64, len(m.layers))

	numLoops := m.cfg.NumLoops
	if numLoops < 1 {
		numLoops = 1
	}
	plan := m.cfg.LoopPlan
	if len(plan) == 0 {
		plan = make([]int, len(m.layers))
		for i := range m.layers {
			plan[i] = i
		}
	}
	var mhcRes [][][]float64 // [seqLen][streams][hidden] while inside [mhc.Start, mhc.End)
	for loopIdx := range numLoops {
		for _, l := range plan {
			layer := &m.layers[l]
			if m.cfg.MHC.Enabled && l >= m.cfg.MHC.Start && l < m.cfg.MHC.End {
				if l == m.cfg.MHC.Start {
					mhcRes = make([][][]float64, seqLen)
					for pos := range seqLen {
						streams := make([][]float64, m.cfg.MHC.Streams)
						for s := range streams {
							row := make([]float64, m.cfg.HiddenSize)
							copy(row, x[pos])
							streams[s] = row
						}
						mhcRes[pos] = streams
					}
				}
				if err := m.evalMHCLayer(layer, mhcRes, positions, bidirSpans); err != nil {
					panic(err)
				}
				if l == m.cfg.MHC.End-1 {
					invS := 1.0 / float64(m.cfg.MHC.Streams)
					for pos := range seqLen {
						for d := range m.cfg.HiddenSize {
							var sum float64
							for s := range m.cfg.MHC.Streams {
								sum += mhcRes[pos][s][d]
							}
							x[pos][d] = sum * invS
						}
					}
					mhcRes = nil
				}
				continue
			}
			var srcK, srcV [][]float64
			if layer.isKVShared {
				srcK = savedK[layer.kvShareSource]
				srcV = savedV[layer.kvShareSource]
			}
			if m.cfg.SingleOpLayers {
				// Single-op-per-block layout (Nemotron-H): each layer runs one pre-norm
				// and one operator (Mamba-2, NoPE attention, dense MLP, or MoE) + residual.
				h := m.normIf(x, layer.attnPreNorm, nil)
				var opOut [][]float64
				switch {
				case layer.mamba2 != nil:
					opOut = evalMamba2(layer.mamba2, h, m.cfg.HiddenSize)
				case layer.moe != nil || layer.isMLPOnly:
					opOut = m.mlp(layer, h)
				default:
					opOut, _, _ = m.attention(layer, h, positions, bidirSpans, nil, nil)
				}
				addScaled(x, opOut, m.cfg.ResidualMultiplier)
			} else if m.cfg.NormPlacement == config.NormParallel {
				// Parallel attention + MLP sharing one input_layernorm (Cohere, Cohere2):
				// hidden = residual + attn(norm(residual)) + mlp(norm(residual)).
				h := m.normIf(x, layer.attnPreNorm, layer.attnPreNormBias)
				attnOut, _, _ := m.attention(layer, h, positions, bidirSpans, srcK, srcV)
				mlpOut := m.mlp(layer, h)
				addScaled(x, attnOut, m.cfg.ResidualMultiplier)
				addScaled(x, mlpOut, m.cfg.ResidualMultiplier)
			} else {
				var opOut, ks, vs [][]float64
				h := m.normIf(x, layer.attnPreNorm, layer.attnPreNormBias)
				if layer.shortConv != nil {
					opOut = evalShortConv(layer.shortConv, h, m.cfg.HiddenSize)
				} else if layer.mamba2 != nil {
					opOut = evalMamba2(layer.mamba2, h, m.cfg.HiddenSize)
				} else if layer.deltaNet != nil {
					opOut = evalGatedDeltaNet(layer.deltaNet, h, m.cfg.HiddenSize, m.cfg.HiddenAct)
				} else if layer.kda != nil {
					opOut = evalKDA(layer.kda, h, m.cfg.HiddenSize, m.cfg.RMSNormEps)
				} else {
					opOut, ks, vs = m.attention(layer, h, positions, bidirSpans, srcK, srcV)
				}
				if isKVSource[l] {
					savedK[l] = ks
					savedV[l] = vs
				}
				addScaled(x, m.normIfEps(opOut, layer.attnPostNorm, nil, m.postNormEps()), m.cfg.ResidualMultiplier)
				if layer.gemma4MoE != nil {
					addScaled(x, evalGemma4ParallelFFN(x, layer, m.cfg), m.cfg.ResidualMultiplier)
				} else {
					mlpOut := m.mlp(layer, m.normIf(x, layer.mlpPreNorm, layer.mlpPreNormBias))
					addScaled(x, m.normIfEps(mlpOut, layer.mlpPostNorm, nil, m.postNormEps()), m.cfg.ResidualMultiplier)
				}
			}
			if layer.ple != nil {
				pleForLayer := make([][]float64, seqLen)
				for pos := range seqLen {
					pleForLayer[pos] = pleInputs[pos][l]
				}
				applyPLELayer(x, pleForLayer, layer.ple, m.cfg.HiddenAct, m.cfg.RMSNormEps)
			}
			if m.cfg.HasLayerScalar {
				sc := layer.layerScalar
				for pos := range x {
					for d := range x[pos] {
						x[pos][d] *= sc
					}
				}
			}
			for _, patch := range patches {
				if l < len(patch.DeepStack) {
					ds := patch.DeepStack[l]
					for i, vec := range ds {
						dst := x[patch.Start+i]
						for d := range dst {
							dst[d] += vec[d]
						}
					}
				}
			}
			if onProgress != nil {
				onProgress(Progress{
					Kind: ProgressLayer, Step: step, TotalSteps: totalSteps,
					Layer: l + 1, TotalLayers: len(m.layers),
					SeqLen: seqLen, Elapsed: time.Since(start),
				})
			}
		}
		if loopIdx+1 < numLoops && !m.cfg.SkipLoopFinalNorm {
			x = m.normIf(x, m.finalNorm, m.finalNormBias)
		}
	}
	return x, nil
}

// projectLogits applies the final norm, LM head projection, optional logit
// scaling, and optional final logit softcap to a single hidden vector.
func (m *Model) projectLogits(h []float64) []float64 {
	finalHidden := h // qwen4_moe: the final mixer's output goes straight to the LM head
	if m.qwen4Mixer == nil {
		finalHidden = m.applyNorm(h, m.finalNorm, m.finalNormBias)
	}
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
	if m.cfg.FinalLogitSoftcap > 0 {
		softcapInPlace(logits, m.cfg.FinalLogitSoftcap)
	}
	return logits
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

// embed looks up each token's embedding row, decoding only the rows used,
// applies EmbeddingMultiplier, and then the embedding RMSNorm when the family
// has one (olmicro: embed_norm(embed_tokens(ids) * embed_scale)).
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
		if m.embedNorm != nil {
			row = rmsNorm(row, m.embedNorm, m.cfg.EmbedNormEps)
		}
		x[pos] = row
	}
	return x, nil
}

func (m *Model) postNormEps() float64 {
	if m.cfg.PostNormEps > 0 {
		return m.cfg.PostNormEps
	}
	return m.cfg.RMSNormEps
}

// applyNorm applies the model's configured normalization (RMSNorm, LayerNorm
// with bias, or bias-free LayerNorm) to a single vector.
func (m *Model) applyNorm(v, w, b []float64) []float64 {
	return m.applyNormEps(v, w, b, m.cfg.RMSNormEps)
}

func (m *Model) applyNormEps(v, w, b []float64, eps float64) []float64 {
	switch m.cfg.NormKind {
	case config.NormRMS:
		return rmsNorm(v, w, eps)
	case config.NormRMSAddOne:
		return rmsNormAddOne(v, w, eps)
	default:
		return layerNorm(v, w, b, m.cfg.LayerNormEps)
	}
}

// normIf applies the model's norm with weight w (and optional bias b) to every
// position when w is non-nil, or returns x unchanged when this norm slot is
// absent for the model's NormPlacement.
func (m *Model) normIf(x [][]float64, w, b []float64) [][]float64 {
	return m.normIfEps(x, w, b, m.cfg.RMSNormEps)
}

func (m *Model) normIfEps(x [][]float64, w, b []float64, eps float64) [][]float64 {
	if w == nil {
		return x
	}
	out := make([][]float64, len(x))
	for pos := range x {
		out[pos] = m.applyNormEps(x[pos], w, b, eps)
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
func attnKeyRange(pos, slidingWindow, chunkSize int, bidirSpans [][2]int) (int, int) {
	lo := attnWindowStart(pos, slidingWindow, chunkSize)
	hi := pos + 1
	for _, sp := range bidirSpans {
		if pos >= sp[0] && pos < sp[1] {
			if sp[0] < lo {
				lo = sp[0]
			}
			if sp[1] > hi {
				hi = sp[1]
			}
		}
	}
	return lo, hi
}

func (m *Model) attention(layer *llamaLayer, h [][]float64, positions [][3]int, bidirSpans [][2]int, srcK, srcV [][]float64) ([][]float64, [][]float64, [][]float64) {
	if layer.mla != nil {
		return m.mlaAttention(layer, h, positions, bidirSpans), nil, nil
	}
	seqLen := len(h)
	hSize := m.cfg.HiddenSize
	nHeads := layer.numHeads
	nKV := layer.numKVHeads
	if nKV == 0 {
		nKV = m.cfg.NumKeyValueHeads
	}
	headDim := layer.headDim
	if headDim == 0 {
		headDim = m.cfg.HeadDim
	}
	qDim := nHeads * headDim
	kvDim := nKV * headDim

	qs := linearBatch(h, layer.qWeight, layer.qBias, qDim, hSize)
	applyQKNorm(qs, layer.qNorm, m.cfg.QKNorm, m.cfg.NormKind, nHeads, headDim, m.cfg.RMSNormEps)
	if layer.useRoPE {
		for pos := range seqLen {
			applyRoPE(qs[pos], nHeads, headDim, positions[pos], layer.invFreq, layer.ropeAttnFactor, layer.mropeLayout, layer.mropeStreams)
		}
		if m.cfg.QKNorm == config.QKNormL2 {
			applyL2QKNorm(qs, nHeads, headDim, m.cfg.RMSNormEps)
		}
	} else if m.cfg.AttnTempTuning {
		scaleNoPEQueries(qs, m.cfg.AttnTempFloorScale, m.cfg.AttnTempScale)
	}
	if m.cfg.QKNorm == config.QKNormPerHeadPostRoPE {
		// Hunyuan V1 normalizes the rotated queries: query_layernorm(rope(q)).
		applyQKNorm(qs, layer.qNorm, config.QKNormPerHead, m.cfg.NormKind, nHeads, headDim, m.cfg.RMSNormEps)
	}
	scaleQueriesByPosition(qs, m.cfg.AttnQueryBeta, m.cfg.AttnQueryOrigPos)

	var ks, vs [][]float64
	if layer.isKVShared {
		ks, vs = srcK, srcV
	} else {
		ks = linearBatch(h, layer.kWeight, layer.kBias, kvDim, hSize)
		if layer.vFromK {
			// Gemma 4 K=V: V comes from raw k_proj output before k_norm and RoPE.
			vs = make([][]float64, seqLen)
			for pos := range seqLen {
				vs[pos] = append([]float64(nil), ks[pos]...)
			}
		} else {
			vs = linearBatch(h, layer.vWeight, layer.vBias, kvDim, hSize)
		}
		applyQKNorm(ks, layer.kNorm, m.cfg.QKNorm, m.cfg.NormKind, nKV, headDim, m.cfg.RMSNormEps)
		if layer.useRoPE {
			for pos := range seqLen {
				applyRoPE(ks[pos], nKV, headDim, positions[pos], layer.invFreq, layer.ropeAttnFactor, layer.mropeLayout, layer.mropeStreams)
			}
			if m.cfg.QKNorm == config.QKNormL2 {
				applyL2QKNorm(ks, nKV, headDim, m.cfg.RMSNormEps)
			}
		}
		if m.cfg.QKNorm == config.QKNormPerHeadPostRoPE {
			applyQKNorm(ks, layer.kNorm, config.QKNormPerHead, m.cfg.NormKind, nKV, headDim, m.cfg.RMSNormEps)
		}
		if m.cfg.VNorm {
			applyVNorm(vs, nKV, headDim, m.cfg.RMSNormEps)
		}
	}

	if m.cfg.NSA.Enabled() {
		// Native Sparse Attention replaces the dense causal softmax with three
		// gated branches over the same rotated q, k and v (nsa.go).
		gates := linearBatch(h, layer.nsaGateWeight, nil, 3*nHeads, hSize)
		for pos := range gates {
			for i, g := range gates[pos] {
				gates[pos][i] = sigmoid(g)
			}
		}
		nsaOuts := nsaAttend(qs, ks, vs, gates, nsaSpec{
			nHeads:      nHeads,
			nKV:         nKV,
			headDim:     headDim,
			scale:       m.cfg.AttentionScale,
			blockSize:   m.cfg.NSA.BlockSize,
			blockCounts: m.cfg.NSA.BlockCounts,
			windowSize:  m.cfg.NSA.WindowSize,
		})
		return linearBatch(nsaOuts, layer.oWeight, layer.oBias, hSize, qDim), ks, vs
	}

	attnOuts := attendHeads(qs, ks, vs, attnSpec{
		nHeads:  nHeads,
		nKV:     nKV,
		headDim: headDim,
		scale:   m.cfg.AttentionScale,
		softcap: m.cfg.AttnLogitSoftcap,
		sinks:   layer.attnSinks,
		keyRange: func(pos int) (int, int) {
			return attnKeyRange(pos, layer.slidingWindow, layer.chunkSize, bidirSpans)
		},
	})
	if layer.attnGateAct != config.AttnGateNone {
		applyAttnOutputGate(attnOuts, h, layer.attnGateWeight, layer.attnGateBias, layer.attnGateAct, layer.attnGatePerElement, nHeads, headDim, hSize)
	}
	return linearBatch(attnOuts, layer.oWeight, layer.oBias, hSize, qDim), ks, vs
}

// mlp is the feed-forward block: sparse MoE when layer.moe is set, a non-gated
// dense MLP down(act(up(h))) with optional biases (GPT-2), or a gated GLU MLP
// down(act(gate(h)) * up(h)) (SwiGLU for most families, exact-erf GeGLU for Spark 2.5,
// gelu_pytorch_tanh GeGLU for Gemma 1-4).
func (m *Model) mlp(layer *llamaLayer, h [][]float64) [][]float64 {
	if layer.moe != nil {
		return m.moeMLP(layer.moe, h)
	}
	inter := layer.intermediateSize
	if inter == 0 {
		inter = m.cfg.IntermediateSize
	}
	if m.cfg.NonGatedMLP {
		return evalNonGatedMLP(h, layer.upWeight, layer.upBias, layer.downWeight, layer.downBias, m.cfg.HiddenSize, inter, m.cfg.HiddenAct)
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
