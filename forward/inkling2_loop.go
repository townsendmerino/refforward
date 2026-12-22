// inkling2_loop (Inkling 2 Mini looped MoE transformer) checkpoint loader and
// float64 reference forward pass, matching Hugging Face transformers'
// Inkling2LoopForCausalLM / Inkling2LoopForConditionalGeneration
// (modeling_inkling2_loop.py).
//
// Every floating-point product feeding +, -, += or -= is wrapped in float64(...)
// to forbid compiler FMA fusion, and all transcendentals go through
// internal/fmath so outputs are bit-identical across architectures.

package forward

import (
	"fmt"
	"math"
	"slices"
	"time"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/internal/fmath"
	"github.com/townsendmerino/refforward/safetensors"
)

// inkling2MessageGate is one Inkling2LoopMessageGate:
//
//	g      = down_proj([unitRMS(x); unitRMS(msg)])
//	out    = (1 - tanh(forget_gate_proj(g))) * x + tanh(message_gate_proj(g)) * msg
type inkling2MessageGate struct {
	downProj        weightMatrix // [loopGateRank, 2*hidden]
	forgetGateProj  weightMatrix // [hidden, loopGateRank]
	messageGateProj weightMatrix // [hidden, loopGateRank]
}

// inkling2LoopLayer holds one physical Inkling 2 decoder layer's weights.
type inkling2LoopLayer struct {
	isSliding       bool
	isBlockBoundary bool
	isLoopLayer     bool
	numHeads        int
	numKVHeads      int
	headDim         int
	relExtent       int // sliding_window_size on sliding layers, rel_extent on full layers
	slidingWindow   int // > 0 on sliding layers, 0 on full layers

	// Block attention residual queries (nil on layer 0 for attnResQuery).
	attnResQuery []float64 // [hidden] on sliding (l>0), [3*hidden] on full (l>0)
	mlpResQuery  []float64 // [hidden]

	// Input norms: sliding layers use inputNorm for Q/K/V; full layers use separate Q/K/V norms.
	inputNorm  []float64 // [hidden], sliding only
	qInputNorm []float64 // [hidden], full only
	kInputNorm []float64 // [hidden], full only
	vInputNorm []float64 // [hidden], full only
	postAttnLN []float64 // [hidden], pre-MLP RMSNorm (post_attention_layernorm)

	// Self-attention projections, L2 clip scales, relative bias, sinks, and gated output.
	qLinear   weightMatrix // [nHeads*headDim, hidden]
	qScale    []float64    // [nHeads*headDim]
	kLinear   weightMatrix // [nKVHeads*headDim, hidden]
	vLinear   weightMatrix // [nKVHeads*headDim, hidden]
	oGateProj weightMatrix // [nHeads*headDim, hidden]
	oLinear   weightMatrix // [hidden, nHeads*headDim]
	sinkProj  weightMatrix // [nHeads, hidden]
	relLinear weightMatrix // [nHeads*dRel, hidden]
	relScale  []float64    // [nHeads*dRel]
	relProj   []float64    // [dRel * relExtent], row-major [dRel, relExtent]

	// Short convolutions:
	// Sliding layers use static conv1d weights [kvDim * convK] (tap convK-1 = lag 0).
	// Full layers use dynamic conv static_weight [convK * kvDim] (row lag = lag steps back)
	// plus weight_proj [nKVHeads*convK, hidden].
	kConvStatic []float64
	vConvStatic []float64
	kConvProj   weightMatrix // full only: [nKVHeads*convK, hidden]
	vConvProj   weightMatrix // full only: [nKVHeads*convK, hidden]

	postAttnConv []float64 // [hidden * convK], tap convK-1 = lag 0
	postMLPConv  []float64 // [hidden * convK], tap convK-1 = lag 0

	// Sparse MoE (sigmoid router + correction bias + SITU experts).
	routerWeight   weightMatrix // [numExperts, hidden]
	correctionBias []float64    // [numExperts]
	experts        []decoderExpert

	// Cross-pass message gates for loop layers: 0=q, 1=k, 2=v, 3=mlp.
	msgGates [4]inkling2MessageGate
}

// inkling2LoopModel holds model-level Inkling 2 state on Model.
type inkling2LoopModel struct {
	layers          []inkling2LoopLayer
	finalInputQuery []float64   // [hidden]
	messageQueries  [][]float64 // [loopEnd - loopStart][4 * hidden]
}

// loadInkling2LoopModel loads an Inkling2LoopForCausalLM or
// Inkling2LoopForConditionalGeneration checkpoint from store.
func loadInkling2LoopModel(cfg config.Llama, store *safetensors.Store) (*Model, error) {
	ink := cfg.Inkling2Loop
	hidden := cfg.HiddenSize

	basePfx := "model."
	if store.Has("model.language_model.embed_tokens.weight") {
		basePfx = "model.language_model."
	}

	embed, err := viewTensor(store, basePfx+"embed_tokens.weight", ink.PaddedVocabSize, hidden)
	if err != nil {
		return nil, err
	}
	embedNorm, err := readTensor(store, basePfx+"embed_tokens.embed_norm.weight", hidden)
	if err != nil {
		return nil, err
	}
	finalNorm, err := readTensor(store, basePfx+"norm.weight", hidden)
	if err != nil {
		return nil, err
	}
	finalQuery, err := readTensor(store, basePfx+"final_input.query", hidden)
	if err != nil {
		return nil, err
	}

	numLoopLayers := ink.LoopEnd - ink.LoopStart
	msgFlat, err := readTensor(store, basePfx+"message_input.query", numLoopLayers, 4, hidden)
	if err != nil {
		return nil, err
	}
	msgQueries := make([][]float64, numLoopLayers)
	for i := range numLoopLayers {
		msgQueries[i] = msgFlat[i*4*hidden : (i+1)*4*hidden]
	}

	// lm_head.weight is [unpadded_vocab_size, hidden] in Inkling2LoopForCausalLM
	// state dicts, or [vocab_size, hidden] when saved padded; accept both and
	// expose the first unpadded_vocab_size rows.
	lmView, err := store.View("lm_head.weight")
	if err != nil {
		return nil, err
	}
	switch lmView.DType {
	case "F32", "BF16", "F16":
	default:
		return nil, fmt.Errorf("tensor %q: unsupported dtype %q (want F32, BF16, or F16)", "lm_head.weight", lmView.DType)
	}
	switch {
	case slices.Equal(lmView.Shape, []int{cfg.VocabSize, hidden}):
		// already unpadded
	case slices.Equal(lmView.Shape, []int{ink.PaddedVocabSize, hidden}):
		lmView, err = lmView.SliceRows(0, cfg.VocabSize)
		if err != nil {
			return nil, fmt.Errorf("slice padded lm_head.weight to %d rows: %w", cfg.VocabSize, err)
		}
	default:
		return nil, fmt.Errorf("tensor %q: shape %v != expected [%d %d] or [%d %d]",
			"lm_head.weight", lmView.Shape, cfg.VocabSize, hidden, ink.PaddedVocabSize, hidden)
	}

	layers := make([]inkling2LoopLayer, cfg.NumHiddenLayers)
	for i := range cfg.NumHiddenLayers {
		pfx := fmt.Sprintf("%slayers.%d.", basePfx, i)
		if err := loadInkling2LoopLayer(cfg, store, pfx, i, &layers[i]); err != nil {
			return nil, err
		}
	}

	return &Model{
		cfg:         cfg,
		basePfx:     basePfx,
		store:       store,
		embedTokens: embed,
		embedNorm:   embedNorm,
		layers:      make([]llamaLayer, cfg.NumHiddenLayers),
		finalNorm:   finalNorm,
		lmHead:      contigMatrix(lmView),
		inkling2: &inkling2LoopModel{
			layers:          layers,
			finalInputQuery: finalQuery,
			messageQueries:  msgQueries,
		},
	}, nil
}

func loadInkling2LoopLayer(cfg config.Llama, store *safetensors.Store, pfx string, idx int, l *inkling2LoopLayer) error {
	ink := cfg.Inkling2Loop
	hidden := cfg.HiddenSize
	swa := ink.IsSliding[idx]

	l.isSliding = swa
	l.isBlockBoundary = idx%ink.BlockSize == 0
	l.isLoopLayer = idx >= ink.LoopStart && idx < ink.LoopEnd
	if swa {
		l.numHeads = ink.SWAHeads
		l.numKVHeads = ink.SWAKVHeads
		l.headDim = ink.SWAHeadDim
		l.relExtent = ink.SlidingWindowSize
		l.slidingWindow = ink.SlidingWindowSize
	} else {
		l.numHeads = cfg.NumAttentionHeads
		l.numKVHeads = cfg.NumKeyValueHeads
		l.headDim = cfg.HeadDim
		l.relExtent = ink.RelExtent
	}

	qDim := l.numHeads * l.headDim
	kvDim := l.numKVHeads * l.headDim
	convK := ink.ConvKernelSize

	var err error
	if idx > 0 {
		if swa {
			if l.attnResQuery, err = readTensor(store, pfx+"attention_input.query", hidden); err != nil {
				return err
			}
		} else {
			if l.attnResQuery, err = readTensor(store, pfx+"attention_input.query", 3, hidden); err != nil {
				return err
			}
		}
	}
	if l.mlpResQuery, err = readTensor(store, pfx+"mlp_input.query", hidden); err != nil {
		return err
	}

	if swa {
		if l.inputNorm, err = readTensor(store, pfx+"input_layernorm.weight", hidden); err != nil {
			return err
		}
	} else {
		if l.qInputNorm, err = readTensor(store, pfx+"q_input_layernorm.weight", hidden); err != nil {
			return err
		}
		if l.kInputNorm, err = readTensor(store, pfx+"k_input_layernorm.weight", hidden); err != nil {
			return err
		}
		if l.vInputNorm, err = readTensor(store, pfx+"v_input_layernorm.weight", hidden); err != nil {
			return err
		}
	}
	if l.postAttnLN, err = readTensor(store, pfx+"post_attention_layernorm.weight", hidden); err != nil {
		return err
	}

	apfx := pfx + "self_attn."
	var v safetensors.View
	if v, err = viewTensor(store, apfx+"q_proj.linear.weight", qDim, hidden); err != nil {
		return err
	}
	l.qLinear = contigMatrix(v)
	if l.qScale, err = readTensor(store, apfx+"q_proj.norm.scale", l.numHeads, l.headDim); err != nil {
		return err
	}
	if v, err = viewTensor(store, apfx+"k_proj.linear.weight", kvDim, hidden); err != nil {
		return err
	}
	l.kLinear = contigMatrix(v)
	if v, err = viewTensor(store, apfx+"v_proj.linear.weight", kvDim, hidden); err != nil {
		return err
	}
	l.vLinear = contigMatrix(v)
	if v, err = viewTensor(store, apfx+"o_proj.gate_proj.weight", qDim, hidden); err != nil {
		return err
	}
	l.oGateProj = contigMatrix(v)
	if v, err = viewTensor(store, apfx+"o_proj.linear.weight", hidden, qDim); err != nil {
		return err
	}
	l.oLinear = contigMatrix(v)
	if v, err = viewTensor(store, apfx+"sink_proj.weight", l.numHeads, hidden); err != nil {
		return err
	}
	l.sinkProj = contigMatrix(v)
	if v, err = viewTensor(store, apfx+"relative_position_bias.linear.weight", l.numHeads*ink.DRel, hidden); err != nil {
		return err
	}
	l.relLinear = contigMatrix(v)
	if l.relScale, err = readTensor(store, apfx+"relative_position_bias.norm.scale", l.numHeads, ink.DRel); err != nil {
		return err
	}
	if l.relProj, err = readTensor(store, apfx+"relative_position_bias.proj", ink.DRel, l.relExtent); err != nil {
		return err
	}

	if swa {
		if l.kConvStatic, err = readTensor(store, apfx+"k_proj.sconv.conv1d.weight", kvDim, 1, convK); err != nil {
			return err
		}
		if l.vConvStatic, err = readTensor(store, apfx+"v_proj.sconv.conv1d.weight", kvDim, 1, convK); err != nil {
			return err
		}
	} else {
		if l.kConvStatic, err = readTensor(store, apfx+"k_proj.sconv.static_weight", convK, kvDim); err != nil {
			return err
		}
		if v, err = viewTensor(store, apfx+"k_proj.sconv.weight_proj.weight", l.numKVHeads*convK, hidden); err != nil {
			return err
		}
		l.kConvProj = contigMatrix(v)
		if l.vConvStatic, err = readTensor(store, apfx+"v_proj.sconv.static_weight", convK, kvDim); err != nil {
			return err
		}
		if v, err = viewTensor(store, apfx+"v_proj.sconv.weight_proj.weight", l.numKVHeads*convK, hidden); err != nil {
			return err
		}
		l.vConvProj = contigMatrix(v)
	}

	if l.postAttnConv, err = readTensor(store, pfx+"post_attention_convolution.conv1d.weight", hidden, 1, convK); err != nil {
		return err
	}
	if l.postMLPConv, err = readTensor(store, pfx+"post_mlp_convolution.conv1d.weight", hidden, 1, convK); err != nil {
		return err
	}

	mpfx := pfx + "mlp."
	if v, err = viewTensor(store, mpfx+"gate.weight", cfg.MoE.NumExperts, hidden); err != nil {
		return err
	}
	l.routerWeight = contigMatrix(v)
	if l.correctionBias, err = readTensor(store, mpfx+"gate.e_score_correction_bias", cfg.MoE.NumExperts); err != nil {
		return err
	}
	l.experts = make([]decoderExpert, cfg.MoE.NumExperts)
	if err = loadStackedExperts(store, mpfx+"experts.", cfg.MoE.NumExperts, hidden, cfg.MoE.IntermediateSize, l.experts); err != nil {
		return err
	}

	if l.isLoopLayer {
		gateNames := [4]string{"q_message_gate.", "k_message_gate.", "v_message_gate.", "mlp_message_gate."}
		for g, name := range gateNames {
			gp := pfx + name
			if v, err = viewTensor(store, gp+"down_proj.weight", ink.LoopGateRank, 2*hidden); err != nil {
				return err
			}
			l.msgGates[g].downProj = contigMatrix(v)
			if v, err = viewTensor(store, gp+"forget_gate_proj.weight", hidden, ink.LoopGateRank); err != nil {
				return err
			}
			l.msgGates[g].forgetGateProj = contigMatrix(v)
			if v, err = viewTensor(store, gp+"message_gate_proj.weight", hidden, ink.LoopGateRank); err != nil {
				return err
			}
			l.msgGates[g].messageGateProj = contigMatrix(v)
		}
	}
	return nil
}

// forwardInkling2Loop runs the full Inkling 2 forward pass over embedded states
// x (already normalized by embed_tokens.embed_norm) and returns the pre-final-norm
// hidden states (after final_input).
func (m *Model) forwardInkling2Loop(
	x [][]float64,
	positions [][3]int,
	bidirSpans [][2]int,
	patches []EmbedPatch,
	step, totalSteps int,
	start time.Time,
	onProgress ProgressFunc,
) ([][]float64, error) {
	return m.forwardInkling2LoopWithVisits(x, positions, bidirSpans, patches, step, totalSteps, start, onProgress, nil)
}

func (m *Model) forwardInkling2LoopWithVisits(
	x [][]float64,
	positions [][3]int,
	bidirSpans [][2]int,
	patches []EmbedPatch,
	step, totalSteps int,
	start time.Time,
	onProgress ProgressFunc,
	onVisit func(visit int, out [][]float64),
) ([][]float64, error) {
	if len(patches) > 0 || len(bidirSpans) > 0 {
		return nil, fmt.Errorf("embedding patches and bidirectional spans are not implemented for inkling2_loop")
	}
	for i, p := range positions {
		if p[0] != p[1] || p[0] != p[2] {
			return nil, fmt.Errorf("only text positions are implemented for inkling2_loop (position %d has streams %v)", i, p)
		}
	}

	ink := m.cfg.Inkling2Loop
	im := m.inkling2
	seqLen := len(x)
	hidden := m.cfg.HiddenSize
	totalVisits := m.cfg.NumHiddenLayers + (ink.LoopPasses-1)*(ink.LoopEnd-ink.LoopStart)

	posIDs := make([]int, seqLen)
	for i, p := range positions {
		posIDs[i] = p[0]
	}

	// blockStates[pos] holds the unit-RMS-normalized completed block states (eps=1e-6).
	blockStates := make([][][]float64, seqLen)
	hiddenStates := x
	visitIdx := 0

	runVisit := func(layerIdx int, msgs [][][]float64) {
		layer := &im.layers[layerIdx]
		newHidden, nextBlocks := m.evalInkling2Layer(layer, hiddenStates, blockStates, msgs, posIDs)
		hiddenStates = newHidden
		blockStates = nextBlocks
		if onVisit != nil {
			snap := make([][]float64, seqLen)
			for p := range seqLen {
				snap[p] = slices.Clone(hiddenStates[p])
			}
			onVisit(visitIdx, snap)
		}
		visitIdx++
		if onProgress != nil {
			onProgress(Progress{
				Kind: ProgressLayer, Step: step, TotalSteps: totalSteps,
				Layer: visitIdx, TotalLayers: totalVisits,
				SeqLen: seqLen, Elapsed: time.Since(start),
			})
		}
	}

	// Prelude: layers[0 : LoopStart]
	for l := range ink.LoopStart {
		runVisit(l, nil)
	}

	// Save pre-loop state before pass 0.
	preLoopHidden := make([][]float64, seqLen)
	preLoopBlocks := make([][][]float64, seqLen)
	for p := range seqLen {
		preLoopHidden[p] = slices.Clone(hiddenStates[p])
		preLoopBlocks[p] = slices.Clone(blockStates[p])
	}
	numPreLoopBlocks := len(preLoopBlocks[0])

	// First pass through the loop core (no messages).
	for l := ink.LoopStart; l < ink.LoopEnd; l++ {
		runVisit(l, nil)
	}

	// Remaining passes restart from pre-loop state and pull messages from the
	// previous pass's blocks (skipping the pre-loop block appended at LoopStart).
	for pass := 1; pass < ink.LoopPasses; pass++ {
		prevBank := make([][][]float64, seqLen)
		for p := range seqLen {
			prevBlocks := blockStates[p][numPreLoopBlocks+1:]
			bank := make([][]float64, len(prevBlocks)+1)
			copy(bank, prevBlocks)
			bank[len(prevBlocks)] = rmsNormNoScale(hiddenStates[p], 1e-6)
			prevBank[p] = bank
			hiddenStates[p] = slices.Clone(preLoopHidden[p])
			blockStates[p] = slices.Clone(preLoopBlocks[p])
		}
		for loopLayerIdx := range ink.LoopEnd - ink.LoopStart {
			msgs := make([][][]float64, seqLen)
			q := im.messageQueries[loopLayerIdx]
			for p := range seqLen {
				msgs[p] = inkling2DepthMix(q, 4, prevBank[p], hidden)
			}
			runVisit(ink.LoopStart+loopLayerIdx, msgs)
		}
	}

	// Post-loop layers: layers[LoopEnd : NumHiddenLayers]
	for l := ink.LoopEnd; l < m.cfg.NumHiddenLayers; l++ {
		runVisit(l, nil)
	}

	// Final attention residual mix before model.norm.
	out := make([][]float64, seqLen)
	for p := range seqLen {
		states := appendUnitRMS(blockStates[p], hiddenStates[p])
		out[p] = inkling2DepthMix(im.finalInputQuery, 1, states, hidden)[0]
	}
	return out, nil
}

// appendUnitRMS returns a new slice with unitRMS(x, 1e-6) appended to states.
func appendUnitRMS(states [][]float64, x []float64) [][]float64 {
	out := make([][]float64, len(states)+1)
	copy(out, states)
	out[len(states)] = rmsNormNoScale(x, 1e-6)
	return out
}

// inkling2DepthMix computes BlockAttentionResidual / MessageAttentionResidual
// over already unit-RMS-normalized states: each of the nq queries in queries
// ([nq*hidden]) attends over states at scale hidden^-0.5.
func inkling2DepthMix(queries []float64, nq int, states [][]float64, hidden int) [][]float64 {
	scale := 1.0 / math.Sqrt(float64(hidden))
	n := len(states)
	out := make([][]float64, nq)
	weights := make([]float64, n)
	for qi := range nq {
		q := queries[qi*hidden : (qi+1)*hidden]
		for j, s := range states {
			weights[j] = dot(q, s) * scale
		}
		softmaxInPlace(weights)
		row := make([]float64, hidden)
		for j, s := range states {
			wj := weights[j]
			for d := range hidden {
				row[d] += float64(wj * s[d])
			}
		}
		out[qi] = row
	}
	return out
}

// evalMessageGate applies Inkling2LoopMessageGate across all positions.
func evalMessageGate(g *inkling2MessageGate, xs, msgs [][]float64, rank, hidden int, eps float64) [][]float64 {
	seqLen := len(xs)
	cats := make([][]float64, seqLen)
	for p := range seqLen {
		nx := rmsNormNoScale(xs[p], eps)
		nm := rmsNormNoScale(msgs[p], eps)
		cat := make([]float64, 2*hidden)
		copy(cat[:hidden], nx)
		copy(cat[hidden:], nm)
		cats[p] = cat
	}
	low := linearBatch(cats, g.downProj, nil, rank, 2*hidden)
	fg := linearBatch(low, g.forgetGateProj, nil, hidden, rank)
	mg := linearBatch(low, g.messageGateProj, nil, hidden, rank)
	out := make([][]float64, seqLen)
	for p := range seqLen {
		row := make([]float64, hidden)
		for d := range hidden {
			f := fmath.Tanh(fg[p][d])
			a := fmath.Tanh(mg[p][d])
			row[d] = float64((1.0-f)*xs[p][d]) + float64(a*msgs[p][d])
		}
		out[p] = row
	}
	return out
}

// evalInkling2Layer runs one visit of a physical Inkling 2 layer across the
// whole sequence, returning the updated hidden states and completed block states.
func (m *Model) evalInkling2Layer(
	layer *inkling2LoopLayer,
	hiddenStates [][]float64,
	blockStates [][][]float64,
	msgs [][][]float64, // nil outside loop passes >= 1; otherwise [seqLen][4][hidden]
	posIDs []int,
) ([][]float64, [][][]float64) {
	ink := m.cfg.Inkling2Loop
	hidden := m.cfg.HiddenSize
	eps := m.cfg.RMSNormEps
	seqLen := len(hiddenStates)

	qIn := make([][]float64, seqLen)
	kIn := make([][]float64, seqLen)
	vIn := make([][]float64, seqLen)
	for p := range seqLen {
		if layer.attnResQuery == nil {
			qIn[p] = slices.Clone(hiddenStates[p])
			kIn[p] = slices.Clone(hiddenStates[p])
			vIn[p] = slices.Clone(hiddenStates[p])
		} else {
			states := appendUnitRMS(blockStates[p], hiddenStates[p])
			if layer.isSliding {
				mixed := inkling2DepthMix(layer.attnResQuery, 1, states, hidden)[0]
				qIn[p] = mixed
				kIn[p] = slices.Clone(mixed)
				vIn[p] = slices.Clone(mixed)
			} else {
				mixed := inkling2DepthMix(layer.attnResQuery, 3, states, hidden)
				qIn[p], kIn[p], vIn[p] = mixed[0], mixed[1], mixed[2]
			}
		}
	}

	if msgs != nil {
		qMsg := make([][]float64, seqLen)
		kMsg := make([][]float64, seqLen)
		vMsg := make([][]float64, seqLen)
		for p := range seqLen {
			qMsg[p], kMsg[p], vMsg[p] = msgs[p][0], msgs[p][1], msgs[p][2]
		}
		qIn = evalMessageGate(&layer.msgGates[0], qIn, qMsg, ink.LoopGateRank, hidden, eps)
		kIn = evalMessageGate(&layer.msgGates[1], kIn, kMsg, ink.LoopGateRank, hidden, eps)
		vIn = evalMessageGate(&layer.msgGates[2], vIn, vMsg, ink.LoopGateRank, hidden, eps)
	}

	if layer.isSliding {
		for p := range seqLen {
			qIn[p] = rmsNorm(qIn[p], layer.inputNorm, eps)
			kIn[p] = rmsNorm(kIn[p], layer.inputNorm, eps)
			vIn[p] = rmsNorm(vIn[p], layer.inputNorm, eps)
		}
	} else {
		for p := range seqLen {
			qIn[p] = rmsNorm(qIn[p], layer.qInputNorm, eps)
			kIn[p] = rmsNorm(kIn[p], layer.kInputNorm, eps)
			vIn[p] = rmsNorm(vIn[p], layer.vInputNorm, eps)
		}
	}

	attnOut := m.evalInkling2Attention(layer, qIn, kIn, vIn, posIDs)
	attnOut = inkling2StaticShortConv(attnOut, layer.postAttnConv, hidden, ink.ConvKernelSize)

	nextBlocks := make([][][]float64, seqLen)
	residual := make([][]float64, seqLen)
	for p := range seqLen {
		if layer.isBlockBoundary {
			nextBlocks[p] = appendUnitRMS(blockStates[p], hiddenStates[p])
			residual[p] = attnOut[p]
		} else {
			nextBlocks[p] = blockStates[p]
			row := make([]float64, hidden)
			for d := range hidden {
				row[d] = hiddenStates[p][d] + attnOut[p][d]
			}
			residual[p] = row
		}
	}

	mlpIn := make([][]float64, seqLen)
	for p := range seqLen {
		states := appendUnitRMS(nextBlocks[p], residual[p])
		mlpIn[p] = inkling2DepthMix(layer.mlpResQuery, 1, states, hidden)[0]
	}
	if msgs != nil {
		mlpMsg := make([][]float64, seqLen)
		for p := range seqLen {
			mlpMsg[p] = msgs[p][3]
		}
		mlpIn = evalMessageGate(&layer.msgGates[3], mlpIn, mlpMsg, ink.LoopGateRank, hidden, eps)
	}
	for p := range seqLen {
		mlpIn[p] = rmsNorm(mlpIn[p], layer.postAttnLN, eps)
	}

	ffOut := m.evalInkling2MoE(layer, mlpIn)
	ffOut = inkling2StaticShortConv(ffOut, layer.postMLPConv, hidden, ink.ConvKernelSize)

	out := make([][]float64, seqLen)
	for p := range seqLen {
		row := make([]float64, hidden)
		for d := range hidden {
			row[d] = residual[p][d] + ffOut[p][d]
		}
		out[p] = row
	}
	return out, nextBlocks
}

// evalInkling2Attention computes sliding or full Inkling 2 self-attention with
// L2 head clipping, log scaling (full layers), static or dynamic K/V short
// convolutions, relative position bias, per-token sinks, and gated O-proj.
func (m *Model) evalInkling2Attention(
	layer *inkling2LoopLayer,
	xq, xk, xv [][]float64,
	posIDs []int,
) [][]float64 {
	ink := m.cfg.Inkling2Loop
	hidden := m.cfg.HiddenSize
	nH, nKV, hd := layer.numHeads, layer.numKVHeads, layer.headDim
	qDim, kvDim := nH*hd, nKV*hd
	dRel := ink.DRel
	convK := ink.ConvKernelSize
	seqLen := len(xq)

	qs := linearBatch(xq, layer.qLinear, nil, qDim, hidden)
	ks := linearBatch(xk, layer.kLinear, nil, kvDim, hidden)
	vs := linearBatch(xv, layer.vLinear, nil, kvDim, hidden)
	rels := linearBatch(xq, layer.relLinear, nil, nH*dRel, hidden)
	sinks := linearBatch(xq, layer.sinkProj, nil, nH, hidden)

	if layer.isSliding {
		ks = inkling2StaticShortConv(ks, layer.kConvStatic, kvDim, convK)
		vs = inkling2StaticShortConv(vs, layer.vConvStatic, kvDim, convK)
	} else {
		dk := linearBatch(xk, layer.kConvProj, nil, nKV*convK, hidden)
		dv := linearBatch(xv, layer.vConvProj, nil, nKV*convK, hidden)
		ks = inkling2DynamicShortConv(ks, layer.kConvStatic, dk, nKV, hd, convK)
		vs = inkling2DynamicShortConv(vs, layer.vConvStatic, dv, nKV, hd, convK)
	}

	for p := range seqLen {
		inkling2L2ClipInPlace(qs[p], layer.qScale, hd, ink.QKL2ClipThreshold)
		inkling2L2ClipInPlace(ks[p], nil, hd, ink.QKL2ClipThreshold)
		for g := range nKV {
			sl := vs[p][g*hd : (g+1)*hd]
			copy(sl, rmsNormNoScale(sl, m.cfg.RMSNormEps))
		}
		inkling2L2ClipInPlace(rels[p], layer.relScale, dRel, ink.RelL2ClipThreshold)
		if !layer.isSliding {
			tau := inkling2LogScale(posIDs[p], ink.LogScalingNFloor, ink.LogScalingAlpha)
			if tau != 1.0 {
				for i := range qs[p] {
					qs[p][i] *= tau
				}
				for i := range rels[p] {
					rels[p][i] *= tau
				}
			}
		}
	}

	scale := 1.0 / math.Sqrt(float64(hd))
	groupSize := nH / nKV
	ctx := make([][]float64, seqLen)
	for pos := range seqLen {
		lo := 0
		if layer.slidingWindow > 0 && pos >= layer.slidingWindow {
			lo = pos - layer.slidingWindow + 1
		}
		nKeys := pos + 1 - lo
		row := make([]float64, qDim)
		logits := make([]float64, nKeys+1) // last slot is the per-token sink
		for h := range nH {
			kh := h / groupSize
			qh := qs[pos][h*hd : (h+1)*hd]
			rh := rels[pos][h*dRel : (h+1)*dRel]
			for j := lo; j <= pos; j++ {
				kj := ks[j][kh*hd : (kh+1)*hd]
				score := float64(dot(qh, kj) * scale)
				if dist := pos - j; dist >= 0 && dist < layer.relExtent {
					var bias float64
					for r := range dRel {
						bias += float64(rh[r] * layer.relProj[r*layer.relExtent+dist])
					}
					score += bias
				}
				logits[j-lo] = score
			}
			logits[nKeys] = sinks[pos][h]
			softmaxInPlace(logits)

			outHead := row[h*hd : (h+1)*hd]
			for j := lo; j <= pos; j++ {
				w := logits[j-lo]
				vj := vs[j][kh*hd : (kh+1)*hd]
				for d := range hd {
					outHead[d] += float64(w * vj[d])
				}
			}
		}
		ctx[pos] = row
	}

	gates := linearBatch(xq, layer.oGateProj, nil, qDim, hidden)
	for pos := range seqLen {
		for i := range qDim {
			ctx[pos][i] *= sigmoid(gates[pos][i])
		}
	}
	return linearBatch(ctx, layer.oLinear, nil, hidden, qDim)
}

// inkling2L2ClipInPlace multiplies each width-d row of vec by scale (when
// non-nil) and scales any row whose L2 norm exceeds threshold down by
// threshold / (norm + 1e-6).
func inkling2L2ClipInPlace(vec, scale []float64, d int, threshold float64) {
	for base := 0; base < len(vec); base += d {
		row := vec[base : base+d]
		var sq float64
		for i := range d {
			if scale != nil {
				row[i] *= scale[base+i]
			}
			v := row[i]
			sq += float64(v * v)
		}
		f := threshold / (math.Sqrt(sq) + 1e-6)
		if f < 1.0 {
			for i := range d {
				row[i] *= f
			}
		}
	}
}

// inkling2LogScale computes 1 + alpha * ln(max(1, (pos+1)/floor)).
func inkling2LogScale(pos, floor int, alpha float64) float64 {
	r := float64(pos+1) / float64(floor)
	if r <= 1.0 {
		return 1.0
	}
	return 1.0 + float64(alpha*fmath.Log(r))
}

// inkling2StaticShortConv computes (causalDepthwiseConv1d(x, taps) + x) / sqrt(K+1),
// where taps is [channels, K] with tap K-1 weighting the current position.
func inkling2StaticShortConv(xs [][]float64, taps []float64, channels, k int) [][]float64 {
	div := math.Sqrt(float64(k + 1))
	out := make([][]float64, len(xs))
	for pos := range xs {
		row := make([]float64, channels)
		for c := range channels {
			var sum float64
			for lag := range k {
				src := pos - lag
				if src < 0 {
					break
				}
				sum += float64(xs[src][c] * taps[c*k+k-1-lag])
			}
			row[c] = (sum + xs[pos][c]) / div
		}
		out[pos] = row
	}
	return out
}

// inkling2DynamicShortConv computes the full-attention dynamic short
// convolution: staticTaps is [K, channels] (row lag weights lag steps back) and
// dyn[pos] is [nKVHeads, K] (shared across each KV head's headDim channels).
// Output is (conv + x) / sqrt(2*K + 1).
func inkling2DynamicShortConv(xs [][]float64, staticTaps []float64, dyn [][]float64, nKV, headDim, k int) [][]float64 {
	channels := nKV * headDim
	div := math.Sqrt(float64(2*k + 1))
	out := make([][]float64, len(xs))
	for pos := range xs {
		row := make([]float64, channels)
		dp := dyn[pos]
		for c := range channels {
			h := c / headDim
			var sum float64
			for lag := range k {
				src := pos - lag
				if src < 0 {
					break
				}
				w := staticTaps[lag*channels+c] + dp[h*k+lag]
				sum += float64(xs[src][c] * w)
			}
			row[c] = (sum + xs[pos][c]) / div
		}
		out[pos] = row
	}
	return out
}

// evalInkling2MoE computes sigmoid top-k routing with e_score_correction_bias
// and SITU (softcapped SwiGLU) routed experts.
func (m *Model) evalInkling2MoE(layer *inkling2LoopLayer, xs [][]float64) [][]float64 {
	hidden := m.cfg.HiddenSize
	moeCfg := m.cfg.MoE
	ink := m.cfg.Inkling2Loop
	nExp := moeCfg.NumExperts
	topK := moeCfg.NumExpertsPerTok
	inter := moeCfg.IntermediateSize
	seqLen := len(xs)

	routerLogits := linearBatch(xs, layer.routerWeight, nil, nExp, hidden)
	out := make([][]float64, seqLen)
	for p := range seqLen {
		scores := make([]float64, nExp)
		sel := make([]float64, nExp)
		order := make([]int, nExp)
		for e := range nExp {
			s := sigmoid(routerLogits[p][e])
			scores[e] = s
			sel[e] = s + layer.correctionBias[e]
			order[e] = e
		}
		slices.SortStableFunc(order, func(a, b int) int {
			if sel[a] > sel[b] {
				return -1
			}
			if sel[a] < sel[b] {
				return 1
			}
			return 0
		})
		chosen := order[:topK]
		var sum float64
		for _, e := range chosen {
			sum += scores[e]
		}
		denom := sum + 1e-20
		acc := make([]float64, hidden)
		for _, e := range chosen {
			wt := (scores[e] / denom) * moeCfg.RoutedScalingFactor
			ex := &layer.experts[e]
			gate := linear(xs[p], ex.gateWeight, nil, inter, hidden)
			up := linear(xs[p], ex.upWeight, nil, inter, hidden)
			for i := range inter {
				g := gate[i]
				u := up[i]
				gCap := fmath.Tanh(g/ink.MLPGateSoftcap) * ink.MLPGateSoftcap
				uCap := fmath.Tanh(u/ink.MLPUpSoftcap) * ink.MLPUpSoftcap
				gate[i] = gCap * sigmoid(g) * uCap
			}
			eo := linear(gate, ex.downWeight, nil, hidden, inter)
			for d := range hidden {
				acc[d] += float64(wt * eo[d])
			}
		}
		out[p] = acc
	}
	return out
}
