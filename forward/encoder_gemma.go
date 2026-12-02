// EmbeddingGemma 2 bidirectional encoder loading and forward pass.
//
// Backbone matches Gemma 4 (standard RMSNorm without +1, per-head Q/K RMSNorm
// and weightless V RMSNorm, attention scaling 1.0, dual head dims and KV head
// counts, dual RoPE thetas, 4-norm sandwich, gelu_pytorch_tanh GeGLU,
// projection-only PLE, and per-layer layer_scalar) with bidirectional attention
// (inclusive radius |q - k| <= sliding_window on sliding layers, full on global
// layers) followed by a final RMSNorm and linear embedding_projection.

package forward

import (
	"fmt"
	"math"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

type gemmaEncoderLayer struct {
	attnPreNorm  []float64
	attnPostNorm []float64
	mlpPreNorm   []float64
	mlpPostNorm  []float64

	qWeight weightMatrix
	kWeight weightMatrix
	vWeight weightMatrix
	oWeight weightMatrix
	qNorm   []float64
	kNorm   []float64

	gateWeight weightMatrix
	upWeight   weightMatrix
	downWeight weightMatrix

	ple         *gemmaPLELayer
	layerScalar float64

	headDim       int
	numKVHeads    int
	slidingWindow int
	invFreq       []float64
}

type gemmaEncoderModel struct {
	embedTokens         safetensors.View
	pleModelProjection  weightMatrix // [numLayers*pleDim, hiddenSize]
	pleProjectionNorm   []float64    // [pleDim]
	hasPLE              bool
	layers              []gemmaEncoderLayer
	finalNorm           []float64
	embeddingProjection weightMatrix // [embeddingDim, hiddenSize]
}

func loadEmbeddingGemma2Encoder(cfg config.Encoder, store *safetensors.Store) (*Encoder, error) {
	pfx := ""
	switch {
	case store.Has("language_model.embed_tokens.weight"):
		pfx = "language_model."
	case store.Has("embed_tokens.weight"):
		pfx = ""
	default:
		return nil, fmt.Errorf("missing embedding_gemma2 embed_tokens.weight tensor")
	}

	hSize := cfg.HiddenSize
	inter := cfg.IntermediateSize
	embDim := cfg.OutputDim()

	embView, err := viewTensor(store, pfx+"embed_tokens.weight", cfg.VocabSize, hSize)
	if err != nil {
		return nil, err
	}

	g := &gemmaEncoderModel{
		embedTokens: embView,
		layers:      make([]gemmaEncoderLayer, cfg.NumHiddenLayers),
	}

	if cfg.HiddenSizePerLayerInput > 0 {
		packedDim := cfg.NumHiddenLayers * cfg.HiddenSizePerLayerInput
		projV, err := viewTensor(store, pfx+"ple.per_layer_model_projection.weight", packedDim, hSize)
		if err != nil {
			return nil, err
		}
		projNorm, err := readTensor(store, pfx+"ple.per_layer_projection_norm.weight", cfg.HiddenSizePerLayerInput)
		if err != nil {
			return nil, err
		}
		g.pleModelProjection = contigMatrix(projV)
		g.pleProjectionNorm = projNorm
		g.hasPLE = true
	}

	for i := range cfg.NumHiddenLayers {
		lc := cfg.Layers[i]
		lpfx := fmt.Sprintf("%slayers.%d.", pfx, i)
		l := &g.layers[i]
		l.headDim = lc.HeadDim
		l.numKVHeads = lc.NumKeyValueHeads
		l.slidingWindow = lc.SlidingWindow
		l.invFreq = ropeInvFreq(lc.RotaryDim, lc.RopeTheta)

		qDim := cfg.NumAttentionHeads * lc.HeadDim
		kvDim := lc.NumKeyValueHeads * lc.HeadDim

		if l.attnPreNorm, err = readTensor(store, lpfx+"input_layernorm.weight", hSize); err != nil {
			return nil, err
		}
		if l.attnPostNorm, err = readTensor(store, lpfx+"post_attention_layernorm.weight", hSize); err != nil {
			return nil, err
		}
		if l.mlpPreNorm, err = readTensor(store, lpfx+"pre_feedforward_layernorm.weight", hSize); err != nil {
			return nil, err
		}
		if l.mlpPostNorm, err = readTensor(store, lpfx+"post_feedforward_layernorm.weight", hSize); err != nil {
			return nil, err
		}

		v, err := viewTensor(store, lpfx+"self_attn.q_proj.weight", qDim, hSize)
		if err != nil {
			return nil, err
		}
		l.qWeight = contigMatrix(v)
		if v, err = viewTensor(store, lpfx+"self_attn.k_proj.weight", kvDim, hSize); err != nil {
			return nil, err
		}
		l.kWeight = contigMatrix(v)
		if v, err = viewTensor(store, lpfx+"self_attn.v_proj.weight", kvDim, hSize); err != nil {
			return nil, err
		}
		l.vWeight = contigMatrix(v)
		if v, err = viewTensor(store, lpfx+"self_attn.o_proj.weight", hSize, qDim); err != nil {
			return nil, err
		}
		l.oWeight = contigMatrix(v)

		if l.qNorm, err = readTensor(store, lpfx+"self_attn.q_norm.weight", lc.HeadDim); err != nil {
			return nil, err
		}
		if l.kNorm, err = readTensor(store, lpfx+"self_attn.k_norm.weight", lc.HeadDim); err != nil {
			return nil, err
		}

		if v, err = viewTensor(store, lpfx+"mlp.gate_proj.weight", inter, hSize); err != nil {
			return nil, err
		}
		l.gateWeight = contigMatrix(v)
		if v, err = viewTensor(store, lpfx+"mlp.up_proj.weight", inter, hSize); err != nil {
			return nil, err
		}
		l.upWeight = contigMatrix(v)
		if v, err = viewTensor(store, lpfx+"mlp.down_proj.weight", hSize, inter); err != nil {
			return nil, err
		}
		l.downWeight = contigMatrix(v)

		if g.hasPLE {
			pleDim := cfg.HiddenSizePerLayerInput
			gateV, err := viewTensor(store, lpfx+"ple_block.per_layer_input_gate.weight", pleDim, hSize)
			if err != nil {
				return nil, err
			}
			projV, err := viewTensor(store, lpfx+"ple_block.per_layer_projection.weight", hSize, pleDim)
			if err != nil {
				return nil, err
			}
			postNorm, err := readTensor(store, lpfx+"ple_block.post_per_layer_input_norm.weight", hSize)
			if err != nil {
				return nil, err
			}
			l.ple = &gemmaPLELayer{
				inputGate:  contigMatrix(gateV),
				projection: contigMatrix(projV),
				postNorm:   postNorm,
			}
		}

		sc, err := readTensor(store, lpfx+"layer_scalar", 1)
		if err != nil {
			return nil, err
		}
		l.layerScalar = sc[0]
	}

	if g.finalNorm, err = readTensor(store, pfx+"norm.weight", hSize); err != nil {
		return nil, err
	}
	projV, err := viewTensor(store, pfx+"embedding_projection.weight", embDim, hSize)
	if err != nil {
		return nil, err
	}
	g.embeddingProjection = contigMatrix(projV)

	return &Encoder{
		cfg:   cfg,
		store: store,
		gemma: g,
	}, nil
}

// bidirWindowRange returns the half-open key index range [start, end) visible
// to query position pos in a sequence of length seqLen under a bidirectional
// sliding window of inclusive radius window (|pos - k| <= window), or
// [0, seqLen) when window <= 0 (full bidirectional attention).
func bidirWindowRange(pos, seqLen, window int) (int, int) {
	if window <= 0 {
		return 0, seqLen
	}
	return max(0, pos-window), min(seqLen, pos+window+1)
}

// HiddenStatesWithLayers runs the bidirectional encoder pass and also returns
// the per-layer hidden states [num_layers+1][seqLen][hidden_size] (entry 0 is
// the initial scaled embedding; entry num_layers is the post-final-norm state
// before embedding_projection). Currently implemented for embedding_gemma2.
func (e *Encoder) HiddenStatesWithLayers(inputIDs []int) (lastHidden [][]float64, layerStates [][][]float64, err error) {
	if e.closed {
		return nil, nil, fmt.Errorf("encoder is closed")
	}
	if len(inputIDs) == 0 {
		return nil, nil, fmt.Errorf("inputIDs must be non-empty")
	}
	if e.gemma == nil {
		return nil, nil, fmt.Errorf("HiddenStatesWithLayers is only implemented for embedding_gemma2")
	}
	return e.forwardEmbeddingGemma2(inputIDs, true)
}

func (e *Encoder) forwardEmbeddingGemma2(inputIDs []int, recordLayers bool) ([][]float64, [][][]float64, error) {
	g := e.gemma
	cfg := e.cfg
	seqLen := len(inputIDs)
	hSize := cfg.HiddenSize
	eps := cfg.LayerNormEps
	embScale := math.Sqrt(float64(hSize))

	// Scaled token embeddings: embed_tokens[id] * sqrt(hidden_size).
	x := make([][]float64, seqLen)
	for pos, id := range inputIDs {
		if id < 0 || id >= cfg.VocabSize {
			return nil, nil, fmt.Errorf("token id %d at pos %d out of vocab range [0, %d)", id, pos, cfg.VocabSize)
		}
		row := make([]float64, hSize)
		if err := g.embedTokens.DecodeFloat64(row, id*hSize); err != nil {
			return nil, nil, fmt.Errorf("decode embedding row %d: %w", id, err)
		}
		for d := range hSize {
			row[d] *= embScale
		}
		x[pos] = row
	}

	var layerStates [][][]float64
	if recordLayers {
		layerStates = make([][][]float64, cfg.NumHiddenLayers+1)
		layerStates[0] = cloneMatrix2D(x)
	}

	// Projection-only per-layer embeddings:
	// ple[pos][l] = rmsNorm(per_layer_model_projection(emb[pos])[l] / sqrt(hidden_size)).
	var pleInputs [][][]float64
	if g.hasPLE {
		pleDim := cfg.HiddenSizePerLayerInput
		packedDim := cfg.NumHiddenLayers * pleDim
		projScale := 1.0 / embScale
		projRaw := linearBatch(x, g.pleModelProjection, nil, packedDim, hSize)
		pleInputs = make([][][]float64, seqLen)
		for pos := range seqLen {
			perLayer := make([][]float64, cfg.NumHiddenLayers)
			for l := range cfg.NumHiddenLayers {
				lo := l * pleDim
				slice := make([]float64, pleDim)
				for d := range pleDim {
					slice[d] = projRaw[pos][lo+d] * projScale
				}
				perLayer[l] = rmsNorm(slice, g.pleProjectionNorm, eps)
			}
			pleInputs[pos] = perLayer
		}
	}

	for l := range g.layers {
		layer := &g.layers[l]

		// Attention sublayer with 4-norm sandwich.
		attnIn := make([][]float64, seqLen)
		for pos := range seqLen {
			attnIn[pos] = rmsNorm(x[pos], layer.attnPreNorm, eps)
		}
		attnOut := e.embeddingGemma2Attention(layer, attnIn)
		for pos := range seqLen {
			normed := rmsNorm(attnOut[pos], layer.attnPostNorm, eps)
			for d := range hSize {
				x[pos][d] += normed[d]
			}
		}

		// MLP sublayer with 4-norm sandwich.
		mlpIn := make([][]float64, seqLen)
		for pos := range seqLen {
			mlpIn[pos] = rmsNorm(x[pos], layer.mlpPreNorm, eps)
		}
		mlpOut := evalGatedMLP(mlpIn, layer.gateWeight, layer.upWeight, layer.downWeight, hSize, cfg.IntermediateSize, cfg.HiddenAct)
		for pos := range seqLen {
			normed := rmsNorm(mlpOut[pos], layer.mlpPostNorm, eps)
			for d := range hSize {
				x[pos][d] += normed[d]
			}
		}

		// Per-layer input gate + projection + post-norm residual.
		if layer.ple != nil {
			pleForLayer := make([][]float64, seqLen)
			for pos := range seqLen {
				pleForLayer[pos] = pleInputs[pos][l]
			}
			applyPLELayer(x, pleForLayer, layer.ple, cfg.HiddenAct, eps)
		}

		// Per-layer output scalar.
		sc := layer.layerScalar
		for pos := range seqLen {
			for d := range hSize {
				x[pos][d] *= sc
			}
		}

		if recordLayers && l < cfg.NumHiddenLayers-1 {
			layerStates[l+1] = cloneMatrix2D(x)
		}
	}

	// Final RMSNorm (hidden_size) -> linear embedding_projection (embedding_dim).
	for pos := range seqLen {
		x[pos] = rmsNorm(x[pos], g.finalNorm, eps)
	}
	projected := linearBatch(x, g.embeddingProjection, nil, cfg.OutputDim(), hSize)
	if recordLayers {
		layerStates[cfg.NumHiddenLayers] = cloneMatrix2D(projected)
	}
	return projected, layerStates, nil
}

func (e *Encoder) embeddingGemma2Attention(layer *gemmaEncoderLayer, h [][]float64) [][]float64 {
	seqLen := len(h)
	hSize := e.cfg.HiddenSize
	nHeads := e.cfg.NumAttentionHeads
	nKV := layer.numKVHeads
	headDim := layer.headDim
	qDim := nHeads * headDim
	kvDim := nKV * headDim
	groupSize := nHeads / nKV
	eps := e.cfg.LayerNormEps

	qs := linearBatch(h, layer.qWeight, nil, qDim, hSize)
	ks := linearBatch(h, layer.kWeight, nil, kvDim, hSize)
	vs := linearBatch(h, layer.vWeight, nil, kvDim, hSize)

	applyQKNorm(qs, layer.qNorm, config.QKNormPerHead, config.NormRMS, nHeads, headDim, eps)
	applyQKNorm(ks, layer.kNorm, config.QKNormPerHead, config.NormRMS, nKV, headDim, eps)
	for pos := range seqLen {
		p := [3]int{pos, 0, 0}
		applyRoPE(qs[pos], nHeads, headDim, p, layer.invFreq, 1.0, config.MRoPENone, nil)
		applyRoPE(ks[pos], nKV, headDim, p, layer.invFreq, 1.0, config.MRoPENone, nil)
	}
	applyVNorm(vs, nKV, headDim, eps)

	attnOuts := make([][]float64, seqLen)
	for pos := range seqLen {
		attnOut := make([]float64, qDim)
		kStart, kEnd := bidirWindowRange(pos, seqLen, layer.slidingWindow)
		nKeys := kEnd - kStart
		scores := make([]float64, nKeys)
		for hd := range nHeads {
			kvHead := hd / groupSize
			qHead := qs[pos][hd*headDim : (hd+1)*headDim]
			for k := range nKeys {
				t := kStart + k
				kHead := ks[t][kvHead*headDim : (kvHead+1)*headDim]
				// Gemma 4 / EmbeddingGemma 2 attention scaling is 1.0.
				scores[k] = dot(qHead, kHead)
			}
			softmaxInPlace(scores)
			outHead := attnOut[hd*headDim : (hd+1)*headDim]
			for k := range nKeys {
				w := scores[k]
				t := kStart + k
				vHead := vs[t][kvHead*headDim : (kvHead+1)*headDim]
				for d := range headDim {
					outHead[d] += float64(w * vHead[d])
				}
			}
		}
		attnOuts[pos] = attnOut
	}
	return linearBatch(attnOuts, layer.oWeight, nil, hSize, qDim)
}

func cloneMatrix2D(src [][]float64) [][]float64 {
	dst := make([][]float64, len(src))
	for i := range src {
		dst[i] = append([]float64(nil), src[i]...)
	}
	return dst
}
