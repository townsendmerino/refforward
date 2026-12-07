// Gemma 4 decoder extensions: Per-Layer Embeddings (PLE), parallel dense GeGLU +
// routed MoE FFN block, and multi-position logits / PLE inspection helpers.

package forward

import (
	"fmt"
	"math"
	"time"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

// gemmaPLEModel holds the model-level Gemma 4 Per-Layer Embedding weights.
type gemmaPLEModel struct {
	embedTokensPerLayer safetensors.View // [pleVocab, numLayers*pleDim]
	modelProjection     weightMatrix     // [numLayers*pleDim, hiddenSize]
	projectionNorm      []float64        // [pleDim]
}

// gemmaPLELayer holds one decoder layer's Gemma 4 PLE gating and projection weights.
type gemmaPLELayer struct {
	inputGate  weightMatrix // [pleDim, hiddenSize]
	projection weightMatrix // [hiddenSize, pleDim]
	postNorm   []float64    // [hiddenSize]
}

// gemma4MoEBlock holds the parallel routed MoE branch and extra sandwich norms
// on Gemma 4 MoE layers (enable_moe_block=true).
type gemma4MoEBlock struct {
	postFFNNorm1   []float64       // [hiddenSize], after dense MLP
	routerScale    []float64       // [hiddenSize], scales weightless-RMSNormed residual
	routerProj     weightMatrix    // [numExperts, hiddenSize]
	perExpertScale []float64       // [numExperts], scales top-k probabilities
	preFFNNorm2    []float64       // [hiddenSize], before experts
	experts        []decoderExpert // [numExperts] GeGLU experts
	postFFNNorm2   []float64       // [hiddenSize], after experts
}

func loadGemmaPLEModel(cfg config.Llama, store *safetensors.Store, basePfx string) (*gemmaPLEModel, error) {
	packedDim := cfg.NumHiddenLayers * cfg.HiddenSizePerLayerInput
	embPerLayer, err := viewTensor(store, basePfx+"embed_tokens_per_layer.weight", cfg.VocabSizePerLayerInput, packedDim)
	if err != nil {
		return nil, err
	}
	projView, err := viewTensor(store, basePfx+"per_layer_model_projection.weight", packedDim, cfg.HiddenSize)
	if err != nil {
		return nil, err
	}
	projNorm, err := readTensor(store, basePfx+"per_layer_projection_norm.weight", cfg.HiddenSizePerLayerInput)
	if err != nil {
		return nil, err
	}
	return &gemmaPLEModel{
		embedTokensPerLayer: embPerLayer,
		modelProjection:     contigMatrix(projView),
		projectionNorm:      projNorm,
	}, nil
}

func loadGemmaPLELayer(store *safetensors.Store, pfx string, pleDim, hSize int) (*gemmaPLELayer, error) {
	gateV, err := viewTensor(store, pfx+"per_layer_input_gate.weight", pleDim, hSize)
	if err != nil {
		return nil, err
	}
	projV, err := viewTensor(store, pfx+"per_layer_projection.weight", hSize, pleDim)
	if err != nil {
		return nil, err
	}
	postNorm, err := readTensor(store, pfx+"post_per_layer_input_norm.weight", hSize)
	if err != nil {
		return nil, err
	}
	return &gemmaPLELayer{
		inputGate:  contigMatrix(gateV),
		projection: contigMatrix(projV),
		postNorm:   postNorm,
	}, nil
}

func loadGemma4MoEBlock(cfg config.Llama, store *safetensors.Store, pfx string) (*gemma4MoEBlock, error) {
	hSize := cfg.HiddenSize
	moeCfg := cfg.MoE
	nExp := moeCfg.NumExperts
	moeInter := moeCfg.IntermediateSize

	post1, err := readTensor(store, pfx+"post_feedforward_layernorm_1.weight", hSize)
	if err != nil {
		return nil, err
	}
	routerScale, err := readTensor(store, pfx+"router.scale", hSize)
	if err != nil {
		return nil, err
	}
	routerProjV, err := viewTensor(store, pfx+"router.proj.weight", nExp, hSize)
	if err != nil {
		return nil, err
	}
	perExpScale, err := readTensor(store, pfx+"router.per_expert_scale", nExp)
	if err != nil {
		return nil, err
	}
	pre2, err := readTensor(store, pfx+"pre_feedforward_layernorm_2.weight", hSize)
	if err != nil {
		return nil, err
	}
	experts := make([]decoderExpert, nExp)
	if err := loadStackedExperts(store, pfx+"experts.", nExp, hSize, moeInter, experts); err != nil {
		return nil, err
	}
	post2, err := readTensor(store, pfx+"post_feedforward_layernorm_2.weight", hSize)
	if err != nil {
		return nil, err
	}
	return &gemma4MoEBlock{
		postFFNNorm1:   post1,
		routerScale:    routerScale,
		routerProj:     contigMatrix(routerProjV),
		perExpertScale: perExpScale,
		preFFNNorm2:    pre2,
		experts:        experts,
		postFFNNorm2:   post2,
	}, nil
}

// projectPLE computes the context-aware per-layer embeddings [seqLen][nLayers][pleDim]
// from the scaled token embeddings emb:
//
//	per_layer_projection_norm(reshape(per_layer_model_projection(emb) / sqrt(hidden)))
//
// It is all of EmbeddingGemma 2's PLE and one of Gemma 4's two branches.
func projectPLE(emb [][]float64, proj weightMatrix, norm []float64, nLayers, pleDim int, eps float64) [][][]float64 {
	hSize := len(emb[0])
	scale := 1.0 / math.Sqrt(float64(hSize))
	projected := linearBatch(emb, proj, nil, nLayers*pleDim, hSize)
	out := make([][][]float64, len(emb))
	for pos, row := range projected {
		for d := range row {
			row[d] *= scale
		}
		out[pos] = make([][]float64, nLayers)
		for l := range nLayers {
			out[pos][l] = rmsNorm(row[l*pleDim:(l+1)*pleDim], norm, eps)
		}
	}
	return out
}

// computePLEInputs computes Gemma 4's per-layer embeddings [seqLen][numLayers][pleDim]:
//
//	tokPLE = embed_tokens_per_layer[id] * sqrt(pleDim)
//	ctxPLE = per_layer_projection_norm(reshape(per_layer_model_projection(emb) / sqrt(hidden)))
//	ple    = (ctxPLE + tokPLE) / sqrt(2)
func (m *Model) computePLEInputs(inputIDs []int, emb [][]float64) ([][][]float64, error) {
	seqLen := len(emb)
	if len(inputIDs) != seqLen {
		return nil, fmt.Errorf("PLE requires inputIDs matching sequence length (%d != %d)", len(inputIDs), seqLen)
	}
	nLayers := m.cfg.NumHiddenLayers
	pleDim := m.cfg.HiddenSizePerLayerInput
	packedDim := nLayers * pleDim
	tokScale := math.Sqrt(float64(pleDim))
	combineScale := 1.0 / math.Sqrt2

	// Context-aware branch.
	out := projectPLE(emb, m.ple.modelProjection, m.ple.projectionNorm, nLayers, pleDim, m.cfg.RMSNormEps)

	// Token-identity branch + combine.
	tokBuf := make([]float64, packedDim)
	for pos, id := range inputIDs {
		if id < 0 || id >= m.cfg.VocabSizePerLayerInput {
			return nil, fmt.Errorf("token id %d at pos %d out of vocab_size_per_layer_input range [0, %d)", id, pos, m.cfg.VocabSizePerLayerInput)
		}
		if err := m.ple.embedTokensPerLayer.DecodeFloat64(tokBuf, id*packedDim); err != nil {
			return nil, fmt.Errorf("decode per-layer embedding row %d: %w", id, err)
		}
		for l := range nLayers {
			lo := l * pleDim
			ple := out[pos][l]
			for d := range pleDim {
				tokVal := float64(tokBuf[lo+d] * tokScale)
				ple[d] = (ple[d] + tokVal) * combineScale
			}
		}
	}
	return out, nil
}

// applyPLELayer applies Gemma 4's per-layer input gate, elementwise multiply
// with per-layer embedding, projection back to hidden_size, post-norm, and
// residual add in place:
//
//	x += post_per_layer_input_norm(per_layer_projection(act(per_layer_input_gate(x)) * ple))
func applyPLELayer(x [][]float64, pleForLayer [][]float64, ple *gemmaPLELayer, act config.Activation, eps float64) {
	hSize := len(x[0])
	pleDim := len(pleForLayer[0])
	gated := linearBatch(x, ple.inputGate, nil, pleDim, hSize)
	for pos := range gated {
		for d := range pleDim {
			gated[pos][d] = applyAct(gated[pos][d], act) * pleForLayer[pos][d]
		}
	}
	projected := linearBatch(gated, ple.projection, nil, hSize, pleDim)
	for pos := range x {
		normed := rmsNorm(projected[pos], ple.postNorm, eps)
		for d := range hSize {
			x[pos][d] += normed[d]
		}
	}
}

// evalGemma4ParallelFFN evaluates Gemma 4's parallel dense GeGLU + routed MoE
// FFN sub-block (Gemma4TextDecoderLayer.forward when enable_moe_block=true),
// returning the post_feedforward_layernorm output ready to add to residual:
//
//	h1 = post_feedforward_layernorm_1(mlp(pre_feedforward_layernorm(residual)))
//	r  = rmsNormNoScale(residual) * router.scale * (1/sqrt(hidden))
//	w, idx = softmaxTopK(router.proj(r), renorm=true) * per_expert_scale[idx]
//	h2 = post_feedforward_layernorm_2(experts(pre_feedforward_layernorm_2(residual), idx, w))
//	delta = post_feedforward_layernorm(h1 + h2)
func evalGemma4ParallelFFN(residual [][]float64, layer *llamaLayer, cfg config.Llama) [][]float64 {
	seqLen := len(residual)
	hSize := cfg.HiddenSize
	eps := cfg.RMSNormEps
	block := layer.gemma4MoE
	moeCfg := cfg.MoE

	// Branch 1: dense GeGLU MLP.
	denseIn := make([][]float64, seqLen)
	for pos := range seqLen {
		denseIn[pos] = rmsNorm(residual[pos], layer.mlpPreNorm, eps)
	}
	inter := layer.intermediateSize
	if inter == 0 {
		inter = cfg.IntermediateSize
	}
	denseOut := evalGatedMLP(denseIn, layer.gateWeight, layer.upWeight, layer.downWeight, hSize, inter, cfg.HiddenAct)
	h1 := make([][]float64, seqLen)
	for pos := range seqLen {
		h1[pos] = rmsNorm(denseOut[pos], block.postFFNNorm1, eps)
	}

	// Branch 2: router over weightless-RMSNormed residual + scaled router.scale.
	invRootH := 1.0 / math.Sqrt(float64(hSize))
	routerIn := make([][]float64, seqLen)
	for pos := range seqLen {
		normed := rmsNormNoScale(residual[pos], eps)
		for d := range hSize {
			normed[d] = normed[d] * block.routerScale[d] * invRootH
		}
		routerIn[pos] = normed
	}
	routerLogits := linearBatch(routerIn, block.routerProj, nil, moeCfg.NumExperts, hSize)
	topWeights, topExperts := routeTokens(routerLogits, moeRouterSpec{
		router:              config.RouterSoftmax,
		topK:                moeCfg.NumExpertsPerTok,
		normP:               1.0,
		routedScalingFactor: 1.0,
		perExpertScale:      block.perExpertScale,
	})

	moeIn := make([][]float64, seqLen)
	for pos := range seqLen {
		moeIn[pos] = rmsNorm(residual[pos], block.preFFNNorm2, eps)
	}
	moeOut := dispatchMoEExperts(moeIn, moeCfg.NumExperts, topWeights, topExperts, false, func(expertIdx int, expIn [][]float64) [][]float64 {
		exp := block.experts[expertIdx]
		return evalGatedMLP(expIn, exp.gateWeight, exp.upWeight, exp.downWeight, hSize, moeCfg.IntermediateSize, cfg.HiddenAct)
	})
	h2 := make([][]float64, seqLen)
	for pos := range seqLen {
		h2[pos] = rmsNorm(moeOut[pos], block.postFFNNorm2, eps)
	}

	// Combine both branches and apply the shared post_feedforward_layernorm.
	delta := make([][]float64, seqLen)
	combined := make([]float64, hSize)
	for pos := range seqLen {
		for d := range hSize {
			combined[d] = h1[pos][d] + h2[pos][d]
		}
		delta[pos] = rmsNorm(combined, layer.mlpPostNorm, eps)
	}
	return delta
}

// AllLogits runs a full-sequence causal forward pass on inputIDs and returns
// the vocabulary logits for every position [len(inputIDs)][vocab_size].
func (m *Model) AllLogits(inputIDs []int) ([][]float64, error) {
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
	hidden, err := m.forwardHidden(x, inputIDs, defaultPositions(len(inputIDs)), nil, nil, 1, 1, time.Now(), nil)
	if err != nil {
		return nil, err
	}
	all := make([][]float64, len(hidden))
	for pos := range hidden {
		all[pos] = m.projectLogits(hidden[pos])
	}
	return all, nil
}

// PLEInputs returns the flattened Gemma 4 per-layer embeddings of shape
// [len(inputIDs)][num_hidden_layers * hidden_size_per_layer_input].
func (m *Model) PLEInputs(inputIDs []int) ([][]float64, error) {
	if m.closed {
		return nil, fmt.Errorf("model is closed")
	}
	if m.ple == nil {
		return nil, fmt.Errorf("model does not have per-layer embeddings")
	}
	if len(inputIDs) == 0 {
		return nil, fmt.Errorf("inputIDs must be non-empty")
	}
	emb, err := m.embed(inputIDs)
	if err != nil {
		return nil, err
	}
	ple, err := m.computePLEInputs(inputIDs, emb)
	if err != nil {
		return nil, err
	}
	nLayers := m.cfg.NumHiddenLayers
	pleDim := m.cfg.HiddenSizePerLayerInput
	flat := make([][]float64, len(ple))
	for pos := range ple {
		row := make([]float64, 0, nLayers*pleDim)
		for l := range nLayers {
			row = append(row, ple[pos][l]...)
		}
		flat[pos] = row
	}
	return flat, nil
}
