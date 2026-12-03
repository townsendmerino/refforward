// Gemma 4 vision encoder and multimodal embedder (Gemma4VisionConfig,
// Gemma4ClippableLinear, Gemma4VisionPatchEmbedder, Gemma4VisionEncoder,
// Gemma4VisionPooler, Gemma4VisionModel, and Gemma4MultimodalEmbedder in HF
// modeling_gemma4.py).

package vision

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/townsendmerino/refforward/safetensors"
)

// Gemma4VisionConfig holds the resolved hyperparameters of a Gemma4VisionModel
// (and optional Gemma4MultimodalEmbedder when text_config.hidden_size is set).
type Gemma4VisionConfig struct {
	HiddenSize            int
	IntermediateSize      int
	NumHiddenLayers       int
	NumAttentionHeads     int
	NumKeyValueHeads      int
	HeadDim               int
	PatchSize             int
	PatchInputDim         int // 3 * PatchSize * PatchSize
	PoolingKernelSize     int
	PositionEmbeddingSize int
	RMSNormEps            float64
	HiddenAct             Activation
	RopeTheta             float64
	UseClippedLinears     bool
	Standardize           bool
	TextHiddenSize        int // 0 if no text_config / embedder projection
}

type rawGemma4RoPE struct {
	RopeType  string   `json:"rope_type"`
	RopeTheta *float64 `json:"rope_theta"`
}

type rawGemma4VisionConfig struct {
	ModelType    string          `json:"model_type"`
	VisionConfig json.RawMessage `json:"vision_config"`
	TextConfig   *struct {
		HiddenSize *int `json:"hidden_size"`
	} `json:"text_config"`
	HiddenSize            *int           `json:"hidden_size"`
	IntermediateSize      *int           `json:"intermediate_size"`
	NumHiddenLayers       *int           `json:"num_hidden_layers"`
	NumAttentionHeads     *int           `json:"num_attention_heads"`
	NumKeyValueHeads      *int           `json:"num_key_value_heads"`
	HeadDim               *int           `json:"head_dim"`
	HiddenActivation      *string        `json:"hidden_activation"`
	RMSNormEps            *float64       `json:"rms_norm_eps"`
	AttentionBias         *bool          `json:"attention_bias"`
	RopeParameters        *rawGemma4RoPE `json:"rope_parameters"`
	PoolingKernelSize     *int           `json:"pooling_kernel_size"`
	PatchSize             *int           `json:"patch_size"`
	PositionEmbeddingSize *int           `json:"position_embedding_size"`
	UseClippedLinears     *bool          `json:"use_clipped_linears"`
	Standardize           *bool          `json:"standardize"`
}

// ParseGemma4VisionConfig parses a Gemma4VisionConfig JSON document, either
// standalone ("gemma4_vision") or nested under vision_config in a composite
// "gemma4" config.
func ParseGemma4VisionConfig(raw []byte) (Gemma4VisionConfig, error) {
	var top rawGemma4VisionConfig
	if err := json.Unmarshal(raw, &top); err != nil {
		return Gemma4VisionConfig{}, fmt.Errorf("parse gemma4 vision config: %w", err)
	}
	textHidden := 0
	if top.TextConfig != nil && top.TextConfig.HiddenSize != nil {
		textHidden = *top.TextConfig.HiddenSize
	}
	src := top
	if len(top.VisionConfig) > 0 && string(top.VisionConfig) != "null" {
		var sub rawGemma4VisionConfig
		if err := json.Unmarshal(top.VisionConfig, &sub); err != nil {
			return Gemma4VisionConfig{}, fmt.Errorf("parse gemma4 vision_config: %w", err)
		}
		src = sub
	}
	if src.ModelType != "" && src.ModelType != "gemma4_vision" {
		return Gemma4VisionConfig{}, fmt.Errorf("gemma4 vision: unsupported model_type %q (want gemma4_vision)", src.ModelType)
	}
	if src.AttentionBias != nil && *src.AttentionBias {
		return Gemma4VisionConfig{}, fmt.Errorf("gemma4 vision: attention_bias=true is not implemented (Gemma4ClippableLinear is bias-free)")
	}

	hidden := optInt(src.HiddenSize, 768)
	inter := optInt(src.IntermediateSize, 3072)
	nLayers := optInt(src.NumHiddenLayers, 16)
	nHeads := optInt(src.NumAttentionHeads, 12)
	nKVHeads := optInt(src.NumKeyValueHeads, nHeads)
	headDim := optInt(src.HeadDim, 64)
	patchSize := optInt(src.PatchSize, 16)
	poolK := optInt(src.PoolingKernelSize, 3)
	posSize := optInt(src.PositionEmbeddingSize, 10*1024)
	rmsEps := optFloat(src.RMSNormEps, 1e-6)
	act, err := parseActivation(optStr(src.HiddenActivation, "gelu_pytorch_tanh"))
	if err != nil {
		return Gemma4VisionConfig{}, fmt.Errorf("gemma4 vision hidden_activation: %w", err)
	}
	clipped := src.UseClippedLinears != nil && *src.UseClippedLinears
	standardize := src.Standardize != nil && *src.Standardize

	ropeTheta := 100.0
	if src.RopeParameters != nil {
		if src.RopeParameters.RopeType != "" && src.RopeParameters.RopeType != "default" {
			return Gemma4VisionConfig{}, fmt.Errorf("gemma4 vision: rope_type %q is not implemented (want default)", src.RopeParameters.RopeType)
		}
		if src.RopeParameters.RopeTheta != nil {
			ropeTheta = *src.RopeParameters.RopeTheta
		}
	}

	if hidden <= 0 || inter <= 0 || nLayers <= 0 || nHeads <= 0 || nKVHeads <= 0 || headDim <= 0 || patchSize <= 0 || poolK <= 0 || posSize <= 0 {
		return Gemma4VisionConfig{}, fmt.Errorf("gemma4 vision: dimensions must be positive (hidden=%d inter=%d layers=%d heads=%d kvHeads=%d headDim=%d patch=%d pool=%d posSize=%d)",
			hidden, inter, nLayers, nHeads, nKVHeads, headDim, patchSize, poolK, posSize)
	}
	if nHeads%nKVHeads != 0 {
		return Gemma4VisionConfig{}, fmt.Errorf("gemma4 vision: num_attention_heads (%d) not divisible by num_key_value_heads (%d)", nHeads, nKVHeads)
	}
	if headDim%4 != 0 {
		return Gemma4VisionConfig{}, fmt.Errorf("gemma4 vision: head_dim (%d) must be divisible by 4 for 2D RoPE", headDim)
	}
	if rmsEps <= 0 || math.IsNaN(rmsEps) || math.IsInf(rmsEps, 0) {
		return Gemma4VisionConfig{}, fmt.Errorf("gemma4 vision: rms_norm_eps must be positive finite, got %g", rmsEps)
	}
	if ropeTheta <= 0 || math.IsNaN(ropeTheta) || math.IsInf(ropeTheta, 0) {
		return Gemma4VisionConfig{}, fmt.Errorf("gemma4 vision: rope_theta must be positive finite, got %g", ropeTheta)
	}
	if textHidden < 0 {
		return Gemma4VisionConfig{}, fmt.Errorf("gemma4 vision: text_config.hidden_size must be non-negative, got %d", textHidden)
	}

	return Gemma4VisionConfig{
		HiddenSize:            hidden,
		IntermediateSize:      inter,
		NumHiddenLayers:       nLayers,
		NumAttentionHeads:     nHeads,
		NumKeyValueHeads:      nKVHeads,
		HeadDim:               headDim,
		PatchSize:             patchSize,
		PatchInputDim:         3 * patchSize * patchSize,
		PoolingKernelSize:     poolK,
		PositionEmbeddingSize: posSize,
		RMSNormEps:            rmsEps,
		HiddenAct:             act,
		RopeTheta:             ropeTheta,
		UseClippedLinears:     clipped,
		Standardize:           standardize,
		TextHiddenSize:        textHidden,
	}, nil
}

// Gemma4VisionOutput holds the outputs of Gemma4VisionModel.Forward.
type Gemma4VisionOutput struct {
	// LastHiddenState is [numSoftTokens][hiddenSize] after spatial pooling,
	// sqrt(hiddenSize) scaling, and optional standardization.
	LastHiddenState [][]float64
	// Projected is [numSoftTokens][textHiddenSize] after Gemma4MultimodalEmbedder
	// (weightless RMSNorm + linear projection), or nil when no embedder weight is loaded.
	Projected [][]float64
}

type gemma4ClippableLinear struct {
	w      weightMatrix
	clip   bool
	inMin  float64
	inMax  float64
	outMin float64
	outMax float64
}

type gemma4VisionLayer struct {
	inputNormW    []float64
	qProj         gemma4ClippableLinear
	kProj         gemma4ClippableLinear
	vProj         gemma4ClippableLinear
	oProj         gemma4ClippableLinear
	qNormW        []float64
	kNormW        []float64
	postAttnNormW []float64
	preFFNNormW   []float64
	gateProj      gemma4ClippableLinear
	upProj        gemma4ClippableLinear
	downProj      gemma4ClippableLinear
	postFFNNormW  []float64
}

// Gemma4VisionModel holds loaded weights for Gemma4VisionModel and optional
// Gemma4MultimodalEmbedder. Call Close when done to unmap the safetensors store.
type Gemma4VisionModel struct {
	cfg        Gemma4VisionConfig
	store      *safetensors.Store
	inputProjW weightMatrix // [hiddenSize, 3*patchSize^2]
	posTable   []float64    // [2, positionEmbeddingSize, hiddenSize]
	layers     []gemma4VisionLayer
	stdBias    []float64 // [hiddenSize] when Standardize
	stdScale   []float64 // [hiddenSize] when Standardize
	hasEmbed   bool
	embedProjW weightMatrix // [textHiddenSize, hiddenSize]
	invFreq    []float64    // [headDim/4]
}

// Config returns the resolved Gemma 4 vision configuration.
func (m *Gemma4VisionModel) Config() Gemma4VisionConfig { return m.cfg }

// Close releases the underlying safetensors mapping.
func (m *Gemma4VisionModel) Close() error {
	if m == nil || m.store == nil {
		return nil
	}
	return m.store.Close()
}

// LoadGemma4Vision opens a Gemma 4 vision checkpoint directory (config.json +
// safetensors) and validates all tensor shapes. If an embed_vision projection
// tensor is present alongside text_config.hidden_size, Gemma4MultimodalEmbedder
// weights are loaded as well.
func LoadGemma4Vision(dir string) (*Gemma4VisionModel, error) {
	rawCfg, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("read config.json: %w", err)
	}
	cfg, err := ParseGemma4VisionConfig(rawCfg)
	if err != nil {
		return nil, err
	}
	store, err := safetensors.OpenDir(dir)
	if err != nil {
		return nil, err
	}
	ok := false
	defer func() {
		if !ok {
			_ = store.Close()
		}
	}()

	pfx, err := detectPrefix(store, "patch_embedder.input_proj.weight",
		"", "vision_tower.", "model.vision_tower.")
	if err != nil {
		return nil, fmt.Errorf("gemma4 vision: %w", err)
	}

	h := cfg.HiddenSize
	inter := cfg.IntermediateSize
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim

	inProjView, err := viewTensor(store, pfx+"patch_embedder.input_proj.weight", h, cfg.PatchInputDim)
	if err != nil {
		return nil, err
	}
	posTable, err := readTensor(store, pfx+"patch_embedder.position_embedding_table", 2, cfg.PositionEmbeddingSize, h)
	if err != nil {
		return nil, err
	}

	layers := make([]gemma4VisionLayer, cfg.NumHiddenLayers)
	for i := range cfg.NumHiddenLayers {
		lp := fmt.Sprintf("%sencoder.layers.%d.", pfx, i)
		var l gemma4VisionLayer
		if l.inputNormW, err = readTensor(store, lp+"input_layernorm.weight", h); err != nil {
			return nil, err
		}
		if l.qProj, err = loadGemma4ClippableLinear(store, lp+"self_attn.q_proj", qDim, h, cfg.UseClippedLinears); err != nil {
			return nil, err
		}
		if l.kProj, err = loadGemma4ClippableLinear(store, lp+"self_attn.k_proj", kvDim, h, cfg.UseClippedLinears); err != nil {
			return nil, err
		}
		if l.vProj, err = loadGemma4ClippableLinear(store, lp+"self_attn.v_proj", kvDim, h, cfg.UseClippedLinears); err != nil {
			return nil, err
		}
		if l.oProj, err = loadGemma4ClippableLinear(store, lp+"self_attn.o_proj", h, qDim, cfg.UseClippedLinears); err != nil {
			return nil, err
		}
		if l.qNormW, err = readTensor(store, lp+"self_attn.q_norm.weight", cfg.HeadDim); err != nil {
			return nil, err
		}
		if l.kNormW, err = readTensor(store, lp+"self_attn.k_norm.weight", cfg.HeadDim); err != nil {
			return nil, err
		}
		if l.postAttnNormW, err = readTensor(store, lp+"post_attention_layernorm.weight", h); err != nil {
			return nil, err
		}
		if l.preFFNNormW, err = readTensor(store, lp+"pre_feedforward_layernorm.weight", h); err != nil {
			return nil, err
		}
		if l.gateProj, err = loadGemma4ClippableLinear(store, lp+"mlp.gate_proj", inter, h, cfg.UseClippedLinears); err != nil {
			return nil, err
		}
		if l.upProj, err = loadGemma4ClippableLinear(store, lp+"mlp.up_proj", inter, h, cfg.UseClippedLinears); err != nil {
			return nil, err
		}
		if l.downProj, err = loadGemma4ClippableLinear(store, lp+"mlp.down_proj", h, inter, cfg.UseClippedLinears); err != nil {
			return nil, err
		}
		if l.postFFNNormW, err = readTensor(store, lp+"post_feedforward_layernorm.weight", h); err != nil {
			return nil, err
		}
		layers[i] = l
	}

	var stdBias, stdScale []float64
	if cfg.Standardize {
		if stdBias, err = readTensor(store, pfx+"std_bias", h); err != nil {
			return nil, err
		}
		if stdScale, err = readTensor(store, pfx+"std_scale", h); err != nil {
			return nil, err
		}
	}

	var hasEmbed bool
	var embedProjW weightMatrix
	if epfx, err := detectPrefix(store, "embedding_projection.weight",
		"embed_vision.", "model.embed_vision.", ""); err == nil {
		meta, _ := store.Meta(epfx + "embedding_projection.weight")
		textH := cfg.TextHiddenSize
		if textH == 0 && len(meta.Shape) == 2 {
			textH = meta.Shape[0]
			cfg.TextHiddenSize = textH
		}
		v, err := viewTensor(store, epfx+"embedding_projection.weight", textH, h)
		if err != nil {
			return nil, err
		}
		embedProjW = matrixFromView(v)
		hasEmbed = true
	}

	ok = true
	return &Gemma4VisionModel{
		cfg:        cfg,
		store:      store,
		inputProjW: matrixFromView(inProjView),
		posTable:   posTable,
		layers:     layers,
		stdBias:    stdBias,
		stdScale:   stdScale,
		hasEmbed:   hasEmbed,
		embedProjW: embedProjW,
		invFreq:    vision2DRoPEInvFreq(cfg.HeadDim/2, cfg.RopeTheta),
	}, nil
}

func loadGemma4ClippableLinear(store *safetensors.Store, pfx string, outDim, inDim int, clip bool) (gemma4ClippableLinear, error) {
	v, err := viewTensor(store, pfx+".linear.weight", outDim, inDim)
	if err != nil {
		return gemma4ClippableLinear{}, err
	}
	cl := gemma4ClippableLinear{w: matrixFromView(v), clip: clip}
	if clip {
		readScalar := func(suffix string) (float64, error) {
			data, err := readTensor(store, pfx+"."+suffix)
			if err != nil {
				return 0, err
			}
			return data[0], nil
		}
		if cl.inMin, err = readScalar("input_min"); err != nil {
			return gemma4ClippableLinear{}, err
		}
		if cl.inMax, err = readScalar("input_max"); err != nil {
			return gemma4ClippableLinear{}, err
		}
		if cl.outMin, err = readScalar("output_min"); err != nil {
			return gemma4ClippableLinear{}, err
		}
		if cl.outMax, err = readScalar("output_max"); err != nil {
			return gemma4ClippableLinear{}, err
		}
	}
	return cl, nil
}

func evalGemma4ClippableLinear(xs [][]float64, cl *gemma4ClippableLinear, outDim, inDim int) [][]float64 {
	in := xs
	if cl.clip {
		in = make([][]float64, len(xs))
		for pos, row := range xs {
			cp := make([]float64, inDim)
			for i, v := range row {
				cp[i] = min(max(v, cl.inMin), cl.inMax)
			}
			in[pos] = cp
		}
	}
	ys := linearBatch(in, cl.w, nil, outDim, inDim)
	if cl.clip {
		for pos := range ys {
			for i, v := range ys[pos] {
				ys[pos][i] = min(max(v, cl.outMin), cl.outMax)
			}
		}
	}
	return ys
}

// Forward runs Gemma4VisionModel (and Gemma4MultimodalEmbedder if loaded) on
// one image's pre-patchified pixel_values [numPatches][3*patchSize^2] (in
// [0, 1], rescaled internally to [-1, 1]) and 2D (x, y) pixel_position_ids
// [numPatches][2] where (-1, -1) marks padding patches.
func (m *Gemma4VisionModel) Forward(patches [][]float64, positionIDs [][2]int) (*Gemma4VisionOutput, error) {
	cfg := m.cfg
	numPatches := len(patches)
	if numPatches == 0 {
		return nil, fmt.Errorf("gemma4 vision: patches must be non-empty")
	}
	if len(positionIDs) != numPatches {
		return nil, fmt.Errorf("gemma4 vision: position_ids len %d != patches len %d", len(positionIDs), numPatches)
	}
	k := cfg.PoolingKernelSize
	k2 := k * k
	if numPatches%k2 != 0 {
		return nil, fmt.Errorf("gemma4 vision: num_patches (%d) not divisible by pooling_kernel_size^2 (%d)", numPatches, k2)
	}
	for i, p := range patches {
		if len(p) != cfg.PatchInputDim {
			return nil, fmt.Errorf("gemma4 vision: patch[%d] len %d != %d", i, len(p), cfg.PatchInputDim)
		}
	}

	h := cfg.HiddenSize
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim

	// Detect padding positions (-1, -1) and validate non-padded coordinate bounds.
	padding := make([]bool, numPatches)
	hasPad := false
	for i, pos := range positionIDs {
		if pos[0] == -1 && pos[1] == -1 {
			padding[i] = true
			hasPad = true
			continue
		}
		if pos[0] < 0 || pos[0] >= cfg.PositionEmbeddingSize || pos[1] < 0 || pos[1] >= cfg.PositionEmbeddingSize {
			return nil, fmt.Errorf("gemma4 vision: position_ids[%d]=%v out of [0, %d)", i, pos, cfg.PositionEmbeddingSize)
		}
	}

	// Patch embedder: rescale 2*(x - 0.5) -> input_proj -> add factorized (x, y) pos embedding.
	rescaled := make([][]float64, numPatches)
	for i, p := range patches {
		row := make([]float64, cfg.PatchInputDim)
		for j, v := range p {
			row[j] = 2.0 * (v - 0.5)
		}
		rescaled[i] = row
	}
	hidden := linearBatch(rescaled, m.inputProjW, nil, h, cfg.PatchInputDim)
	yTableOff := cfg.PositionEmbeddingSize * h
	for i, pos := range positionIDs {
		if padding[i] {
			continue
		}
		xEmb := m.posTable[pos[0]*h : (pos[0]+1)*h]
		yEmb := m.posTable[yTableOff+pos[1]*h : yTableOff+(pos[1]+1)*h]
		for d := range h {
			hidden[i][d] += xEmb[d] + yEmb[d]
		}
	}

	// 2D multidimensional RoPE tables (split head_dim into two independent halves).
	cosTable, sinTable := vision2DRoPECosSin(positionIDs, m.invFreq)

	var keyMask []bool
	if hasPad {
		keyMask = make([]bool, numPatches)
		for i, isPad := range padding {
			keyMask[i] = !isPad
		}
	}
	spec := attnSpec{
		nHeads:   cfg.NumAttentionHeads,
		nKVHeads: cfg.NumKeyValueHeads,
		headDim:  cfg.HeadDim,
		scale:    1.0, // Gemma4VisionAttention uses scaling=1.0 (Q/K/V are RMS-normalized)
		keyMask:  keyMask,
	}

	// Encoder layers: 4-norm sandwich with Q/K/V RMSNorm, 2D RoPE, and clippable linears.
	for i := range m.layers {
		l := &m.layers[i]

		norm1 := make([][]float64, numPatches)
		for pos := range numPatches {
			norm1[pos] = rmsNorm(hidden[pos], l.inputNormW, cfg.RMSNormEps)
		}
		qs := evalGemma4ClippableLinear(norm1, &l.qProj, qDim, h)
		ks := evalGemma4ClippableLinear(norm1, &l.kProj, kvDim, h)
		vs := evalGemma4ClippableLinear(norm1, &l.vProj, kvDim, h)

		applyPerHeadRMSNorm(qs, l.qNormW, cfg.NumAttentionHeads, cfg.HeadDim, cfg.RMSNormEps)
		applyPerHeadRMSNorm(ks, l.kNormW, cfg.NumKeyValueHeads, cfg.HeadDim, cfg.RMSNormEps)
		applyPerHeadRMSNorm(vs, nil, cfg.NumKeyValueHeads, cfg.HeadDim, cfg.RMSNormEps)

		applyGemma4Vision2DRoPE(qs, cosTable, sinTable, cfg.NumAttentionHeads, cfg.HeadDim)
		applyGemma4Vision2DRoPE(ks, cosTable, sinTable, cfg.NumKeyValueHeads, cfg.HeadDim)

		attnCtx := attendHeads(qs, ks, vs, spec)
		attnOut := evalGemma4ClippableLinear(attnCtx, &l.oProj, h, qDim)
		for pos := range numPatches {
			attnOut[pos] = rmsNorm(attnOut[pos], l.postAttnNormW, cfg.RMSNormEps)
		}
		addResidual(hidden, attnOut)

		norm2 := make([][]float64, numPatches)
		for pos := range numPatches {
			norm2[pos] = rmsNorm(hidden[pos], l.preFFNNormW, cfg.RMSNormEps)
		}
		gate := evalGemma4ClippableLinear(norm2, &l.gateProj, cfg.IntermediateSize, h)
		up := evalGemma4ClippableLinear(norm2, &l.upProj, cfg.IntermediateSize, h)
		for pos := range numPatches {
			for d := range cfg.IntermediateSize {
				gate[pos][d] = applyAct(gate[pos][d], cfg.HiddenAct) * up[pos][d]
			}
		}
		mlpOut := evalGemma4ClippableLinear(gate, &l.downProj, h, cfg.IntermediateSize)
		for pos := range numPatches {
			mlpOut[pos] = rmsNorm(mlpOut[pos], l.postFFNNormW, cfg.RMSNormEps)
		}
		addResidual(hidden, mlpOut)
	}

	// Spatial pooler: zero padding patches, k x k average pool by (x, y) positions,
	// strip unpopulated buckets, scale by sqrt(hiddenSize), and optionally standardize.
	for i, isPad := range padding {
		if isPad {
			clear(hidden[i])
		}
	}

	outputLen := numPatches / k2
	var pooled [][]float64
	if k > 1 {
		maxX := 0
		for _, pos := range positionIDs {
			cx := max(pos[0], 0)
			maxX = max(maxX, cx)
		}
		strideY := (maxX + 1) / k
		buckets := make([][]float64, outputLen)
		for b := range outputLen {
			buckets[b] = make([]float64, h)
		}
		hit := make([]bool, outputLen)
		invK2 := 1.0 / float64(k2)
		for i, pos := range positionIDs {
			cx := max(pos[0], 0)
			cy := max(pos[1], 0)
			b := (cx / k) + strideY*(cy/k)
			if b < 0 || b >= outputLen {
				return nil, fmt.Errorf("gemma4 vision: patch %d pos %v maps to pool bucket %d outside [0, %d)", i, pos, b, outputLen)
			}
			hit[b] = true
			dst := buckets[b]
			src := hidden[i]
			for d := range h {
				dst[d] += float64(invK2 * src[d])
			}
		}
		pooled = make([][]float64, 0, outputLen)
		for b, ok := range hit {
			if ok {
				pooled = append(pooled, buckets[b])
			}
		}
	} else {
		pooled = make([][]float64, 0, numPatches)
		for i, isPad := range padding {
			if !isPad {
				pooled = append(pooled, hidden[i])
			}
		}
	}

	rootH := math.Sqrt(float64(h))
	for i := range pooled {
		for d := range h {
			v := float64(pooled[i][d] * rootH)
			if cfg.Standardize {
				v = (v - m.stdBias[d]) * m.stdScale[d]
			}
			pooled[i][d] = v
		}
	}

	var projected [][]float64
	if m.hasEmbed {
		normed := make([][]float64, len(pooled))
		for i, row := range pooled {
			normed[i] = rmsNorm(row, nil, cfg.RMSNormEps)
		}
		projected = linearBatch(normed, m.embedProjW, nil, cfg.TextHiddenSize, h)
	}

	return &Gemma4VisionOutput{
		LastHiddenState: pooled,
		Projected:       projected,
	}, nil
}

// applyGemma4Vision2DRoPE applies Gemma 4's split-axis 2D RoPE in place: each
// head [headDim] is split into two [headDim/2] halves (x and y), and standard
// half-split rotate_half is applied independently within each half.
func applyGemma4Vision2DRoPE(vecs, cosTable, sinTable [][]float64, nHeads, headDim int) {
	spatialDim := headDim / 2
	halfSpatial := spatialDim / 2
	for pos, row := range vecs {
		cs := cosTable[pos]
		sn := sinTable[pos]
		for hd := range nHeads {
			head := row[hd*headDim : (hd+1)*headDim]
			// Axis 0 (x): channels [0 : spatialDim]
			for j := range halfSpatial {
				x1 := head[j]
				x2 := head[j+halfSpatial]
				c := cs[j]
				s := sn[j]
				head[j] = float64(x1*c) - float64(x2*s)
				head[j+halfSpatial] = float64(x2*c) + float64(x1*s)
			}
			// Axis 1 (y): channels [spatialDim : headDim]
			for j := range halfSpatial {
				x1 := head[spatialDim+j]
				x2 := head[spatialDim+j+halfSpatial]
				c := cs[halfSpatial+j]
				s := sn[halfSpatial+j]
				head[spatialDim+j] = float64(x1*c) - float64(x2*s)
				head[spatialDim+j+halfSpatial] = float64(x2*c) + float64(x1*s)
			}
		}
	}
}
