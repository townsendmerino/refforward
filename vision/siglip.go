// SigLIP vision encoder (SiglipVisionConfig, SiglipVisionModel, and
// SiglipMultiheadAttentionPoolingHead in HF modeling_siglip.py).

package vision

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/townsendmerino/refforward/safetensors"
)

// SiglipConfig holds the resolved hyperparameters of a SiglipVisionModel.
type SiglipConfig struct {
	HiddenSize        int
	IntermediateSize  int
	NumHiddenLayers   int
	NumAttentionHeads int
	HeadDim           int
	NumChannels       int
	ImageSize         int
	PatchSize         int
	GridSize          int // ImageSize / PatchSize
	NumPatches        int // GridSize * GridSize
	HiddenAct         Activation
	LayerNormEps      float64
	VisionUseHead     *bool // nil means auto-detect from checkpoint weights
}

type rawSiglipConfig struct {
	ModelType         string          `json:"model_type"`
	VisionConfig      json.RawMessage `json:"vision_config"`
	HiddenSize        *int            `json:"hidden_size"`
	IntermediateSize  *int            `json:"intermediate_size"`
	NumHiddenLayers   *int            `json:"num_hidden_layers"`
	NumAttentionHeads *int            `json:"num_attention_heads"`
	NumChannels       *int            `json:"num_channels"`
	ImageSize         json.RawMessage `json:"image_size"`
	PatchSize         json.RawMessage `json:"patch_size"`
	HiddenAct         *string         `json:"hidden_act"`
	LayerNormEps      *float64        `json:"layer_norm_eps"`
	VisionUseHead     *bool           `json:"vision_use_head"`
}

// ParseSiglipConfig parses a SiglipVisionConfig JSON document. Both standalone
// siglip_vision_model configs and composite configs carrying a vision_config
// sub-object are accepted.
func ParseSiglipConfig(raw []byte) (SiglipConfig, error) {
	var top rawSiglipConfig
	if err := json.Unmarshal(raw, &top); err != nil {
		return SiglipConfig{}, fmt.Errorf("parse siglip config: %w", err)
	}
	src := top
	if len(top.VisionConfig) > 0 && string(top.VisionConfig) != "null" {
		var sub rawSiglipConfig
		if err := json.Unmarshal(top.VisionConfig, &sub); err != nil {
			return SiglipConfig{}, fmt.Errorf("parse siglip vision_config: %w", err)
		}
		src = sub
	}
	if src.ModelType != "" && src.ModelType != "siglip_vision_model" {
		return SiglipConfig{}, fmt.Errorf("siglip: unsupported model_type %q (want siglip_vision_model)", src.ModelType)
	}

	hidden := optInt(src.HiddenSize, 768)
	inter := optInt(src.IntermediateSize, 3072)
	nLayers := optInt(src.NumHiddenLayers, 12)
	nHeads := optInt(src.NumAttentionHeads, 12)
	nChannels := optInt(src.NumChannels, 3)
	imgSize, err := parseSquareSize(src.ImageSize, 224, "image_size")
	if err != nil {
		return SiglipConfig{}, err
	}
	patchSize, err := parseSquareSize(src.PatchSize, 16, "patch_size")
	if err != nil {
		return SiglipConfig{}, err
	}
	act, err := parseActivation(optStr(src.HiddenAct, "gelu_pytorch_tanh"))
	if err != nil {
		return SiglipConfig{}, fmt.Errorf("siglip hidden_act: %w", err)
	}
	eps := optFloat(src.LayerNormEps, 1e-6)

	if hidden <= 0 || inter <= 0 || nLayers <= 0 || nHeads <= 0 || nChannels <= 0 {
		return SiglipConfig{}, fmt.Errorf("siglip: dimensions must be positive (hidden=%d inter=%d layers=%d heads=%d channels=%d)",
			hidden, inter, nLayers, nHeads, nChannels)
	}
	if hidden%nHeads != 0 {
		return SiglipConfig{}, fmt.Errorf("siglip: hidden_size (%d) not divisible by num_attention_heads (%d)", hidden, nHeads)
	}
	if imgSize <= 0 || patchSize <= 0 || imgSize < patchSize {
		return SiglipConfig{}, fmt.Errorf("siglip: invalid image_size=%d patch_size=%d", imgSize, patchSize)
	}
	if eps <= 0 || math.IsNaN(eps) || math.IsInf(eps, 0) {
		return SiglipConfig{}, fmt.Errorf("siglip: layer_norm_eps must be positive finite, got %g", eps)
	}
	grid := imgSize / patchSize
	return SiglipConfig{
		HiddenSize:        hidden,
		IntermediateSize:  inter,
		NumHiddenLayers:   nLayers,
		NumAttentionHeads: nHeads,
		HeadDim:           hidden / nHeads,
		NumChannels:       nChannels,
		ImageSize:         imgSize,
		PatchSize:         patchSize,
		GridSize:          grid,
		NumPatches:        grid * grid,
		HiddenAct:         act,
		LayerNormEps:      eps,
		VisionUseHead:     src.VisionUseHead,
	}, nil
}

// parseSquareSize parses an integer or 2-element equal-side [s, s] JSON value.
func parseSquareSize(raw json.RawMessage, def int, field string) (int, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return def, nil
	}
	var single int
	if err := json.Unmarshal(raw, &single); err == nil {
		return single, nil
	}
	var pair []int
	if err := json.Unmarshal(raw, &pair); err == nil && len(pair) == 2 {
		if pair[0] != pair[1] {
			return 0, fmt.Errorf("siglip: non-square %s %v is not implemented", field, pair)
		}
		return pair[0], nil
	}
	return 0, fmt.Errorf("siglip: invalid %s %s", field, string(raw))
}

// SiglipOutput holds the outputs of SiglipVisionModel.Forward.
type SiglipOutput struct {
	Embeddings      [][]float64 // [numPatches][hiddenSize] after patch_embedding + position_embedding
	LayerStates     [][][]float64
	LastHiddenState [][]float64 // [numPatches][hiddenSize] after post_layernorm
	PoolerOutput    []float64   // [hiddenSize] when SiglipMultiheadAttentionPoolingHead is loaded; nil otherwise
}

type siglipEncoderLayer struct {
	ln1W, ln1B []float64
	qW, kW, vW weightMatrix
	qB, kB, vB []float64
	outW       weightMatrix
	outB       []float64
	ln2W, ln2B []float64
	mlp        mlpWeights
}

type siglipPoolHead struct {
	probe      []float64 // [hiddenSize]
	qW, kW, vW weightMatrix
	qB, kB, vB []float64
	outW       weightMatrix
	outB       []float64
	lnW, lnB   []float64
	mlp        mlpWeights
}

// SiglipModel holds loaded weights for a SiglipVisionModel. Call Close when
// done to unmap the underlying safetensors store.
type SiglipModel struct {
	cfg          SiglipConfig
	store        *safetensors.Store
	patchW       []float64 // [hidden, channels, patchSize, patchSize]
	patchB       []float64 // [hidden]
	posEmbed     []float64 // [numPatches, hidden]
	layers       []siglipEncoderLayer
	postLNWeight []float64
	postLNBias   []float64
	head         *siglipPoolHead
}

// Config returns the resolved SigLIP vision configuration.
func (m *SiglipModel) Config() SiglipConfig { return m.cfg }

// Close releases the underlying safetensors mapping.
func (m *SiglipModel) Close() error {
	if m == nil || m.store == nil {
		return nil
	}
	return m.store.Close()
}

// LoadSiglip opens a SigLIP vision checkpoint directory (config.json +
// safetensors) and validates all tensor shapes.
func LoadSiglip(dir string) (*SiglipModel, error) {
	rawCfg, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("read config.json: %w", err)
	}
	cfg, err := ParseSiglipConfig(rawCfg)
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

	pfx, err := detectPrefix(store, "embeddings.patch_embedding.weight",
		"", "vision_model.", "vision_tower.vision_model.", "model.vision_tower.vision_model.")
	if err != nil {
		return nil, fmt.Errorf("siglip: %w", err)
	}

	h := cfg.HiddenSize
	patchW, err := readTensor(store, pfx+"embeddings.patch_embedding.weight", h, cfg.NumChannels, cfg.PatchSize, cfg.PatchSize)
	if err != nil {
		return nil, err
	}
	patchB, err := readTensor(store, pfx+"embeddings.patch_embedding.bias", h)
	if err != nil {
		return nil, err
	}
	posEmbed, err := readTensor(store, pfx+"embeddings.position_embedding.weight", cfg.NumPatches, h)
	if err != nil {
		return nil, err
	}

	layers, err := loadSiglipEncoderLayers(store, pfx, cfg.NumHiddenLayers, h, cfg.IntermediateSize, cfg.HiddenAct)
	if err != nil {
		return nil, err
	}
	postLNW, err := readTensor(store, pfx+"post_layernorm.weight", h)
	if err != nil {
		return nil, err
	}
	postLNB, err := readTensor(store, pfx+"post_layernorm.bias", h)
	if err != nil {
		return nil, err
	}

	var head *siglipPoolHead
	wantHead := false
	if cfg.VisionUseHead != nil {
		wantHead = *cfg.VisionUseHead
	} else {
		wantHead = store.Has(pfx + "head.probe")
	}
	if wantHead {
		head, err = loadSiglipPoolHead(store, pfx+"head.", h, cfg.IntermediateSize, cfg.HiddenAct)
		if err != nil {
			return nil, err
		}
	}

	ok = true
	return &SiglipModel{
		cfg:          cfg,
		store:        store,
		patchW:       patchW,
		patchB:       patchB,
		posEmbed:     posEmbed,
		layers:       layers,
		postLNWeight: postLNW,
		postLNBias:   postLNB,
		head:         head,
	}, nil
}

// loadSiglipEncoderLayers loads the N SiglipEncoderLayer blocks shared by
// SigLIP and SigLIP2.
func loadSiglipEncoderLayers(store *safetensors.Store, pfx string, nLayers, h, inter int, act Activation) ([]siglipEncoderLayer, error) {
	layers := make([]siglipEncoderLayer, nLayers)
	for i := range nLayers {
		lp := fmt.Sprintf("%sencoder.layers.%d.", pfx, i)
		var l siglipEncoderLayer
		var err error
		if l.ln1W, err = readTensor(store, lp+"layer_norm1.weight", h); err != nil {
			return nil, err
		}
		if l.ln1B, err = readTensor(store, lp+"layer_norm1.bias", h); err != nil {
			return nil, err
		}
		var v safetensors.View
		if v, err = viewTensor(store, lp+"self_attn.q_proj.weight", h, h); err != nil {
			return nil, err
		}
		l.qW = matrixFromView(v)
		if l.qB, err = readTensor(store, lp+"self_attn.q_proj.bias", h); err != nil {
			return nil, err
		}
		if v, err = viewTensor(store, lp+"self_attn.k_proj.weight", h, h); err != nil {
			return nil, err
		}
		l.kW = matrixFromView(v)
		if l.kB, err = readTensor(store, lp+"self_attn.k_proj.bias", h); err != nil {
			return nil, err
		}
		if v, err = viewTensor(store, lp+"self_attn.v_proj.weight", h, h); err != nil {
			return nil, err
		}
		l.vW = matrixFromView(v)
		if l.vB, err = readTensor(store, lp+"self_attn.v_proj.bias", h); err != nil {
			return nil, err
		}
		if v, err = viewTensor(store, lp+"self_attn.out_proj.weight", h, h); err != nil {
			return nil, err
		}
		l.outW = matrixFromView(v)
		if l.outB, err = readTensor(store, lp+"self_attn.out_proj.bias", h); err != nil {
			return nil, err
		}
		if l.ln2W, err = readTensor(store, lp+"layer_norm2.weight", h); err != nil {
			return nil, err
		}
		if l.ln2B, err = readTensor(store, lp+"layer_norm2.bias", h); err != nil {
			return nil, err
		}
		l.mlp = mlpWeights{hiddenDim: h, interDim: inter, act: act}
		if v, err = viewTensor(store, lp+"mlp.fc1.weight", inter, h); err != nil {
			return nil, err
		}
		l.mlp.fc1Weight = matrixFromView(v)
		if l.mlp.fc1Bias, err = readTensor(store, lp+"mlp.fc1.bias", inter); err != nil {
			return nil, err
		}
		if v, err = viewTensor(store, lp+"mlp.fc2.weight", h, inter); err != nil {
			return nil, err
		}
		l.mlp.fc2Weight = matrixFromView(v)
		if l.mlp.fc2Bias, err = readTensor(store, lp+"mlp.fc2.bias", h); err != nil {
			return nil, err
		}
		layers[i] = l
	}
	return layers, nil
}

// loadSiglipPoolHead loads SiglipMultiheadAttentionPoolingHead (probe,
// nn.MultiheadAttention in_proj/out_proj, layernorm, and MLP).
func loadSiglipPoolHead(store *safetensors.Store, pfx string, h, inter int, act Activation) (*siglipPoolHead, error) {
	probe, err := readTensor(store, pfx+"probe", 1, 1, h)
	if err != nil {
		return nil, err
	}
	inProjW, err := viewTensor(store, pfx+"attention.in_proj_weight", 3*h, h)
	if err != nil {
		return nil, err
	}
	qView, err := inProjW.SliceRows(0, h)
	if err != nil {
		return nil, err
	}
	kView, err := inProjW.SliceRows(h, 2*h)
	if err != nil {
		return nil, err
	}
	vView, err := inProjW.SliceRows(2*h, 3*h)
	if err != nil {
		return nil, err
	}
	inProjB, err := readTensor(store, pfx+"attention.in_proj_bias", 3*h)
	if err != nil {
		return nil, err
	}
	outW, err := viewTensor(store, pfx+"attention.out_proj.weight", h, h)
	if err != nil {
		return nil, err
	}
	outB, err := readTensor(store, pfx+"attention.out_proj.bias", h)
	if err != nil {
		return nil, err
	}
	lnW, err := readTensor(store, pfx+"layernorm.weight", h)
	if err != nil {
		return nil, err
	}
	lnB, err := readTensor(store, pfx+"layernorm.bias", h)
	if err != nil {
		return nil, err
	}
	fc1W, err := viewTensor(store, pfx+"mlp.fc1.weight", inter, h)
	if err != nil {
		return nil, err
	}
	fc1B, err := readTensor(store, pfx+"mlp.fc1.bias", inter)
	if err != nil {
		return nil, err
	}
	fc2W, err := viewTensor(store, pfx+"mlp.fc2.weight", h, inter)
	if err != nil {
		return nil, err
	}
	fc2B, err := readTensor(store, pfx+"mlp.fc2.bias", h)
	if err != nil {
		return nil, err
	}
	return &siglipPoolHead{
		probe: probe,
		qW:    matrixFromView(qView),
		kW:    matrixFromView(kView),
		vW:    matrixFromView(vView),
		qB:    inProjB[:h],
		kB:    inProjB[h : 2*h],
		vB:    inProjB[2*h : 3*h],
		outW:  matrixFromView(outW),
		outB:  outB,
		lnW:   lnW,
		lnB:   lnB,
		mlp: mlpWeights{
			fc1Weight: matrixFromView(fc1W),
			fc1Bias:   fc1B,
			fc2Weight: matrixFromView(fc2W),
			fc2Bias:   fc2B,
			hiddenDim: h,
			interDim:  inter,
			act:       act,
		},
	}, nil
}

// Forward runs SiglipVisionModel on a single CHW image [numChannels, height, width]
// with interpolate_pos_encoding=false (height and width must equal ImageSize).
func (m *SiglipModel) Forward(pixelValues []float64, height, width int) (*SiglipOutput, error) {
	cfg := m.cfg
	if height != cfg.ImageSize || width != cfg.ImageSize {
		return nil, fmt.Errorf("siglip: image size %dx%d != config image_size %d (interpolate_pos_encoding is not implemented)",
			height, width, cfg.ImageSize)
	}
	wantLen := cfg.NumChannels * height * width
	if len(pixelValues) != wantLen {
		return nil, fmt.Errorf("siglip: pixel_values len %d != %d (%dx%dx%d)", len(pixelValues), wantLen, cfg.NumChannels, height, width)
	}

	h := cfg.HiddenSize
	hidden := conv2dPatch(pixelValues, cfg.NumChannels, height, width, m.patchW, m.patchB, h, cfg.PatchSize, cfg.PatchSize)
	for pos := range cfg.NumPatches {
		posRow := m.posEmbed[pos*h : (pos+1)*h]
		for d := range h {
			hidden[pos][d] += posRow[d]
		}
	}
	embeds := clone2D(hidden)

	layerStates := runSiglipEncoder(hidden, m.layers, cfg.NumAttentionHeads, cfg.HeadDim, cfg.LayerNormEps, nil)

	last := make([][]float64, len(hidden))
	for pos := range hidden {
		last[pos] = layerNorm(hidden[pos], m.postLNWeight, m.postLNBias, cfg.LayerNormEps)
	}

	var pooler []float64
	if m.head != nil {
		pooler = evalSiglipPoolHead(last, m.head, cfg.NumAttentionHeads, cfg.HeadDim, cfg.LayerNormEps, nil)
	}
	return &SiglipOutput{
		Embeddings:      embeds,
		LayerStates:     layerStates,
		LastHiddenState: last,
		PoolerOutput:    pooler,
	}, nil
}

// runSiglipEncoder executes SiglipEncoder layers in place on hidden and returns
// a copy of each layer's output. keyMask may be nil (unmasked bidirectional).
func runSiglipEncoder(hidden [][]float64, layers []siglipEncoderLayer, nHeads, headDim int, eps float64, keyMask []bool) [][][]float64 {
	h := nHeads * headDim
	scale := 1.0 / math.Sqrt(float64(headDim))
	spec := attnSpec{
		nHeads:  nHeads,
		headDim: headDim,
		scale:   scale,
		keyMask: keyMask,
	}
	states := make([][][]float64, len(layers))
	for i := range layers {
		l := &layers[i]
		norm1 := make([][]float64, len(hidden))
		for pos := range hidden {
			norm1[pos] = layerNorm(hidden[pos], l.ln1W, l.ln1B, eps)
		}
		qs := linearBatch(norm1, l.qW, l.qB, h, h)
		ks := linearBatch(norm1, l.kW, l.kB, h, h)
		vs := linearBatch(norm1, l.vW, l.vB, h, h)
		attnCtx := attendHeads(qs, ks, vs, spec)
		attnOut := linearBatch(attnCtx, l.outW, l.outB, h, h)
		addResidual(hidden, attnOut)

		norm2 := make([][]float64, len(hidden))
		for pos := range hidden {
			norm2[pos] = layerNorm(hidden[pos], l.ln2W, l.ln2B, eps)
		}
		mlpOut := evalMLP(norm2, &l.mlp)
		addResidual(hidden, mlpOut)
		states[i] = clone2D(hidden)
	}
	return states
}

// evalSiglipPoolHead runs SiglipMultiheadAttentionPoolingHead (single-query
// cross-attention from learned probe to hiddenState, followed by pre-LN MLP
// residual).
func evalSiglipPoolHead(hiddenState [][]float64, head *siglipPoolHead, nHeads, headDim int, eps float64, keyMask []bool) []float64 {
	h := nHeads * headDim
	qs := linearBatch([][]float64{head.probe}, head.qW, head.qB, h, h)
	ks := linearBatch(hiddenState, head.kW, head.kB, h, h)
	vs := linearBatch(hiddenState, head.vW, head.vB, h, h)
	ctx := attendHeads(qs, ks, vs, attnSpec{
		nHeads:  nHeads,
		headDim: headDim,
		scale:   1.0 / math.Sqrt(float64(headDim)),
		keyMask: keyMask,
	})
	attnOut := linearBatch(ctx, head.outW, head.outB, h, h)
	normed := [][]float64{layerNorm(attnOut[0], head.lnW, head.lnB, eps)}
	mlpOut := evalMLP(normed, &head.mlp)
	out := make([]float64, h)
	for i := range h {
		out[i] = attnOut[0][i] + mlpOut[0][i]
	}
	return out
}

func clone2D(xs [][]float64) [][]float64 {
	out := make([][]float64, len(xs))
	for i, row := range xs {
		cp := make([]float64, len(row))
		copy(cp, row)
		out[i] = cp
	}
	return out
}
