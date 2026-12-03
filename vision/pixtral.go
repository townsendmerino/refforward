// Pixtral vision encoder (PixtralVisionConfig, PixtralRotaryEmbedding,
// PixtralAttention, PixtralMLP, and PixtralVisionModel in HF
// modeling_pixtral.py).

package vision

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/townsendmerino/refforward/internal/fmath"
	"github.com/townsendmerino/refforward/safetensors"
)

const pixtralRMSNormEps = 1e-5

// PixtralConfig holds the resolved hyperparameters of a PixtralVisionModel.
type PixtralConfig struct {
	HiddenSize        int
	IntermediateSize  int
	NumHiddenLayers   int
	NumAttentionHeads int
	HeadDim           int
	NumChannels       int
	ImageSize         int
	PatchSize         int
	MaxPatchesPerSide int // ImageSize / PatchSize
	HiddenAct         Activation
	RopeTheta         float64
}

type rawPixtralRoPE struct {
	RopeType  string   `json:"rope_type"`
	RopeTheta *float64 `json:"rope_theta"`
}

type rawPixtralConfig struct {
	ModelType         string          `json:"model_type"`
	VisionConfig      json.RawMessage `json:"vision_config"`
	HiddenSize        *int            `json:"hidden_size"`
	IntermediateSize  *int            `json:"intermediate_size"`
	NumHiddenLayers   *int            `json:"num_hidden_layers"`
	NumAttentionHeads *int            `json:"num_attention_heads"`
	HeadDim           *int            `json:"head_dim"`
	NumChannels       *int            `json:"num_channels"`
	ImageSize         json.RawMessage `json:"image_size"`
	PatchSize         json.RawMessage `json:"patch_size"`
	HiddenAct         *string         `json:"hidden_act"`
	RopeTheta         *float64        `json:"rope_theta"`
	RopeParameters    *rawPixtralRoPE `json:"rope_parameters"`
}

// ParsePixtralConfig parses a PixtralVisionConfig JSON document. Both
// standalone "pixtral" configs and composite configs (such as "mistral3")
// carrying a vision_config sub-object are accepted.
func ParsePixtralConfig(raw []byte) (PixtralConfig, error) {
	var top rawPixtralConfig
	if err := json.Unmarshal(raw, &top); err != nil {
		return PixtralConfig{}, fmt.Errorf("parse pixtral config: %w", err)
	}
	src := top
	if len(top.VisionConfig) > 0 && string(top.VisionConfig) != "null" {
		var sub rawPixtralConfig
		if err := json.Unmarshal(top.VisionConfig, &sub); err != nil {
			return PixtralConfig{}, fmt.Errorf("parse pixtral vision_config: %w", err)
		}
		src = sub
	}
	if src.ModelType != "" && src.ModelType != "pixtral" {
		return PixtralConfig{}, fmt.Errorf("pixtral: unsupported model_type %q (want pixtral)", src.ModelType)
	}

	hidden := optInt(src.HiddenSize, 1024)
	inter := optInt(src.IntermediateSize, 4096)
	nLayers := optInt(src.NumHiddenLayers, 24)
	nHeads := optInt(src.NumAttentionHeads, 16)
	nChannels := optInt(src.NumChannels, 3)
	imgSize, err := parseSquareSize(src.ImageSize, 1024, "image_size")
	if err != nil {
		return PixtralConfig{}, err
	}
	patchSize, err := parseSquareSize(src.PatchSize, 16, "patch_size")
	if err != nil {
		return PixtralConfig{}, err
	}
	act, err := parseActivation(optStr(src.HiddenAct, "gelu"))
	if err != nil {
		return PixtralConfig{}, fmt.Errorf("pixtral hidden_act: %w", err)
	}

	ropeTheta := optFloat(src.RopeTheta, 10000.0)
	if src.RopeParameters != nil {
		if src.RopeParameters.RopeType != "" && src.RopeParameters.RopeType != "default" {
			return PixtralConfig{}, fmt.Errorf("pixtral: rope_type %q is not implemented (want default)", src.RopeParameters.RopeType)
		}
		if src.RopeParameters.RopeTheta != nil {
			ropeTheta = *src.RopeParameters.RopeTheta
		}
	}

	if hidden <= 0 || inter <= 0 || nLayers <= 0 || nHeads <= 0 || nChannels <= 0 {
		return PixtralConfig{}, fmt.Errorf("pixtral: dimensions must be positive (hidden=%d inter=%d layers=%d heads=%d channels=%d)",
			hidden, inter, nLayers, nHeads, nChannels)
	}
	if hidden%nHeads != 0 {
		return PixtralConfig{}, fmt.Errorf("pixtral: hidden_size (%d) not divisible by num_attention_heads (%d)", hidden, nHeads)
	}
	headDim := hidden / nHeads
	if src.HeadDim != nil && *src.HeadDim != headDim {
		return PixtralConfig{}, fmt.Errorf("pixtral: head_dim (%d) != hidden_size/num_attention_heads (%d)", *src.HeadDim, headDim)
	}
	if headDim%2 != 0 {
		return PixtralConfig{}, fmt.Errorf("pixtral: head_dim (%d) must be even for 2D RoPE", headDim)
	}
	if imgSize <= 0 || patchSize <= 0 || imgSize < patchSize {
		return PixtralConfig{}, fmt.Errorf("pixtral: invalid image_size=%d patch_size=%d", imgSize, patchSize)
	}
	if ropeTheta <= 0 || math.IsNaN(ropeTheta) || math.IsInf(ropeTheta, 0) {
		return PixtralConfig{}, fmt.Errorf("pixtral: rope_theta must be positive finite, got %g", ropeTheta)
	}
	return PixtralConfig{
		HiddenSize:        hidden,
		IntermediateSize:  inter,
		NumHiddenLayers:   nLayers,
		NumAttentionHeads: nHeads,
		HeadDim:           headDim,
		NumChannels:       nChannels,
		ImageSize:         imgSize,
		PatchSize:         patchSize,
		MaxPatchesPerSide: imgSize / patchSize,
		HiddenAct:         act,
		RopeTheta:         ropeTheta,
	}, nil
}

// PixtralImage is one CHW pixel tensor [numChannels, Height, Width] passed to
// PixtralModel.Forward.
type PixtralImage struct {
	Pixels []float64
	Height int
	Width  int
}

// PixtralOutput holds per-stage outputs of PixtralModel.Forward concatenated
// across all input images in order.
type PixtralOutput struct {
	Conv            [][]float64   // [totalPatches][hiddenSize] after patch_conv
	LNPre           [][]float64   // [totalPatches][hiddenSize] after ln_pre
	LayerStates     [][][]float64 // [numLayers][totalPatches][hiddenSize]
	LastHiddenState [][]float64   // [totalPatches][hiddenSize] (alias of final layer)
	Grids           [][2]int      // per-image [gridH, gridW] patch counts
}

type pixtralLayer struct {
	attnNormW  []float64
	qW, kW, vW weightMatrix
	oW         weightMatrix
	ffnNormW   []float64
	mlp        gatedMLPWeights
}

// PixtralModel holds loaded weights for a PixtralVisionModel. Call Close when
// done to unmap the underlying safetensors store.
type PixtralModel struct {
	cfg     PixtralConfig
	store   *safetensors.Store
	patchW  []float64 // [hidden, channels, patchSize, patchSize]
	lnPreW  []float64 // [hidden]
	layers  []pixtralLayer
	invFreq []float64 // [headDim/2]: 1 / ropeTheta^(2i/headDim)
}

// Config returns the resolved Pixtral vision configuration.
func (m *PixtralModel) Config() PixtralConfig { return m.cfg }

// Close releases the underlying safetensors mapping.
func (m *PixtralModel) Close() error {
	if m == nil || m.store == nil {
		return nil
	}
	return m.store.Close()
}

// LoadPixtral opens a Pixtral vision checkpoint directory (config.json +
// safetensors) and validates all tensor shapes.
func LoadPixtral(dir string) (*PixtralModel, error) {
	rawCfg, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("read config.json: %w", err)
	}
	cfg, err := ParsePixtralConfig(rawCfg)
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

	pfx, err := detectPrefix(store, "patch_conv.weight",
		"", "vision_tower.", "model.vision_tower.", "vision_encoder.")
	if err != nil {
		return nil, fmt.Errorf("pixtral: %w", err)
	}

	h := cfg.HiddenSize
	inter := cfg.IntermediateSize
	patchW, err := readTensor(store, pfx+"patch_conv.weight", h, cfg.NumChannels, cfg.PatchSize, cfg.PatchSize)
	if err != nil {
		return nil, err
	}
	lnPreW, err := readTensor(store, pfx+"ln_pre.weight", h)
	if err != nil {
		return nil, err
	}

	layers := make([]pixtralLayer, cfg.NumHiddenLayers)
	for i := range cfg.NumHiddenLayers {
		lp := fmt.Sprintf("%stransformer.layers.%d.", pfx, i)
		var l pixtralLayer
		if l.attnNormW, err = readTensor(store, lp+"attention_norm.weight", h); err != nil {
			return nil, err
		}
		var v safetensors.View
		if v, err = viewTensor(store, lp+"attention.q_proj.weight", h, h); err != nil {
			return nil, err
		}
		l.qW = matrixFromView(v)
		if v, err = viewTensor(store, lp+"attention.k_proj.weight", h, h); err != nil {
			return nil, err
		}
		l.kW = matrixFromView(v)
		if v, err = viewTensor(store, lp+"attention.v_proj.weight", h, h); err != nil {
			return nil, err
		}
		l.vW = matrixFromView(v)
		if v, err = viewTensor(store, lp+"attention.o_proj.weight", h, h); err != nil {
			return nil, err
		}
		l.oW = matrixFromView(v)
		if l.ffnNormW, err = readTensor(store, lp+"ffn_norm.weight", h); err != nil {
			return nil, err
		}
		l.mlp = gatedMLPWeights{hiddenDim: h, interDim: inter, act: cfg.HiddenAct}
		if v, err = viewTensor(store, lp+"feed_forward.gate_proj.weight", inter, h); err != nil {
			return nil, err
		}
		l.mlp.gateWeight = matrixFromView(v)
		if v, err = viewTensor(store, lp+"feed_forward.up_proj.weight", inter, h); err != nil {
			return nil, err
		}
		l.mlp.upWeight = matrixFromView(v)
		if v, err = viewTensor(store, lp+"feed_forward.down_proj.weight", h, inter); err != nil {
			return nil, err
		}
		l.mlp.downWeight = matrixFromView(v)
		layers[i] = l
	}

	half := cfg.HeadDim / 2
	invFreq := make([]float64, half)
	for i := range half {
		invFreq[i] = 1.0 / fmath.Pow(cfg.RopeTheta, float64(2*i)/float64(cfg.HeadDim))
	}

	ok = true
	return &PixtralModel{
		cfg:     cfg,
		store:   store,
		patchW:  patchW,
		lnPreW:  lnPreW,
		layers:  layers,
		invFreq: invFreq,
	}, nil
}

// Forward runs PixtralVisionModel over one or more images concatenated into a
// single sequence with 2D axial RoPE and block-diagonal per-image attention.
func (m *PixtralModel) Forward(images []PixtralImage) (*PixtralOutput, error) {
	if len(images) == 0 {
		return nil, fmt.Errorf("pixtral: at least one image is required")
	}
	cfg := m.cfg
	h := cfg.HiddenSize

	var hidden [][]float64
	var coords [][2]int
	var spanStart, spanEnd []int
	grids := make([][2]int, len(images))

	for idx, im := range images {
		if im.Height < cfg.PatchSize || im.Width < cfg.PatchSize {
			return nil, fmt.Errorf("pixtral: image[%d] size %dx%d smaller than patch_size %d", idx, im.Height, im.Width, cfg.PatchSize)
		}
		wantLen := cfg.NumChannels * im.Height * im.Width
		if len(im.Pixels) != wantLen {
			return nil, fmt.Errorf("pixtral: image[%d] pixels len %d != %d (%dx%dx%d)", idx, len(im.Pixels), wantLen, cfg.NumChannels, im.Height, im.Width)
		}
		gh := im.Height / cfg.PatchSize
		gw := im.Width / cfg.PatchSize
		if gh > cfg.MaxPatchesPerSide || gw > cfg.MaxPatchesPerSide {
			return nil, fmt.Errorf("pixtral: image[%d] patch grid %dx%d exceeds max_patches_per_side %d", idx, gh, gw, cfg.MaxPatchesPerSide)
		}
		grids[idx] = [2]int{gh, gw}
		patches := conv2dPatch(im.Pixels, cfg.NumChannels, im.Height, im.Width, m.patchW, nil, h, cfg.PatchSize, cfg.PatchSize)
		start := len(hidden)
		end := start + len(patches)
		hidden = append(hidden, patches...)
		for r := range gh {
			for c := range gw {
				coords = append(coords, [2]int{r, c})
				spanStart = append(spanStart, start)
				spanEnd = append(spanEnd, end)
			}
		}
	}

	sConv := clone2D(hidden)
	for pos := range hidden {
		hidden[pos] = rmsNorm(hidden[pos], m.lnPreW, pixtralRMSNormEps)
	}
	sLNPre := clone2D(hidden)

	cosTable, sinTable := pixtralRoPECosSin(coords, m.invFreq)

	spec := attnSpec{
		nHeads:   cfg.NumAttentionHeads,
		headDim:  cfg.HeadDim,
		scale:    1.0 / math.Sqrt(float64(cfg.HeadDim)),
		keyRange: func(pos int) (int, int) { return spanStart[pos], spanEnd[pos] },
	}

	layerStates := make([][][]float64, len(m.layers))
	for i := range m.layers {
		l := &m.layers[i]
		norm1 := make([][]float64, len(hidden))
		for pos := range hidden {
			norm1[pos] = rmsNorm(hidden[pos], l.attnNormW, pixtralRMSNormEps)
		}
		qs := linearBatch(norm1, l.qW, nil, h, h)
		ks := linearBatch(norm1, l.kW, nil, h, h)
		vs := linearBatch(norm1, l.vW, nil, h, h)
		applyPixtral2DRoPE(qs, cosTable, sinTable, cfg.NumAttentionHeads, cfg.HeadDim)
		applyPixtral2DRoPE(ks, cosTable, sinTable, cfg.NumAttentionHeads, cfg.HeadDim)
		attnCtx := attendHeads(qs, ks, vs, spec)
		attnOut := linearBatch(attnCtx, l.oW, nil, h, h)
		addResidual(hidden, attnOut)

		norm2 := make([][]float64, len(hidden))
		for pos := range hidden {
			norm2[pos] = rmsNorm(hidden[pos], l.ffnNormW, pixtralRMSNormEps)
		}
		mlpOut := evalGatedMLP(norm2, &l.mlp)
		addResidual(hidden, mlpOut)
		layerStates[i] = clone2D(hidden)
	}

	return &PixtralOutput{
		Conv:            sConv,
		LNPre:           sLNPre,
		LayerStates:     layerStates,
		LastHiddenState: layerStates[len(layerStates)-1],
		Grids:           grids,
	}, nil
}

// pixtralRoPECosSin builds per-token [headDim/2] cos and sin tables matching
// PixtralRotaryEmbedding: the first (half+1)/2 angles use row * invFreq[2*j]
// (even-indexed frequencies) and the remaining half/2 angles use
// col * invFreq[2*j+1] (odd-indexed frequencies).
func pixtralRoPECosSin(coords [][2]int, invFreq []float64) (cosTable, sinTable [][]float64) {
	half := len(invFreq)
	nH := (half + 1) / 2
	cosTable = make([][]float64, len(coords))
	sinTable = make([][]float64, len(coords))
	for pos, rc := range coords {
		r := float64(rc[0])
		c := float64(rc[1])
		cs := make([]float64, half)
		sn := make([]float64, half)
		for j := range half {
			var ang float64
			if j < nH {
				ang = r * invFreq[2*j]
			} else {
				ang = c * invFreq[2*(j-nH)+1]
			}
			cs[j] = fmath.Cos(ang)
			sn[j] = fmath.Sin(ang)
		}
		cosTable[pos] = cs
		sinTable[pos] = sn
	}
	return cosTable, sinTable
}

// applyPixtral2DRoPE applies half-split NeoX rotary embeddings in place to
// vecs [seqLen][nHeads*headDim] using per-position [headDim/2] cos/sin tables.
func applyPixtral2DRoPE(vecs, cosTable, sinTable [][]float64, nHeads, headDim int) {
	half := headDim / 2
	for pos, row := range vecs {
		cs := cosTable[pos]
		sn := sinTable[pos]
		for hd := range nHeads {
			head := row[hd*headDim : (hd+1)*headDim]
			for j := range half {
				x1 := head[j]
				x2 := head[j+half]
				c := cs[j]
				s := sn[j]
				head[j] = float64(x1*c) - float64(x2*s)
				head[j+half] = float64(x2*c) + float64(x1*s)
			}
		}
	}
}
