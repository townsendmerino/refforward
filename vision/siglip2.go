// SigLIP2 NaFlex vision encoder (Siglip2VisionConfig, Siglip2VisionModel,
// Siglip2VisionEmbeddings with antialiased bilinear positional embedding
// interpolation, and padded bidirectional attention in HF modeling_siglip2.py).

package vision

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/townsendmerino/refforward/safetensors"
)

// Siglip2Config holds the resolved hyperparameters of a Siglip2VisionModel
// (NaFlex variable-aspect patch encoder).
type Siglip2Config struct {
	HiddenSize        int
	IntermediateSize  int
	NumHiddenLayers   int
	NumAttentionHeads int
	HeadDim           int
	NumChannels       int
	PatchSize         int
	PatchInputDim     int // NumChannels * PatchSize * PatchSize
	NumPatches        int // position embedding table size (PosGridSize^2)
	PosGridSize       int // sqrt(NumPatches)
	HiddenAct         Activation
	LayerNormEps      float64
	VisionUseHead     *bool // nil means auto-detect from checkpoint weights
}

type rawSiglip2Config struct {
	ModelType         string          `json:"model_type"`
	VisionConfig      json.RawMessage `json:"vision_config"`
	HiddenSize        *int            `json:"hidden_size"`
	IntermediateSize  *int            `json:"intermediate_size"`
	NumHiddenLayers   *int            `json:"num_hidden_layers"`
	NumAttentionHeads *int            `json:"num_attention_heads"`
	NumChannels       *int            `json:"num_channels"`
	PatchSize         json.RawMessage `json:"patch_size"`
	NumPatches        *int            `json:"num_patches"`
	HiddenAct         *string         `json:"hidden_act"`
	LayerNormEps      *float64        `json:"layer_norm_eps"`
	VisionUseHead     *bool           `json:"vision_use_head"`
}

// ParseSiglip2Config parses a Siglip2VisionConfig JSON document. Both
// standalone siglip2_vision_model configs and composite configs carrying a
// vision_config sub-object (such as siglip2 or lfm2_vl) are accepted.
func ParseSiglip2Config(raw []byte) (Siglip2Config, error) {
	var top rawSiglip2Config
	if err := json.Unmarshal(raw, &top); err != nil {
		return Siglip2Config{}, fmt.Errorf("parse siglip2 config: %w", err)
	}
	src := top
	if len(top.VisionConfig) > 0 && string(top.VisionConfig) != "null" {
		var sub rawSiglip2Config
		if err := json.Unmarshal(top.VisionConfig, &sub); err != nil {
			return Siglip2Config{}, fmt.Errorf("parse siglip2 vision_config: %w", err)
		}
		src = sub
	}
	if src.ModelType != "" && src.ModelType != "siglip2_vision_model" {
		return Siglip2Config{}, fmt.Errorf("siglip2: unsupported model_type %q (want siglip2_vision_model)", src.ModelType)
	}

	hidden := optInt(src.HiddenSize, 768)
	inter := optInt(src.IntermediateSize, 3072)
	nLayers := optInt(src.NumHiddenLayers, 12)
	nHeads := optInt(src.NumAttentionHeads, 12)
	nChannels := optInt(src.NumChannels, 3)
	patchSize, err := parseSquareSize(src.PatchSize, 16, "patch_size")
	if err != nil {
		return Siglip2Config{}, err
	}
	numPatches := optInt(src.NumPatches, 256)
	act, err := parseActivation(optStr(src.HiddenAct, "gelu_pytorch_tanh"))
	if err != nil {
		return Siglip2Config{}, fmt.Errorf("siglip2 hidden_act: %w", err)
	}
	eps := optFloat(src.LayerNormEps, 1e-6)

	if hidden <= 0 || inter <= 0 || nLayers <= 0 || nHeads <= 0 || nChannels <= 0 || patchSize <= 0 {
		return Siglip2Config{}, fmt.Errorf("siglip2: dimensions must be positive (hidden=%d inter=%d layers=%d heads=%d channels=%d patch=%d)",
			hidden, inter, nLayers, nHeads, nChannels, patchSize)
	}
	if hidden%nHeads != 0 {
		return Siglip2Config{}, fmt.Errorf("siglip2: hidden_size (%d) not divisible by num_attention_heads (%d)", hidden, nHeads)
	}
	if numPatches <= 0 {
		return Siglip2Config{}, fmt.Errorf("siglip2: num_patches must be positive, got %d", numPatches)
	}
	posGrid := int(math.Sqrt(float64(numPatches)))
	if posGrid*posGrid != numPatches {
		return Siglip2Config{}, fmt.Errorf("siglip2: num_patches (%d) must be a perfect square", numPatches)
	}
	if eps <= 0 || math.IsNaN(eps) || math.IsInf(eps, 0) {
		return Siglip2Config{}, fmt.Errorf("siglip2: layer_norm_eps must be positive finite, got %g", eps)
	}
	return Siglip2Config{
		HiddenSize:        hidden,
		IntermediateSize:  inter,
		NumHiddenLayers:   nLayers,
		NumAttentionHeads: nHeads,
		HeadDim:           hidden / nHeads,
		NumChannels:       nChannels,
		PatchSize:         patchSize,
		PatchInputDim:     nChannels * patchSize * patchSize,
		NumPatches:        numPatches,
		PosGridSize:       posGrid,
		HiddenAct:         act,
		LayerNormEps:      eps,
		VisionUseHead:     src.VisionUseHead,
	}, nil
}

// Siglip2Model holds loaded weights for a Siglip2VisionModel (NaFlex).
// Call Close when done to unmap the underlying safetensors store.
type Siglip2Model struct {
	cfg          Siglip2Config
	store        *safetensors.Store
	patchW       weightMatrix // [hiddenSize, numChannels*patchSize*patchSize]
	patchB       []float64    // [hiddenSize]
	posEmbed     []float64    // [posGridSize*posGridSize*hiddenSize] row-major [H, W, C]
	layers       []siglipEncoderLayer
	postLNWeight []float64
	postLNBias   []float64
	head         *siglipPoolHead
}

// Config returns the resolved SigLIP2 vision configuration.
func (m *Siglip2Model) Config() Siglip2Config { return m.cfg }

// Close releases the underlying safetensors mapping.
func (m *Siglip2Model) Close() error {
	if m == nil || m.store == nil {
		return nil
	}
	return m.store.Close()
}

// LoadSiglip2 opens a SigLIP2 NaFlex vision checkpoint directory (config.json
// + safetensors) and validates all tensor shapes.
func LoadSiglip2(dir string) (*Siglip2Model, error) {
	rawCfg, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("read config.json: %w", err)
	}
	cfg, err := ParseSiglip2Config(rawCfg)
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
		"", "vision_model.", "vision_tower.", "vision_tower.vision_model.",
		"model.vision_tower.", "model.vision_tower.vision_model.")
	if err != nil {
		return nil, fmt.Errorf("siglip2: %w", err)
	}

	h := cfg.HiddenSize
	patchView, err := viewTensor(store, pfx+"embeddings.patch_embedding.weight", h, cfg.PatchInputDim)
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
	return &Siglip2Model{
		cfg:          cfg,
		store:        store,
		patchW:       matrixFromView(patchView),
		patchB:       patchB,
		posEmbed:     posEmbed,
		layers:       layers,
		postLNWeight: postLNW,
		postLNBias:   postLNB,
		head:         head,
	}, nil
}

// Forward runs Siglip2VisionModel on one tile of pre-patchified pixel_values
// [maxLen][numChannels*patchSize*patchSize] with spatial grid (gridH, gridW).
// If attentionMask is nil, positions [0, gridH*gridW) are unmasked and any
// trailing padded positions [gridH*gridW, maxLen) are masked.
func (m *Siglip2Model) Forward(patches [][]float64, gridH, gridW int, attentionMask []bool) (*SiglipOutput, error) {
	cfg := m.cfg
	if gridH <= 0 || gridW <= 0 {
		return nil, fmt.Errorf("siglip2: spatial shape (%d, %d) must be positive", gridH, gridW)
	}
	validTokens := gridH * gridW
	maxLen := len(patches)
	if maxLen < validTokens {
		return nil, fmt.Errorf("siglip2: patches len %d < spatial_shape %d*%d (%d)", maxLen, gridH, gridW, validTokens)
	}
	for i, p := range patches {
		if len(p) != cfg.PatchInputDim {
			return nil, fmt.Errorf("siglip2: patch[%d] len %d != %d", i, len(p), cfg.PatchInputDim)
		}
	}
	if attentionMask != nil && len(attentionMask) != maxLen {
		return nil, fmt.Errorf("siglip2: attention_mask len %d != patches len %d", len(attentionMask), maxLen)
	}
	keyMask := attentionMask
	if keyMask == nil && maxLen > validTokens {
		keyMask = make([]bool, maxLen)
		for i := range validTokens {
			keyMask[i] = true
		}
	}

	h := cfg.HiddenSize
	hidden := linearBatch(patches, m.patchW, m.patchB, h, cfg.PatchInputDim)

	resizedPos := ResizeBilinearAA(m.posEmbed, cfg.PosGridSize, cfg.PosGridSize, h, gridH, gridW)
	for pos := range validTokens {
		posRow := resizedPos[pos*h : (pos+1)*h]
		for d := range h {
			hidden[pos][d] += posRow[d]
		}
	}
	// HF pads trailing position embeddings beyond gridH*gridW with resizedPos[0].
	padPos := resizedPos[:h]
	for pos := validTokens; pos < maxLen; pos++ {
		for d := range h {
			hidden[pos][d] += padPos[d]
		}
	}
	embeds := clone2D(hidden)

	layerStates := runSiglipEncoder(hidden, m.layers, cfg.NumAttentionHeads, cfg.HeadDim, cfg.LayerNormEps, keyMask)

	last := make([][]float64, maxLen)
	for pos := range maxLen {
		last[pos] = layerNorm(hidden[pos], m.postLNWeight, m.postLNBias, cfg.LayerNormEps)
	}

	var pooler []float64
	if m.head != nil {
		pooler = evalSiglipPoolHead(last, m.head, cfg.NumAttentionHeads, cfg.HeadDim, cfg.LayerNormEps, keyMask)
	}
	return &SiglipOutput{
		Embeddings:      embeds,
		LayerStates:     layerStates,
		LastHiddenState: last,
		PoolerOutput:    pooler,
	}, nil
}

type aaTap struct {
	idx int
	w   float64
}

// bilinearAAWeights1D computes the normalized 1D triangle-filter weights for
// PyTorch's F.interpolate(mode="bilinear", align_corners=False, antialias=True)
// from inSize to outSize.
func bilinearAAWeights1D(inSize, outSize int) [][]aaTap {
	scale := float64(inSize) / float64(outSize)
	support := 1.0
	invscale := 1.0
	if scale >= 1.0 {
		support = scale
		invscale = 1.0 / scale
	}
	rows := make([][]aaTap, outSize)
	for i := range outSize {
		center := float64(scale * (float64(i) + 0.5))
		xmin := max(int(math.Floor(center-support+0.5)), 0)
		xmax := min(int(math.Floor(center+support+0.5)), inSize)
		taps := make([]aaTap, 0, xmax-xmin)
		var sum float64
		for j := xmin; j < xmax; j++ {
			dx := float64((float64(j) + 0.5 - center) * invscale)
			w := max(0.0, 1.0-math.Abs(dx))
			taps = append(taps, aaTap{idx: j, w: w})
			sum += w
		}
		for k := range taps {
			taps[k].w /= sum
		}
		rows[i] = taps
	}
	return rows
}

// ResizeBilinearAA resamples a row-major [srcH, srcW, channels] float64 grid to
// [dstH, dstW, channels], matching PyTorch's
// F.interpolate(..., size=(dstH, dstW), mode="bilinear", align_corners=False, antialias=True).
func ResizeBilinearAA(src []float64, srcH, srcW, channels, dstH, dstW int) []float64 {
	if srcH == dstH && srcW == dstW {
		out := make([]float64, len(src))
		copy(out, src)
		return out
	}
	wWeights := bilinearAAWeights1D(srcW, dstW)
	hWeights := bilinearAAWeights1D(srcH, dstH)

	// Horizontal pass: [srcH, srcW, C] -> [srcH, dstW, C].
	tmp := make([]float64, srcH*dstW*channels)
	for y := range srcH {
		srcRowBase := y * srcW * channels
		tmpRowBase := y * dstW * channels
		for x, taps := range wWeights {
			dstOff := tmpRowBase + x*channels
			for _, tap := range taps {
				srcOff := srcRowBase + tap.idx*channels
				w := tap.w
				for c := range channels {
					tmp[dstOff+c] += float64(w * src[srcOff+c])
				}
			}
		}
	}

	// Vertical pass: [srcH, dstW, C] -> [dstH, dstW, C].
	out := make([]float64, dstH*dstW*channels)
	rowLen := dstW * channels
	for y, taps := range hWeights {
		dstOff := y * rowLen
		for _, tap := range taps {
			tmpOff := tap.idx * rowLen
			w := tap.w
			for i := range rowLen {
				out[dstOff+i] += float64(w * tmp[tmpOff+i])
			}
		}
	}
	return out
}
