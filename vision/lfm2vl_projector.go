// LFM2-VL multimodal projector (Lfm2VlMultiModalProjector in HF
// modeling_lfm2_vl.py): spatial-major pixel_unshuffle -> optional LayerNorm ->
// linear_1 -> activation -> linear_2.

package vision

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/townsendmerino/refforward/safetensors"
)

const lfm2vlProjectorLayerNormEps = 1e-5

// LFM2VLProjectorConfig holds the resolved hyperparameters of an
// Lfm2VlMultiModalProjector.
type LFM2VLProjectorConfig struct {
	VisionHiddenSize    int
	ProjectorHiddenSize int
	TextHiddenSize      int
	DownsampleFactor    int
	HiddenAct           Activation
	Bias                bool
	UseLayerNorm        bool
}

type rawLFM2VLProjectorConfig struct {
	ModelType             string  `json:"model_type"`
	DownsampleFactor      *int    `json:"downsample_factor"`
	ProjectorHiddenSize   *int    `json:"projector_hidden_size"`
	ProjectorHiddenAct    *string `json:"projector_hidden_act"`
	ProjectorBias         *bool   `json:"projector_bias"`
	ProjectorUseLayerNorm *bool   `json:"projector_use_layernorm"`
	VisionConfig          *struct {
		HiddenSize *int `json:"hidden_size"`
	} `json:"vision_config"`
	TextConfig *struct {
		HiddenSize *int `json:"hidden_size"`
	} `json:"text_config"`
}

// ParseLFM2VLProjectorConfig parses the projector fields from an Lfm2VlConfig
// JSON document.
func ParseLFM2VLProjectorConfig(raw []byte) (LFM2VLProjectorConfig, error) {
	var top rawLFM2VLProjectorConfig
	if err := json.Unmarshal(raw, &top); err != nil {
		return LFM2VLProjectorConfig{}, fmt.Errorf("parse lfm2_vl projector config: %w", err)
	}
	if top.ModelType != "" && top.ModelType != "lfm2_vl" {
		return LFM2VLProjectorConfig{}, fmt.Errorf("lfm2_vl projector: unsupported model_type %q (want lfm2_vl)", top.ModelType)
	}

	visionHidden := 768
	if top.VisionConfig != nil {
		visionHidden = optInt(top.VisionConfig.HiddenSize, visionHidden)
	}
	textHidden := 2048
	if top.TextConfig != nil {
		textHidden = optInt(top.TextConfig.HiddenSize, textHidden)
	}
	projHidden := optInt(top.ProjectorHiddenSize, 2560)
	factor := optInt(top.DownsampleFactor, 2)
	act, err := parseActivation(optStr(top.ProjectorHiddenAct, "gelu"))
	if err != nil {
		return LFM2VLProjectorConfig{}, fmt.Errorf("lfm2_vl projector_hidden_act: %w", err)
	}
	bias := true
	if top.ProjectorBias != nil {
		bias = *top.ProjectorBias
	}
	useLN := true
	if top.ProjectorUseLayerNorm != nil {
		useLN = *top.ProjectorUseLayerNorm
	}

	if factor <= 0 {
		return LFM2VLProjectorConfig{}, fmt.Errorf("lfm2_vl projector: downsample_factor must be positive, got %d", factor)
	}
	if visionHidden <= 0 || projHidden <= 0 || textHidden <= 0 {
		return LFM2VLProjectorConfig{}, fmt.Errorf("lfm2_vl projector: hidden sizes must be positive (vision=%d projector=%d text=%d)",
			visionHidden, projHidden, textHidden)
	}
	return LFM2VLProjectorConfig{
		VisionHiddenSize:    visionHidden,
		ProjectorHiddenSize: projHidden,
		TextHiddenSize:      textHidden,
		DownsampleFactor:    factor,
		HiddenAct:           act,
		Bias:                bias,
		UseLayerNorm:        useLN,
	}, nil
}

// LFM2VLProjectorWeights holds in-memory float64 weights for constructing an
// LFM2VLProjector when no safetensors checkpoint file is present.
type LFM2VLProjectorWeights struct {
	LayerNormWeight []float64 // [visionHidden*factor^2] when UseLayerNorm
	LayerNormBias   []float64 // [visionHidden*factor^2] when UseLayerNorm
	Linear1Weight   []float64 // [projectorHidden, visionHidden*factor^2]
	Linear1Bias     []float64 // [projectorHidden] when Bias
	Linear2Weight   []float64 // [textHidden, projectorHidden]
	Linear2Bias     []float64 // [textHidden] when Bias
}

// LFM2VLProjector implements Lfm2VlMultiModalProjector:
// spatial-major pixel_unshuffle -> optional LayerNorm -> linear_1 -> act -> linear_2.
type LFM2VLProjector struct {
	cfg      LFM2VLProjectorConfig
	store    *safetensors.Store
	lnW, lnB []float64
	linear1W weightMatrix
	linear1B []float64
	linear2W weightMatrix
	linear2B []float64
}

// Config returns the resolved LFM2-VL projector configuration.
func (p *LFM2VLProjector) Config() LFM2VLProjectorConfig { return p.cfg }

// Close releases the underlying safetensors mapping, if any.
func (p *LFM2VLProjector) Close() error {
	if p == nil || p.store == nil {
		return nil
	}
	return p.store.Close()
}

// NewLFM2VLProjectorFromWeights builds an LFM2VLProjector from in-memory
// float64 weight slices after validating all lengths against cfg.
func NewLFM2VLProjectorFromWeights(cfg LFM2VLProjectorConfig, w LFM2VLProjectorWeights) (*LFM2VLProjector, error) {
	inCh := cfg.VisionHiddenSize * cfg.DownsampleFactor * cfg.DownsampleFactor
	mid := cfg.ProjectorHiddenSize
	th := cfg.TextHiddenSize
	if cfg.UseLayerNorm {
		if len(w.LayerNormWeight) != inCh || len(w.LayerNormBias) != inCh {
			return nil, fmt.Errorf("lfm2_vl projector: layer_norm weight/bias len (%d, %d) != %d",
				len(w.LayerNormWeight), len(w.LayerNormBias), inCh)
		}
	} else if w.LayerNormWeight != nil || w.LayerNormBias != nil {
		return nil, fmt.Errorf("lfm2_vl projector: unexpected layer_norm weights when projector_use_layernorm=false")
	}
	if len(w.Linear1Weight) != mid*inCh {
		return nil, fmt.Errorf("lfm2_vl projector: linear_1.weight len %d != %d", len(w.Linear1Weight), mid*inCh)
	}
	if len(w.Linear2Weight) != th*mid {
		return nil, fmt.Errorf("lfm2_vl projector: linear_2.weight len %d != %d", len(w.Linear2Weight), th*mid)
	}
	if cfg.Bias {
		if len(w.Linear1Bias) != mid {
			return nil, fmt.Errorf("lfm2_vl projector: linear_1.bias len %d != %d", len(w.Linear1Bias), mid)
		}
		if len(w.Linear2Bias) != th {
			return nil, fmt.Errorf("lfm2_vl projector: linear_2.bias len %d != %d", len(w.Linear2Bias), th)
		}
	} else if w.Linear1Bias != nil || w.Linear2Bias != nil {
		return nil, fmt.Errorf("lfm2_vl projector: unexpected bias tensors when projector_bias=false")
	}
	return &LFM2VLProjector{
		cfg:      cfg,
		lnW:      w.LayerNormWeight,
		lnB:      w.LayerNormBias,
		linear1W: matrixFromSlice(w.Linear1Weight),
		linear1B: w.Linear1Bias,
		linear2W: matrixFromSlice(w.Linear2Weight),
		linear2B: w.Linear2Bias,
	}, nil
}

// LoadLFM2VLProjector opens an LFM2-VL checkpoint directory (config.json +
// safetensors) and loads the multi_modal_projector tensors.
func LoadLFM2VLProjector(dir string) (*LFM2VLProjector, error) {
	rawCfg, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("read config.json: %w", err)
	}
	cfg, err := ParseLFM2VLProjectorConfig(rawCfg)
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

	pfx, err := detectPrefix(store, "linear_1.weight",
		"", "multi_modal_projector.", "model.multi_modal_projector.")
	if err != nil {
		return nil, fmt.Errorf("lfm2_vl projector: %w", err)
	}

	inCh := cfg.VisionHiddenSize * cfg.DownsampleFactor * cfg.DownsampleFactor
	mid := cfg.ProjectorHiddenSize
	th := cfg.TextHiddenSize

	var lnW, lnB []float64
	if cfg.UseLayerNorm {
		if lnW, err = readTensor(store, pfx+"layer_norm.weight", inCh); err != nil {
			return nil, err
		}
		if lnB, err = readTensor(store, pfx+"layer_norm.bias", inCh); err != nil {
			return nil, err
		}
	}
	l1View, err := viewTensor(store, pfx+"linear_1.weight", mid, inCh)
	if err != nil {
		return nil, err
	}
	l2View, err := viewTensor(store, pfx+"linear_2.weight", th, mid)
	if err != nil {
		return nil, err
	}
	var l1B, l2B []float64
	if cfg.Bias {
		if l1B, err = readTensor(store, pfx+"linear_1.bias", mid); err != nil {
			return nil, err
		}
		if l2B, err = readTensor(store, pfx+"linear_2.bias", th); err != nil {
			return nil, err
		}
	}

	ok = true
	return &LFM2VLProjector{
		cfg:      cfg,
		store:    store,
		lnW:      lnW,
		lnB:      lnB,
		linear1W: matrixFromView(l1View),
		linear1B: l1B,
		linear2W: matrixFromView(l2View),
		linear2B: l2B,
	}, nil
}

// Forward runs Lfm2VlMultiModalProjector on one tile's vision tower hidden
// states [gridH*gridW][visionHiddenSize] (row-major [gridH, gridW, C]),
// returning [(gridH/factor)*(gridW/factor)][textHiddenSize].
func (p *LFM2VLProjector) Forward(features [][]float64, gridH, gridW int) ([][]float64, error) {
	cfg := p.cfg
	f := cfg.DownsampleFactor
	vh := cfg.VisionHiddenSize
	if gridH <= 0 || gridW <= 0 || gridH%f != 0 || gridW%f != 0 {
		return nil, fmt.Errorf("lfm2_vl projector: grid (%d, %d) must be positive multiples of downsample_factor %d", gridH, gridW, f)
	}
	if len(features) != gridH*gridW {
		return nil, fmt.Errorf("lfm2_vl projector: features len %d != %d*%d (%d)", len(features), gridH, gridW, gridH*gridW)
	}
	for i, row := range features {
		if len(row) != vh {
			return nil, fmt.Errorf("lfm2_vl projector: features[%d] len %d != vision_hidden_size %d", i, len(row), vh)
		}
	}

	// 1. Spatial-major pixel_unshuffle:
	//    out[br, bc, (dr*f + dc)*vh + c] = in[br*f + dr, bc*f + dc, c].
	outH, outW := gridH/f, gridW/f
	inCh := vh * f * f
	unshuffled := make([][]float64, outH*outW)
	for br := range outH {
		for bc := range outW {
			vec := make([]float64, inCh)
			for dr := range f {
				r := br*f + dr
				for dc := range f {
					c := bc*f + dc
					copy(vec[(dr*f+dc)*vh:], features[r*gridW+c])
				}
			}
			unshuffled[br*outW+bc] = vec
		}
	}

	// 2. Optional LayerNorm (PyTorch default eps=1e-5).
	h := unshuffled
	if cfg.UseLayerNorm {
		h = make([][]float64, len(unshuffled))
		for i, row := range unshuffled {
			h[i] = layerNorm(row, p.lnW, p.lnB, lfm2vlProjectorLayerNormEps)
		}
	}

	// 3. linear_1 -> act -> linear_2.
	mid := linearBatch(h, p.linear1W, p.linear1B, cfg.ProjectorHiddenSize, inCh)
	for pos := range mid {
		for i, v := range mid[pos] {
			mid[pos][i] = applyAct(v, cfg.HiddenAct)
		}
	}
	return linearBatch(mid, p.linear2W, p.linear2B, cfg.TextHiddenSize, cfg.ProjectorHiddenSize), nil
}
