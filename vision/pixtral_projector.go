// Mistral 3 / Pixtral multimodal projector (Mistral3PatchMerger and
// Mistral3MultiModalProjector in HF modeling_mistral3.py).

package vision

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/townsendmerino/refforward/safetensors"
)

// PixtralProjectorConfig holds the resolved hyperparameters of a
// Mistral3MultiModalProjector.
type PixtralProjectorConfig struct {
	VisionHiddenSize   int
	TextHiddenSize     int
	PatchSize          int
	SpatialMergeSize   int
	VisionFeatureLayer int
	RMSNormEps         float64
	HiddenAct          Activation
	Bias               bool
}

type rawMistral3ProjectorConfig struct {
	ModelType               string          `json:"model_type"`
	SpatialMergeSize        *int            `json:"spatial_merge_size"`
	ProjectorHiddenAct      *string         `json:"projector_hidden_act"`
	MultimodalProjectorBias *bool           `json:"multimodal_projector_bias"`
	VisionFeatureLayer      json.RawMessage `json:"vision_feature_layer"`
	VisionConfig            *struct {
		HiddenSize *int            `json:"hidden_size"`
		PatchSize  json.RawMessage `json:"patch_size"`
	} `json:"vision_config"`
	TextConfig *struct {
		HiddenSize *int     `json:"hidden_size"`
		RMSNormEps *float64 `json:"rms_norm_eps"`
	} `json:"text_config"`
}

// ParsePixtralProjectorConfig parses the projector fields from a Mistral3Config
// JSON document.
func ParsePixtralProjectorConfig(raw []byte) (PixtralProjectorConfig, error) {
	var top rawMistral3ProjectorConfig
	if err := json.Unmarshal(raw, &top); err != nil {
		return PixtralProjectorConfig{}, fmt.Errorf("parse mistral3 projector config: %w", err)
	}
	if top.ModelType != "" && top.ModelType != "mistral3" {
		return PixtralProjectorConfig{}, fmt.Errorf("pixtral projector: unsupported model_type %q (want mistral3)", top.ModelType)
	}
	featureLayer := -1
	if len(top.VisionFeatureLayer) > 0 && string(top.VisionFeatureLayer) != "null" {
		var single int
		if err := json.Unmarshal(top.VisionFeatureLayer, &single); err == nil {
			featureLayer = single
		} else {
			var list []int
			if err2 := json.Unmarshal(top.VisionFeatureLayer, &list); err2 != nil {
				return PixtralProjectorConfig{}, fmt.Errorf("pixtral projector: invalid vision_feature_layer %s", string(top.VisionFeatureLayer))
			}
			if len(list) != 1 {
				return PixtralProjectorConfig{}, fmt.Errorf("pixtral projector: multi-layer vision_feature_layer %v is not implemented", list)
			}
			featureLayer = list[0]
		}
		if featureLayer != -1 {
			return PixtralProjectorConfig{}, fmt.Errorf("pixtral projector: vision_feature_layer=%d is not implemented (only -1)", featureLayer)
		}
	}

	visionHidden := 1024
	patchSize := 14
	if top.VisionConfig != nil {
		visionHidden = optInt(top.VisionConfig.HiddenSize, visionHidden)
		var err error
		patchSize, err = parseSquareSize(top.VisionConfig.PatchSize, patchSize, "patch_size")
		if err != nil {
			return PixtralProjectorConfig{}, err
		}
	}
	textHidden := 5120
	rmsEps := 1e-5
	if top.TextConfig != nil {
		textHidden = optInt(top.TextConfig.HiddenSize, textHidden)
		rmsEps = optFloat(top.TextConfig.RMSNormEps, rmsEps)
	}
	merge := optInt(top.SpatialMergeSize, 2)
	act, err := parseActivation(optStr(top.ProjectorHiddenAct, "gelu"))
	if err != nil {
		return PixtralProjectorConfig{}, fmt.Errorf("pixtral projector_hidden_act: %w", err)
	}
	bias := top.MultimodalProjectorBias != nil && *top.MultimodalProjectorBias

	if merge <= 0 {
		return PixtralProjectorConfig{}, fmt.Errorf("pixtral projector: spatial_merge_size must be positive, got %d", merge)
	}
	if visionHidden <= 0 || textHidden <= 0 || patchSize <= 0 {
		return PixtralProjectorConfig{}, fmt.Errorf("pixtral projector: dimensions must be positive (vision=%d text=%d patch=%d)",
			visionHidden, textHidden, patchSize)
	}
	if rmsEps <= 0 || math.IsNaN(rmsEps) || math.IsInf(rmsEps, 0) {
		return PixtralProjectorConfig{}, fmt.Errorf("pixtral projector: rms_norm_eps must be positive finite, got %g", rmsEps)
	}
	return PixtralProjectorConfig{
		VisionHiddenSize:   visionHidden,
		TextHiddenSize:     textHidden,
		PatchSize:          patchSize,
		SpatialMergeSize:   merge,
		VisionFeatureLayer: featureLayer,
		RMSNormEps:         rmsEps,
		HiddenAct:          act,
		Bias:               bias,
	}, nil
}

// PixtralProjectorWeights holds in-memory float64 weights for constructing a
// PixtralProjector when no safetensors checkpoint file is present.
type PixtralProjectorWeights struct {
	NormWeight    []float64 // [visionHidden]
	MergingWeight []float64 // [visionHidden, visionHidden*merge^2]
	Linear1Weight []float64 // [textHidden, visionHidden]
	Linear1Bias   []float64 // optional [textHidden]
	Linear2Weight []float64 // [textHidden, textHidden]
	Linear2Bias   []float64 // optional [textHidden]
}

// PixtralProjector implements Mistral3MultiModalProjector:
// RMSNorm -> channel-major spatial unfold + merging_layer -> linear_1 -> act -> linear_2.
type PixtralProjector struct {
	cfg      PixtralProjectorConfig
	store    *safetensors.Store
	normW    []float64
	mergeW   weightMatrix
	linear1W weightMatrix
	linear1B []float64
	linear2W weightMatrix
	linear2B []float64
}

// Config returns the resolved Pixtral projector configuration.
func (p *PixtralProjector) Config() PixtralProjectorConfig { return p.cfg }

// Close releases the underlying safetensors mapping, if any.
func (p *PixtralProjector) Close() error {
	if p == nil || p.store == nil {
		return nil
	}
	return p.store.Close()
}

// NewPixtralProjectorFromWeights builds a PixtralProjector from in-memory
// float64 weight slices after validating all lengths against cfg.
func NewPixtralProjectorFromWeights(cfg PixtralProjectorConfig, w PixtralProjectorWeights) (*PixtralProjector, error) {
	vh := cfg.VisionHiddenSize
	th := cfg.TextHiddenSize
	mergeIn := vh * cfg.SpatialMergeSize * cfg.SpatialMergeSize
	if len(w.NormWeight) != vh {
		return nil, fmt.Errorf("pixtral projector: norm.weight len %d != %d", len(w.NormWeight), vh)
	}
	if len(w.MergingWeight) != vh*mergeIn {
		return nil, fmt.Errorf("pixtral projector: merging_layer.weight len %d != %d", len(w.MergingWeight), vh*mergeIn)
	}
	if len(w.Linear1Weight) != th*vh {
		return nil, fmt.Errorf("pixtral projector: linear_1.weight len %d != %d", len(w.Linear1Weight), th*vh)
	}
	if len(w.Linear2Weight) != th*th {
		return nil, fmt.Errorf("pixtral projector: linear_2.weight len %d != %d", len(w.Linear2Weight), th*th)
	}
	if cfg.Bias {
		if len(w.Linear1Bias) != th {
			return nil, fmt.Errorf("pixtral projector: linear_1.bias len %d != %d", len(w.Linear1Bias), th)
		}
		if len(w.Linear2Bias) != th {
			return nil, fmt.Errorf("pixtral projector: linear_2.bias len %d != %d", len(w.Linear2Bias), th)
		}
	} else if w.Linear1Bias != nil || w.Linear2Bias != nil {
		return nil, fmt.Errorf("pixtral projector: unexpected bias tensors when multimodal_projector_bias=false")
	}
	return &PixtralProjector{
		cfg:      cfg,
		normW:    w.NormWeight,
		mergeW:   matrixFromSlice(w.MergingWeight),
		linear1W: matrixFromSlice(w.Linear1Weight),
		linear1B: w.Linear1Bias,
		linear2W: matrixFromSlice(w.Linear2Weight),
		linear2B: w.Linear2Bias,
	}, nil
}

// LoadPixtralProjector opens a Mistral 3 checkpoint directory (config.json +
// safetensors) and loads the multi_modal_projector tensors.
func LoadPixtralProjector(dir string) (*PixtralProjector, error) {
	rawCfg, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("read config.json: %w", err)
	}
	cfg, err := ParsePixtralProjectorConfig(rawCfg)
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

	pfx, err := detectPrefix(store, "patch_merger.merging_layer.weight",
		"", "multi_modal_projector.", "model.multi_modal_projector.")
	if err != nil {
		return nil, fmt.Errorf("pixtral projector: %w", err)
	}

	vh := cfg.VisionHiddenSize
	th := cfg.TextHiddenSize
	mergeIn := vh * cfg.SpatialMergeSize * cfg.SpatialMergeSize

	normW, err := readTensor(store, pfx+"norm.weight", vh)
	if err != nil {
		return nil, err
	}
	mergeView, err := viewTensor(store, pfx+"patch_merger.merging_layer.weight", vh, mergeIn)
	if err != nil {
		return nil, err
	}
	l1View, err := viewTensor(store, pfx+"linear_1.weight", th, vh)
	if err != nil {
		return nil, err
	}
	l2View, err := viewTensor(store, pfx+"linear_2.weight", th, th)
	if err != nil {
		return nil, err
	}
	var l1B, l2B []float64
	if cfg.Bias {
		if l1B, err = readTensor(store, pfx+"linear_1.bias", th); err != nil {
			return nil, err
		}
		if l2B, err = readTensor(store, pfx+"linear_2.bias", th); err != nil {
			return nil, err
		}
	}

	ok = true
	return &PixtralProjector{
		cfg:      cfg,
		store:    store,
		normW:    normW,
		mergeW:   matrixFromView(mergeView),
		linear1W: matrixFromView(l1View),
		linear1B: l1B,
		linear2W: matrixFromView(l2View),
		linear2B: l2B,
	}, nil
}

// Forward runs Mistral3MultiModalProjector on concatenated vision tower
// features [totalPatches][visionHiddenSize] with per-image patch grids
// grids[i] = [gridH, gridW] (sum(gridH*gridW) == len(features)).
func (p *PixtralProjector) Forward(features [][]float64, grids [][2]int) ([][]float64, error) {
	cfg := p.cfg
	vh := cfg.VisionHiddenSize
	th := cfg.TextHiddenSize
	m := cfg.SpatialMergeSize
	mergeIn := vh * m * m

	wantTotal := 0
	for i, gr := range grids {
		if gr[0] < m || gr[1] < m {
			return nil, fmt.Errorf("pixtral projector: grid[%d]=%v smaller than spatial_merge_size %d", i, gr, m)
		}
		wantTotal += gr[0] * gr[1]
	}
	if len(features) != wantTotal {
		return nil, fmt.Errorf("pixtral projector: features len %d != sum(gridH*gridW) %d", len(features), wantTotal)
	}
	for i, row := range features {
		if len(row) != vh {
			return nil, fmt.Errorf("pixtral projector: features[%d] len %d != vision_hidden_size %d", i, len(row), vh)
		}
	}

	// 1. RMSNorm over vision hidden dimension.
	normed := make([][]float64, len(features))
	for i, row := range features {
		normed[i] = rmsNorm(row, p.normW, cfg.RMSNormEps)
	}

	// 2. Per-image spatial unfold matching F.unfold(image_grid [1, d, h, w], m, stride=m):
	//    each merged block (by, bx) packs [channel c][dy][dx] into length d*m*m.
	var unfolded [][]float64
	offset := 0
	for _, gr := range grids {
		gh, gw := gr[0], gr[1]
		outH, outW := gh/m, gw/m
		imgToks := normed[offset : offset+gh*gw]
		offset += gh * gw
		for by := range outH {
			for bx := range outW {
				vec := make([]float64, mergeIn)
				for c := range vh {
					base := c * m * m
					for dy := range m {
						r := by*m + dy
						for dx := range m {
							col := bx*m + dx
							vec[base+dy*m+dx] = imgToks[r*gw+col][c]
						}
					}
				}
				unfolded = append(unfolded, vec)
			}
		}
	}

	// 3. merging_layer -> linear_1 -> act -> linear_2.
	merged := linearBatch(unfolded, p.mergeW, nil, vh, mergeIn)
	mid := linearBatch(merged, p.linear1W, p.linear1B, th, vh)
	for pos := range mid {
		for i, v := range mid[pos] {
			mid[pos][i] = applyAct(v, cfg.HiddenAct)
		}
	}
	return linearBatch(mid, p.linear2W, p.linear2B, th, th), nil
}
