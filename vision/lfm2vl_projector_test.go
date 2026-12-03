package vision

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type lfm2vlProjectorTileGolden struct {
	Grid   [2]int    `json:"grid"`
	Input  []float64 `json:"input"`
	Output []float64 `json:"output"`
}

type lfm2vlProjectorGolden struct {
	Note         string                      `json:"note"`
	VisionHidden int                         `json:"vision_hidden"`
	TextHidden   int                         `json:"text_hidden"`
	Mid          int                         `json:"mid"`
	Factor       int                         `json:"factor"`
	Tiles        []lfm2vlProjectorTileGolden `json:"tiles"`
	Weights      map[string][]float64        `json:"weights"`
}

func TestAnchorLFM2VLProjectorTiny(t *testing.T) {
	t.Parallel()

	raw, err := os.ReadFile(filepath.Join("..", "testdata", "lfm2vl_projector_golden.json"))
	if err != nil {
		t.Fatalf("read lfm2vl_projector_golden.json: %v", err)
	}
	var g lfm2vlProjectorGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse lfm2vl_projector_golden.json: %v", err)
	}

	cfg := LFM2VLProjectorConfig{
		VisionHiddenSize:    g.VisionHidden,
		ProjectorHiddenSize: g.Mid,
		TextHiddenSize:      g.TextHidden,
		DownsampleFactor:    g.Factor,
		HiddenAct:           ActGELU,
		Bias:                true,
		UseLayerNorm:        false,
	}
	proj, err := NewLFM2VLProjectorFromWeights(cfg, LFM2VLProjectorWeights{
		Linear1Weight: g.Weights["linear_1.weight"],
		Linear1Bias:   g.Weights["linear_1.bias"],
		Linear2Weight: g.Weights["linear_2.weight"],
		Linear2Bias:   g.Weights["linear_2.bias"],
	})
	if err != nil {
		t.Fatalf("NewLFM2VLProjectorFromWeights: %v", err)
	}
	defer proj.Close()

	for i, tile := range g.Tiles {
		gh, gw := tile.Grid[0], tile.Grid[1]
		feats := reshapePatches(tile.Input, gh*gw, g.VisionHidden)
		got, err := proj.Forward(feats, gh, gw)
		if err != nil {
			t.Fatalf("Forward(tile %d %dx%d): %v", i, gh, gw, err)
		}
		checkAnchorBar(t, fmt.Sprintf("lfm2vl-projector-tiny tile%d(%dx%d)", i, gh, gw), flatten2D(got), tile.Output)
	}
}

func TestParseLFM2VLProjectorConfigAndRejections(t *testing.T) {
	t.Parallel()

	t.Run("defaults", func(t *testing.T) {
		t.Parallel()
		cfg, err := ParseLFM2VLProjectorConfig([]byte(`{"model_type":"lfm2_vl"}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.VisionHiddenSize != 768 || cfg.ProjectorHiddenSize != 2560 || cfg.TextHiddenSize != 2048 ||
			cfg.DownsampleFactor != 2 || cfg.HiddenAct != ActGELU || !cfg.Bias || !cfg.UseLayerNorm {
			t.Fatalf("unexpected defaults: %+v", cfg)
		}
	})

	rejects := []struct {
		name    string
		json    string
		wantSub string
	}{
		{"bad_model_type", `{"model_type":"mistral3"}`, "lfm2_vl"},
		{"zero_factor", `{"model_type":"lfm2_vl","downsample_factor":0}`, "downsample_factor"},
		{"zero_proj_hidden", `{"model_type":"lfm2_vl","projector_hidden_size":0}`, "hidden sizes"},
		{"bad_act", `{"model_type":"lfm2_vl","projector_hidden_act":"relu"}`, "relu"},
	}
	for _, tc := range rejects {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := ParseLFM2VLProjectorConfig([]byte(tc.json))
			if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("ParseLFM2VLProjectorConfig err=%v, want substring %q", err, tc.wantSub)
			}
		})
	}
}

// TestSyntheticLFM2VLProjectorLayerNormNoBiasAndSafetensors exercises options
// not covered by lfm2vl_projector_golden.json: loading from safetensors via
// LoadLFM2VLProjector, projector_use_layernorm=true (LFM2-VL default),
// projector_bias=false, downsample_factor=3, and projector_hidden_act="silu",
// verified against an independent reference.
func TestSyntheticLFM2VLProjectorLayerNormNoBiasAndSafetensors(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(931, 932))

	const (
		vh     = 4
		mid    = 10
		th     = 6
		factor = 3
		gh     = 3
		gw     = 6
	)
	inCh := vh * factor * factor

	lnW := randF32(rng, inCh, 1.0, 0.2)
	lnB := randF32(rng, inCh, 0, 0.15)
	l1W := randF32(rng, mid*inCh, 0, 0.25)
	l2W := randF32(rng, th*mid, 0, 0.3)

	cfgJSON := fmt.Sprintf(`{
		"model_type": "lfm2_vl",
		"downsample_factor": %d,
		"projector_hidden_size": %d,
		"projector_hidden_act": "silu",
		"projector_bias": false,
		"projector_use_layernorm": true,
		"vision_config": {"hidden_size": %d},
		"text_config": {"hidden_size": %d}
	}`, factor, mid, vh, th)

	dir := t.TempDir()
	writeSynthCheckpoint(t, dir, cfgJSON, []synthTensor{
		{"model.multi_modal_projector.layer_norm.weight", []int{inCh}, lnW},
		{"model.multi_modal_projector.layer_norm.bias", []int{inCh}, lnB},
		{"model.multi_modal_projector.linear_1.weight", []int{mid, inCh}, l1W},
		{"model.multi_modal_projector.linear_2.weight", []int{th, mid}, l2W},
	})

	proj, err := LoadLFM2VLProjector(dir)
	if err != nil {
		t.Fatalf("LoadLFM2VLProjector: %v", err)
	}
	defer proj.Close()

	feats := make([][]float64, gh*gw)
	for i := range feats {
		row := make([]float64, vh)
		for j := range vh {
			row[j] = rng.NormFloat64()
		}
		feats[i] = row
	}
	got, err := proj.Forward(feats, gh, gw)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}

	// Independent reference directly from HF Lfm2VlMultiModalProjector.
	matVec := func(w []float32, rows, cols int, x []float64) []float64 {
		out := make([]float64, rows)
		for r := range rows {
			var s float64
			for c := range cols {
				s += float64(w[r*cols+c]) * x[c]
			}
			out[r] = s
		}
		return out
	}
	refLN := func(x []float64) []float64 {
		var mean float64
		for _, v := range x {
			mean += v
		}
		mean /= float64(len(x))
		var vsum float64
		for _, v := range x {
			d := v - mean
			vsum += d * d
		}
		inv := 1.0 / math.Sqrt(vsum/float64(len(x))+1e-5)
		y := make([]float64, len(x))
		for i, v := range x {
			y[i] = (v-mean)*inv*float64(lnW[i]) + float64(lnB[i])
		}
		return y
	}

	outH, outW := gh/factor, gw/factor
	want := make([][]float64, outH*outW)
	for br := range outH {
		for bc := range outW {
			u := make([]float64, inCh)
			for dr := range factor {
				for dc := range factor {
					copy(u[(dr*factor+dc)*vh:], feats[(br*factor+dr)*gw+(bc*factor+dc)])
				}
			}
			h := refLN(u)
			h1 := matVec(l1W, mid, inCh, h)
			for i := range mid {
				h1[i] = h1[i] / (1.0 + math.Exp(-h1[i]))
			}
			want[br*outW+bc] = matVec(l2W, th, mid, h1)
		}
	}
	if d := maxAbsDiff(flatten2D(got), flatten2D(want)); d > 1e-12 {
		t.Fatalf("synthetic lfm2_vl projector max_abs_diff=%.3e > 1e-12", d)
	}
}
