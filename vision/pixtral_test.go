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

type pixtralVisionGolden struct {
	Note   string               `json:"note"`
	Sizes  [][2]int             `json:"sizes"`
	Grids  [][2]int             `json:"grids"`
	Images [][]float64          `json:"images"`
	Hidden int                  `json:"hidden"`
	Stages map[string][]float64 `json:"stages"`
	Alone  [][]float64          `json:"alone"`
}

func TestAnchorPixtralVisionTiny(t *testing.T) {
	t.Parallel()

	raw, err := os.ReadFile(filepath.Join("..", "testdata", "pixtral_vision_golden.json"))
	if err != nil {
		t.Fatalf("read pixtral_vision_golden.json: %v", err)
	}
	var g pixtralVisionGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse pixtral_vision_golden.json: %v", err)
	}

	m, err := LoadPixtral(filepath.Join("..", "testdata", "pixtral-vision-tiny"))
	if err != nil {
		t.Fatalf("LoadPixtral: %v", err)
	}
	defer m.Close()

	if m.Config().HiddenSize != g.Hidden {
		t.Fatalf("HiddenSize=%d, want %d", m.Config().HiddenSize, g.Hidden)
	}

	imgs := make([]PixtralImage, len(g.Images))
	for i := range g.Images {
		imgs[i] = PixtralImage{
			Pixels: g.Images[i],
			Height: g.Sizes[i][0],
			Width:  g.Sizes[i][1],
		}
	}

	out, err := m.Forward(imgs)
	if err != nil {
		t.Fatalf("Forward(batched): %v", err)
	}
	checkAnchorBar(t, "pixtral-vision-tiny s_conv", flatten2D(out.Conv), g.Stages["s_conv"])
	checkAnchorBar(t, "pixtral-vision-tiny s_lnpre", flatten2D(out.LNPre), g.Stages["s_lnpre"])
	checkAnchorBar(t, "pixtral-vision-tiny s_layer0", flatten2D(out.LayerStates[0]), g.Stages["s_layer0"])
	checkAnchorBar(t, "pixtral-vision-tiny s_layer1", flatten2D(out.LayerStates[1]), g.Stages["s_layer1"])

	// Each image run alone must match its alone golden and be bit-identical to its slice of the two-image call.
	offset := 0
	for i, im := range imgs {
		aloneOut, err := m.Forward([]PixtralImage{im})
		if err != nil {
			t.Fatalf("Forward(alone %d): %v", i, err)
		}
		checkAnchorBar(t, fmt.Sprintf("pixtral-vision-tiny alone[%d]", i), flatten2D(aloneOut.LastHiddenState), g.Alone[i])
		n := len(aloneOut.LastHiddenState)
		batchedSlice := flatten2D(out.LastHiddenState[offset : offset+n])
		if d := maxAbsDiff(batchedSlice, flatten2D(aloneOut.LastHiddenState)); d != 0 {
			t.Errorf("image %d batched vs alone differ by %.3e (want bit-identical 0)", i, d)
		}
		offset += n
	}
}

type pixtralProjectorGolden struct {
	Note         string               `json:"note"`
	Grids        [][2]int             `json:"grids"`
	VisionHidden int                  `json:"vision_hidden"`
	TextHidden   int                  `json:"text_hidden"`
	Input        []float64            `json:"input"`
	Output       []float64            `json:"output"`
	Weights      map[string][]float64 `json:"weights"`
}

func TestAnchorPixtralProjectorTiny(t *testing.T) {
	t.Parallel()

	rawCfg, err := os.ReadFile(filepath.Join("..", "testdata", "pixtral-projector-tiny", "config.json"))
	if err != nil {
		t.Fatalf("read pixtral-projector-tiny/config.json: %v", err)
	}
	cfg, err := ParsePixtralProjectorConfig(rawCfg)
	if err != nil {
		t.Fatalf("ParsePixtralProjectorConfig: %v", err)
	}

	raw, err := os.ReadFile(filepath.Join("..", "testdata", "pixtral_projector_golden.json"))
	if err != nil {
		t.Fatalf("read pixtral_projector_golden.json: %v", err)
	}
	var g pixtralProjectorGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse pixtral_projector_golden.json: %v", err)
	}
	if cfg.VisionHiddenSize != g.VisionHidden || cfg.TextHiddenSize != g.TextHidden {
		t.Fatalf("config dims (%d, %d) != golden (%d, %d)", cfg.VisionHiddenSize, cfg.TextHiddenSize, g.VisionHidden, g.TextHidden)
	}
	if cfg.VisionFeatureLayer != -1 {
		t.Fatalf("VisionFeatureLayer = %d, want -1", cfg.VisionFeatureLayer)
	}

	proj, err := NewPixtralProjectorFromWeights(cfg, PixtralProjectorWeights{
		NormWeight:    g.Weights["norm.weight"],
		MergingWeight: g.Weights["patch_merger.merging_layer.weight"],
		Linear1Weight: g.Weights["linear_1.weight"],
		Linear2Weight: g.Weights["linear_2.weight"],
	})
	if err != nil {
		t.Fatalf("NewPixtralProjectorFromWeights: %v", err)
	}
	defer proj.Close()

	nToks := len(g.Input) / g.VisionHidden
	feats := reshapePatches(g.Input, nToks, g.VisionHidden)
	got, err := proj.Forward(feats, g.Grids)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}
	checkAnchorBar(t, "pixtral-projector-tiny output", flatten2D(got), g.Output)
}

func TestParsePixtralConfigAndRejections(t *testing.T) {
	t.Parallel()

	t.Run("standalone_defaults", func(t *testing.T) {
		t.Parallel()
		cfg, err := ParsePixtralConfig([]byte(`{"model_type":"pixtral"}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.HiddenSize != 1024 || cfg.HeadDim != 64 || cfg.PatchSize != 16 || cfg.RopeTheta != 10000.0 || cfg.HiddenAct != ActGELU {
			t.Fatalf("unexpected defaults: %+v", cfg)
		}
	})

	visionRejects := []struct {
		name    string
		json    string
		wantSub string
	}{
		{"bad_model_type", `{"model_type":"siglip_vision_model"}`, "pixtral"},
		{"non_default_rope", `{"model_type":"pixtral","rope_parameters":{"rope_type":"yarn","rope_theta":10000}}`, "yarn"},
		{"mismatched_head_dim", `{"model_type":"pixtral","hidden_size":64,"num_attention_heads":4,"head_dim":8}`, "head_dim"},
		{"odd_head_dim", `{"model_type":"pixtral","hidden_size":18,"num_attention_heads":2}`, "must be even"},
		{"bad_rope_theta", `{"model_type":"pixtral","rope_theta":0}`, "rope_theta"},
		{"bad_act", `{"model_type":"pixtral","hidden_act":"relu"}`, "relu"},
	}
	for _, tc := range visionRejects {
		t.Run("vision_"+tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := ParsePixtralConfig([]byte(tc.json))
			if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("ParsePixtralConfig err=%v, want substring %q", err, tc.wantSub)
			}
		})
	}

	projRejects := []struct {
		name    string
		json    string
		wantSub string
	}{
		{"bad_model_type", `{"model_type":"lfm2_vl"}`, "mistral3"},
		{"multi_feature_layer", `{"model_type":"mistral3","vision_feature_layer":[-1,-2]}`, "multi-layer"},
		{"non_last_feature_layer_int", `{"model_type":"mistral3","vision_feature_layer":-2}`, "vision_feature_layer"},
		{"non_last_feature_layer_list", `{"model_type":"mistral3","vision_feature_layer":[-2]}`, "vision_feature_layer"},
		{"zero_merge", `{"model_type":"mistral3","spatial_merge_size":0}`, "spatial_merge_size"},
		{"bad_act", `{"model_type":"mistral3","projector_hidden_act":"relu"}`, "relu"},
		{"zero_eps", `{"model_type":"mistral3","text_config":{"rms_norm_eps":0}}`, "rms_norm_eps"},
	}
	for _, tc := range projRejects {
		t.Run("proj_"+tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := ParsePixtralProjectorConfig([]byte(tc.json))
			if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("ParsePixtralProjectorConfig err=%v, want substring %q", err, tc.wantSub)
			}
		})
	}
}

// TestSyntheticPixtralProjectorBiasAndSafetensors exercises Mistral3MultiModalProjector
// options not covered by pixtral_projector_golden.json: loading from a safetensors
// checkpoint via LoadPixtralProjector, multimodal_projector_bias=true on linear_1
// and linear_2, spatial_merge_size=3, projector_hidden_act="silu", and custom
// rms_norm_eps=1e-4, verified against an independent reference.
func TestSyntheticPixtralProjectorBiasAndSafetensors(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(921, 922))

	const (
		vh    = 6
		th    = 8
		merge = 3
		eps   = 1e-4
	)
	mergeIn := vh * merge * merge

	normW := randF32(rng, vh, 1.0, 0.2)
	mergeW := randF32(rng, vh*mergeIn, 0, 0.25)
	l1W := randF32(rng, th*vh, 0, 0.3)
	l1B := randF32(rng, th, 0, 0.2)
	l2W := randF32(rng, th*th, 0, 0.3)
	l2B := randF32(rng, th, 0, 0.2)

	cfgJSON := fmt.Sprintf(`{
		"model_type": "mistral3",
		"spatial_merge_size": %d,
		"projector_hidden_act": "silu",
		"multimodal_projector_bias": true,
		"vision_config": {"hidden_size": %d, "patch_size": 4},
		"text_config": {"hidden_size": %d, "rms_norm_eps": %g}
	}`, merge, vh, th, eps)

	build := func(zeroBias string) string {
		b1, b2 := l1B, l2B
		if zeroBias == "l1" {
			b1 = make([]float32, th)
		}
		if zeroBias == "l2" {
			b2 = make([]float32, th)
		}
		dir := t.TempDir()
		writeSynthCheckpoint(t, dir, cfgJSON, []synthTensor{
			{"multi_modal_projector.norm.weight", []int{vh}, normW},
			{"multi_modal_projector.patch_merger.merging_layer.weight", []int{vh, mergeIn}, mergeW},
			{"multi_modal_projector.linear_1.weight", []int{th, vh}, l1W},
			{"multi_modal_projector.linear_1.bias", []int{th}, b1},
			{"multi_modal_projector.linear_2.weight", []int{th, th}, l2W},
			{"multi_modal_projector.linear_2.bias", []int{th}, b2},
		})
		return dir
	}

	proj, err := LoadPixtralProjector(build(""))
	if err != nil {
		t.Fatalf("LoadPixtralProjector: %v", err)
	}
	defer proj.Close()

	// Two grids: 3x6 (2 merged tokens) and 6x3 (2 merged tokens).
	grids := [][2]int{{3, 6}, {6, 3}}
	nToks := 3*6 + 6*3
	feats := make([][]float64, nToks)
	for i := range nToks {
		row := make([]float64, vh)
		for j := range vh {
			row[j] = rng.NormFloat64()
		}
		feats[i] = row
	}
	got, err := proj.Forward(feats, grids)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}

	// Independent reference.
	matVec := func(w, b []float32, rows, cols int, x []float64) []float64 {
		out := make([]float64, rows)
		for r := range rows {
			var s float64
			for c := range cols {
				s += float64(w[r*cols+c]) * x[c]
			}
			if b != nil {
				s += float64(b[r])
			}
			out[r] = s
		}
		return out
	}
	refNormed := make([][]float64, nToks)
	for i, row := range feats {
		var sq float64
		for _, v := range row {
			sq += v * v
		}
		inv := 1.0 / math.Sqrt(sq/float64(vh)+eps)
		nr := make([]float64, vh)
		for j := range vh {
			nr[j] = row[j] * inv * float64(normW[j])
		}
		refNormed[i] = nr
	}
	var want [][]float64
	off := 0
	for _, gr := range grids {
		gh, gw := gr[0], gr[1]
		toks := refNormed[off : off+gh*gw]
		off += gh * gw
		for by := range gh / merge {
			for bx := range gw / merge {
				u := make([]float64, mergeIn)
				for c := range vh {
					for dy := range merge {
						for dx := range merge {
							u[c*merge*merge+dy*merge+dx] = toks[(by*merge+dy)*gw+(bx*merge+dx)][c]
						}
					}
				}
				mOut := matVec(mergeW, nil, vh, mergeIn, u)
				h1 := matVec(l1W, l1B, th, vh, mOut)
				for i := range th {
					h1[i] = h1[i] / (1.0 + math.Exp(-h1[i]))
				}
				want = append(want, matVec(l2W, l2B, th, th, h1))
			}
		}
	}
	if d := maxAbsDiff(flatten2D(got), flatten2D(want)); d > 1e-12 {
		t.Fatalf("synthetic pixtral projector max_abs_diff=%.3e > 1e-12", d)
	}

	// Verify both biases contribute.
	for _, which := range []string{"l1", "l2"} {
		pz, err := LoadPixtralProjector(build(which))
		if err != nil {
			t.Fatalf("LoadPixtralProjector(%s): %v", which, err)
		}
		gz, err := pz.Forward(feats, grids)
		pz.Close()
		if err != nil {
			t.Fatalf("Forward(%s): %v", which, err)
		}
		if d := maxAbsDiff(flatten2D(got), flatten2D(gz)); d < 1e-3 {
			t.Errorf("zeroing %s bias changed output by only %.3e (< 1e-3)", which, d)
		}
	}
}
