package vision

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

type glmOcrVisionGolden struct {
	GridTHW     [][3]int  `json:"grid_thw"`
	NPatches    int       `json:"n_patches"`
	NMerged     int       `json:"n_merged"`
	Hidden      int       `json:"hidden"`
	OutHidden   int       `json:"out_hidden"`
	PixelValues []float64 `json:"pixel_values"`
	S1          []float64 `json:"s1"`
	S2          []float64 `json:"s2"`
	S3          []float64 `json:"s3"`
	S4          []float64 `json:"s4"`
	PosIDs      []int     `json:"pos_ids"`
}

func TestAnchorGlmOcrVisionTiny(t *testing.T) {
	t.Parallel()

	raw, err := os.ReadFile(filepath.Join("..", "testdata", "glm_ocr_vision_golden.json"))
	if err != nil {
		t.Fatalf("read glm_ocr_vision_golden.json: %v", err)
	}
	var g glmOcrVisionGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse glm_ocr_vision_golden.json: %v", err)
	}

	m, err := LoadGlmOcr(filepath.Join("..", "testdata", "glm-ocr-vision-tiny"))
	if err != nil {
		t.Fatalf("LoadGlmOcr: %v", err)
	}
	defer m.Close()

	cfg := m.Config()
	if cfg.HiddenSize != g.Hidden || cfg.OutHiddenSize != g.OutHidden {
		t.Fatalf("config dims (%d, %d) != golden (%d, %d)", cfg.HiddenSize, cfg.OutHiddenSize, g.Hidden, g.OutHidden)
	}

	posIDs := visionPositionIDs(g.GridTHW, cfg.SpatialMergeSize)
	flatPos := make([]int, 0, len(posIDs)*2)
	for _, rc := range posIDs {
		flatPos = append(flatPos, rc[0], rc[1])
	}
	if !slices.Equal(flatPos, g.PosIDs) {
		t.Fatalf("pos_ids mismatch")
	}

	pixels := reshapePatches(g.PixelValues, g.NPatches, cfg.PatchInputDim)
	out, err := m.Forward(pixels, g.GridTHW)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}

	checkAnchorBar(t, "glm-ocr-vision-tiny s1 (patch_embed)", flatten2D(out.PatchEmbed), g.S1)
	checkAnchorBar(t, "glm-ocr-vision-tiny s2 (post_layernorm)", flatten2D(out.PostLayerNorm), g.S2)
	checkAnchorBar(t, "glm-ocr-vision-tiny s3 (downsample)", flatten2D(out.LastHiddenState), g.S3)
	checkAnchorBarAt(t, "glm-ocr-vision-tiny s4 (pooler_output)", flatten2D(out.PoolerOutput), g.S4, 2e-5) // golden is 1.43e-5 from HF float64, as refforward is
}

func TestParseGlmOcrConfigAndRejections(t *testing.T) {
	t.Parallel()

	t.Run("standalone_defaults", func(t *testing.T) {
		t.Parallel()
		cfg, err := ParseGlmOcrConfig([]byte(`{"model_type":"glm_ocr_vision"}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.Depth != 24 || cfg.HiddenSize != 1024 || cfg.IntermediateSize != 4096 ||
			cfg.OutHiddenSize != 1536 || cfg.MergerContextDim != 1536*3 || cfg.NumHeads != 16 ||
			cfg.HeadDim != 64 || cfg.PatchSize != 14 || cfg.RMSNormEps != 1e-5 ||
			!cfg.AttentionBias || cfg.HiddenAct != ActSiLU || cfg.RopeTheta != 10000.0 {
			t.Fatalf("unexpected defaults: %+v", cfg)
		}
	})

	rejects := []struct {
		name    string
		json    string
		wantSub string
	}{
		{"bad_model_type", `{"model_type":"qwen3_vl_vision"}`, "glm_ocr_vision"},
		{"bad_rope_type", `{"model_type":"glm_ocr_vision","rope_parameters":{"rope_type":"yarn"}}`, "yarn"},
		{"zero_eps", `{"model_type":"glm_ocr_vision","rms_norm_eps":0}`, "rms_norm_eps"},
		{"indivisible_heads", `{"model_type":"glm_ocr_vision","hidden_size":30,"num_heads":4}`, "not divisible"},
		{"head_dim_not_mult_4", `{"model_type":"glm_ocr_vision","hidden_size":20,"num_heads":2}`, "divisible by 4"},
		{"bad_act", `{"model_type":"glm_ocr_vision","hidden_act":"relu2"}`, "relu2"},
	}
	for _, tc := range rejects {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := ParseGlmOcrConfig([]byte(tc.json))
			if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("ParseGlmOcrConfig err=%v, want substring %q", err, tc.wantSub)
			}
		})
	}
}

// TestSyntheticGlmOcrNoBiasAndMerge3 exercises GLM-OCR options not covered by
// glm-ocr-vision-tiny: attention_bias=false (no QKV/proj/MLP biases),
// spatial_merge_size=3, multi-frame t=2, in_channels=2, rms_norm_eps=1e-4,
// hidden_act="gelu", and standalone "" tensor prefix.
func TestSyntheticGlmOcrNoBiasAndMerge3(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(4601, 4602))

	const (
		hidden    = 8
		inter     = 12
		outHidden = 10
		inChans   = 2
		ctxDim    = outHidden * inChans
		nHeads    = 2
		headDim   = hidden / nHeads
		patchSz   = 2
		tempPatch = 1
		mergeSz   = 3
		patchDim  = inChans * tempPatch * patchSz * patchSz
		eps       = 1e-4
	)

	tensors := []synthTensor{
		{"patch_embed.proj.weight", []int{hidden, inChans, tempPatch, patchSz, patchSz}, randF32(rng, hidden*patchDim, 0, 0.25)},
		{"patch_embed.proj.bias", []int{hidden}, randF32(rng, hidden, 0, 0.1)},
	}
	for i := range 2 {
		bp := fmt.Sprintf("blocks.%d.", i)
		tensors = append(tensors,
			synthTensor{bp + "norm1.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.25)},
			synthTensor{bp + "attn.qkv.weight", []int{3 * hidden, hidden}, randF32(rng, 3*hidden*hidden, 0, 0.3)},
			synthTensor{bp + "attn.q_norm.weight", []int{headDim}, randF32(rng, headDim, 1.0, 0.25)},
			synthTensor{bp + "attn.k_norm.weight", []int{headDim}, randF32(rng, headDim, 1.0, 0.25)},
			synthTensor{bp + "attn.proj.weight", []int{hidden, hidden}, randF32(rng, hidden*hidden, 0, 0.25)},
			synthTensor{bp + "norm2.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.25)},
			synthTensor{bp + "mlp.gate_proj.weight", []int{inter, hidden}, randF32(rng, inter*hidden, 0, 0.25)},
			synthTensor{bp + "mlp.up_proj.weight", []int{inter, hidden}, randF32(rng, inter*hidden, 0, 0.25)},
			synthTensor{bp + "mlp.down_proj.weight", []int{hidden, inter}, randF32(rng, hidden*inter, 0, 0.25)},
		)
	}
	tensors = append(tensors,
		synthTensor{"post_layernorm.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.2)},
		synthTensor{"downsample.weight", []int{outHidden, hidden, mergeSz, mergeSz}, randF32(rng, outHidden*hidden*mergeSz*mergeSz, 0, 0.2)},
		synthTensor{"downsample.bias", []int{outHidden}, randF32(rng, outHidden, 0, 0.1)},
		synthTensor{"merger.proj.weight", []int{outHidden, outHidden}, randF32(rng, outHidden*outHidden, 0, 0.2)},
		synthTensor{"merger.post_projection_norm.weight", []int{outHidden}, randF32(rng, outHidden, 1.0, 0.2)},
		synthTensor{"merger.post_projection_norm.bias", []int{outHidden}, randF32(rng, outHidden, 0, 0.1)},
		synthTensor{"merger.gate_proj.weight", []int{ctxDim, outHidden}, randF32(rng, ctxDim*outHidden, 0, 0.2)},
		synthTensor{"merger.up_proj.weight", []int{ctxDim, outHidden}, randF32(rng, ctxDim*outHidden, 0, 0.2)},
		synthTensor{"merger.down_proj.weight", []int{outHidden, ctxDim}, randF32(rng, outHidden*ctxDim, 0, 0.2)},
	)

	cfgJSON := fmt.Sprintf(`{"model_type":"glm_ocr_vision","depth":2,"hidden_size":%d,
		"intermediate_size":%d,"out_hidden_size":%d,"num_heads":%d,"in_channels":%d,
		"patch_size":%d,"temporal_patch_size":%d,"spatial_merge_size":%d,
		"rms_norm_eps":%g,"attention_bias":false,"hidden_act":"gelu"}`,
		hidden, inter, outHidden, nHeads, inChans, patchSz, tempPatch, mergeSz, eps)

	dir := t.TempDir()
	writeSynthCheckpoint(t, dir, cfgJSON, tensors)
	m, err := LoadGlmOcr(dir)
	if err != nil {
		t.Fatalf("LoadGlmOcr: %v", err)
	}
	defer m.Close()

	gridTHW := [][3]int{{2, 3, 6}, {1, 6, 3}}
	pixels := make([][]float64, 54)
	for i := range pixels {
		row := make([]float64, patchDim)
		for j := range patchDim {
			row[j] = rng.NormFloat64()
		}
		pixels[i] = row
	}
	out, err := m.Forward(pixels, gridTHW)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}
	if len(out.LastHiddenState) != 6 || len(out.PoolerOutput) != 6 {
		t.Fatalf("unexpected output len: last=%d pooler=%d", len(out.LastHiddenState), len(out.PoolerOutput))
	}

	alone, err := m.Forward(pixels[36:], [][3]int{{1, 6, 3}})
	if err != nil {
		t.Fatalf("Forward(alone): %v", err)
	}
	if d := maxAbsDiff(flatten2D(out.PoolerOutput[4:]), flatten2D(alone.PoolerOutput)); d != 0 {
		t.Errorf("batched vs alone pooler diff = %.3e (want 0)", d)
	}
	for i, v := range flatten2D(out.PoolerOutput) {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("non-finite pooler output at %d: %v", i, v)
		}
	}
}
