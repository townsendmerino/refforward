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

type gemma4VisionGolden struct {
	Note             string    `json:"note"`
	TextHiddenSize   int       `json:"text_hidden_size"`
	NumPatches       int       `json:"num_patches"`
	PatchesShape     []int     `json:"patches_shape"`
	Patches          []float64 `json:"patches"`
	PositionIDsShape []int     `json:"position_ids_shape"`
	PositionIDs      []int     `json:"position_ids"`
	PooledShape      []int     `json:"pooled_shape"`
	Pooled           []float64 `json:"pooled"`
	ProjectedShape   []int     `json:"projected_shape"`
	Projected        []float64 `json:"projected"`
}

func TestAnchorGemma4VisionTiny(t *testing.T) {
	t.Parallel()

	raw, err := os.ReadFile(filepath.Join("..", "testdata", "gemma4_vision_golden.json"))
	if err != nil {
		t.Fatalf("read gemma4_vision_golden.json: %v", err)
	}
	var g gemma4VisionGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse gemma4_vision_golden.json: %v", err)
	}

	m, err := LoadGemma4Vision(filepath.Join("..", "testdata", "gemma4-vision-tiny"))
	if err != nil {
		t.Fatalf("LoadGemma4Vision: %v", err)
	}
	defer m.Close()

	cfg := m.Config()
	if cfg.TextHiddenSize != g.TextHiddenSize {
		t.Fatalf("TextHiddenSize=%d, want %d", cfg.TextHiddenSize, g.TextHiddenSize)
	}
	if len(g.PatchesShape) != 3 || g.PatchesShape[0] != 1 || g.PatchesShape[1] != g.NumPatches {
		t.Fatalf("unexpected patches_shape %v", g.PatchesShape)
	}

	patches := reshapePatches(g.Patches, g.NumPatches, g.PatchesShape[2])
	posIDs := make([][2]int, g.NumPatches)
	for i := range g.NumPatches {
		posIDs[i] = [2]int{g.PositionIDs[2*i], g.PositionIDs[2*i+1]}
	}

	out, err := m.Forward(patches, posIDs)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}
	if len(out.LastHiddenState) != g.PooledShape[0] || len(out.LastHiddenState[0]) != g.PooledShape[1] {
		t.Fatalf("pooled shape [%d, %d] != %v", len(out.LastHiddenState), len(out.LastHiddenState[0]), g.PooledShape)
	}
	if len(out.Projected) != g.ProjectedShape[0] || len(out.Projected[0]) != g.ProjectedShape[1] {
		t.Fatalf("projected shape [%d, %d] != %v", len(out.Projected), len(out.Projected[0]), g.ProjectedShape)
	}

	checkAnchorBarAt(t, "gemma4-vision-tiny pooled", flatten2D(out.LastHiddenState), g.Pooled, 2e-5) // golden is 1.14e-5 from HF float64, as refforward is
	checkAnchorBar(t, "gemma4-vision-tiny projected", flatten2D(out.Projected), g.Projected)
}

func TestParseGemma4VisionConfigAndRejections(t *testing.T) {
	t.Parallel()

	t.Run("standalone_defaults", func(t *testing.T) {
		t.Parallel()
		cfg, err := ParseGemma4VisionConfig([]byte(`{"model_type":"gemma4_vision"}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.HiddenSize != 768 || cfg.IntermediateSize != 3072 || cfg.NumHiddenLayers != 16 ||
			cfg.NumAttentionHeads != 12 || cfg.NumKeyValueHeads != 12 || cfg.HeadDim != 64 ||
			cfg.PatchSize != 16 || cfg.PoolingKernelSize != 3 || cfg.PositionEmbeddingSize != 10240 ||
			cfg.RMSNormEps != 1e-6 || cfg.HiddenAct != ActGELUTanh || cfg.RopeTheta != 100.0 ||
			cfg.UseClippedLinears || cfg.Standardize {
			t.Fatalf("unexpected defaults: %+v", cfg)
		}
	})

	t.Run("composite_gemma4_wrapper", func(t *testing.T) {
		t.Parallel()
		cfg, err := ParseGemma4VisionConfig([]byte(`{
			"model_type": "gemma4",
			"text_config": {"hidden_size": 128},
			"vision_config": {"model_type": "gemma4_vision", "hidden_size": 32, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "standardize": true}
		}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.TextHiddenSize != 128 || cfg.NumKeyValueHeads != 2 || !cfg.Standardize {
			t.Fatalf("unexpected wrapped cfg: %+v", cfg)
		}
	})

	t.Run("omitted_kv_heads_defaults_to_12", func(t *testing.T) {
		t.Parallel()
		cfg, err := ParseGemma4VisionConfig([]byte(`{"model_type":"gemma4_vision","num_attention_heads":24}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.NumKeyValueHeads != 12 {
			t.Fatalf("NumKeyValueHeads = %d, want 12 (HF Gemma4VisionConfig default)", cfg.NumKeyValueHeads)
		}
	})

	rejects := []struct {
		name    string
		json    string
		wantSub string
	}{
		{"bad_model_type", `{"model_type":"gemma4_unified"}`, "gemma4_vision"},
		{"attention_bias", `{"model_type":"gemma4_vision","attention_bias":true}`, "attention_bias"},
		{"bad_rope_type", `{"model_type":"gemma4_vision","rope_parameters":{"rope_type":"yarn"}}`, "yarn"},
		{"indivisible_kv_heads", `{"model_type":"gemma4_vision","num_attention_heads":6,"num_key_value_heads":4}`, "not divisible"},
		{"head_dim_not_mult_4", `{"model_type":"gemma4_vision","head_dim":6}`, "divisible by 4"},
		{"zero_eps", `{"model_type":"gemma4_vision","rms_norm_eps":0}`, "rms_norm_eps"},
		{"bad_act", `{"model_type":"gemma4_vision","hidden_activation":"relu2"}`, "relu2"},
	}
	for _, tc := range rejects {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := ParseGemma4VisionConfig([]byte(tc.json))
			if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("ParseGemma4VisionConfig err=%v, want substring %q", err, tc.wantSub)
			}
		})
	}
}

// TestSyntheticGemma4VisionStandardizePaddingAndGQA exercises Gemma 4 vision
// features not covered by gemma4-vision-tiny: standardize=true (std_bias and
// std_scale), use_clipped_linears=false, GQA (4 query heads, 2 KV heads),
// pooling_kernel_size=2, padding patches (-1, -1) masked in attention and
// stripped after pooling, and tower-only loading without embed_vision.
func TestSyntheticGemma4VisionStandardizePaddingAndGQA(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(4401, 4402))

	const (
		hidden   = 16
		inter    = 24
		nHeads   = 4
		nKVHeads = 2
		headDim  = 8 // qDim = 32 != hidden (also tests qDim != hiddenSize)
		qDim     = nHeads * headDim
		kvDim    = nKVHeads * headDim
		patchSz  = 2
		patchDim = 3 * patchSz * patchSz
		poolK    = 2
		posSize  = 12
	)

	tensors := []synthTensor{
		{"patch_embedder.input_proj.weight", []int{hidden, patchDim}, randF32(rng, hidden*patchDim, 0, 0.25)},
		{"patch_embedder.position_embedding_table", []int{2, posSize, hidden}, randF32(rng, 2*posSize*hidden, 0, 0.2)},
	}
	for i := range 2 {
		lp := fmt.Sprintf("encoder.layers.%d.", i)
		tensors = append(tensors,
			synthTensor{lp + "input_layernorm.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.2)},
			synthTensor{lp + "self_attn.q_proj.linear.weight", []int{qDim, hidden}, randF32(rng, qDim*hidden, 0, 0.25)},
			synthTensor{lp + "self_attn.k_proj.linear.weight", []int{kvDim, hidden}, randF32(rng, kvDim*hidden, 0, 0.25)},
			synthTensor{lp + "self_attn.v_proj.linear.weight", []int{kvDim, hidden}, randF32(rng, kvDim*hidden, 0, 0.25)},
			synthTensor{lp + "self_attn.o_proj.linear.weight", []int{hidden, qDim}, randF32(rng, hidden*qDim, 0, 0.25)},
			synthTensor{lp + "self_attn.q_norm.weight", []int{headDim}, randF32(rng, headDim, 1.0, 0.2)},
			synthTensor{lp + "self_attn.k_norm.weight", []int{headDim}, randF32(rng, headDim, 1.0, 0.2)},
			synthTensor{lp + "post_attention_layernorm.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.2)},
			synthTensor{lp + "pre_feedforward_layernorm.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.2)},
			synthTensor{lp + "mlp.gate_proj.linear.weight", []int{inter, hidden}, randF32(rng, inter*hidden, 0, 0.25)},
			synthTensor{lp + "mlp.up_proj.linear.weight", []int{inter, hidden}, randF32(rng, inter*hidden, 0, 0.25)},
			synthTensor{lp + "mlp.down_proj.linear.weight", []int{hidden, inter}, randF32(rng, hidden*inter, 0, 0.25)},
			synthTensor{lp + "post_feedforward_layernorm.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.2)},
		)
	}
	stdBias := randF32(rng, hidden, 0.5, 0.3)
	stdScale := randF32(rng, hidden, 0.2, 0.05)
	tensors = append(tensors,
		synthTensor{"std_bias", []int{hidden}, stdBias},
		synthTensor{"std_scale", []int{hidden}, stdScale},
	)

	cfgJSON := fmt.Sprintf(`{"model_type":"gemma4_vision","hidden_size":%d,"intermediate_size":%d,
		"num_hidden_layers":2,"num_attention_heads":%d,"num_key_value_heads":%d,"head_dim":%d,
		"patch_size":%d,"pooling_kernel_size":%d,"position_embedding_size":%d,
		"rms_norm_eps":1e-5,"hidden_activation":"silu","use_clipped_linears":false,
		"standardize":true,"rope_parameters":{"rope_theta":1000.0,"rope_type":"default"}}`,
		hidden, inter, nHeads, nKVHeads, headDim, patchSz, poolK, posSize)

	dir := t.TempDir()
	writeSynthCheckpoint(t, dir, cfgJSON, tensors)
	m, err := LoadGemma4Vision(dir)
	if err != nil {
		t.Fatalf("LoadGemma4Vision: %v", err)
	}
	defer m.Close()

	// 4x4 valid patches (16 patches -> 4 soft tokens), padded to 24 patches (8 padding patches).
	validPatches := make([][]float64, 16)
	validPos := make([][2]int, 16)
	for y := range 4 {
		for x := range 4 {
			idx := y*4 + x
			validPos[idx] = [2]int{x, y}
			row := make([]float64, patchDim)
			for j := range patchDim {
				row[j] = rng.Float64()
			}
			validPatches[idx] = row
		}
	}
	outClean, err := m.Forward(validPatches, validPos)
	if err != nil {
		t.Fatalf("Forward(clean): %v", err)
	}
	if outClean.Projected != nil {
		t.Fatalf("expected nil Projected without embed_vision tensor")
	}
	if len(outClean.LastHiddenState) != 4 {
		t.Fatalf("clean soft tokens = %d, want 4", len(outClean.LastHiddenState))
	}

	// Append 8 padded patches with huge garbage pixel values and position (-1, -1):
	// output must still have 4 soft tokens and match the unpadded run bit-for-bit.
	paddedPatches := make([][]float64, 24)
	paddedPos := make([][2]int, 24)
	copy(paddedPatches, validPatches)
	copy(paddedPos, validPos)
	for i := 16; i < 24; i++ {
		paddedPos[i] = [2]int{-1, -1}
		row := make([]float64, patchDim)
		for j := range patchDim {
			row[j] = 100.0 * rng.NormFloat64()
		}
		paddedPatches[i] = row
	}
	outPadded, err := m.Forward(paddedPatches, paddedPos)
	if err != nil {
		t.Fatalf("Forward(padded): %v", err)
	}
	if len(outPadded.LastHiddenState) != 4 {
		t.Fatalf("padded soft tokens = %d, want 4", len(outPadded.LastHiddenState))
	}
	if d := maxAbsDiff(flatten2D(outClean.LastHiddenState), flatten2D(outPadded.LastHiddenState)); d != 0 {
		t.Errorf("padding leaked into valid soft tokens: max_abs_diff=%.3e (want 0)", d)
	}
	for i, v := range flatten2D(outClean.LastHiddenState) {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("non-finite output at %d: %v", i, v)
		}
	}
}
