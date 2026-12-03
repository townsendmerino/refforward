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

type qwen25VLVisionGolden struct {
	Note               string    `json:"note"`
	GridTHW            [][3]int  `json:"grid_thw"`
	NPatches           int       `json:"n_patches"`
	NMerged            int       `json:"n_merged"`
	PixelValuesShape   []int     `json:"pixel_values_shape"`
	PixelValues        []float64 `json:"pixel_values"`
	VitHiddenShape     []int     `json:"vit_hidden_shape"`
	VitHidden          []float64 `json:"vit_hidden"`
	ImageFeaturesShape []int     `json:"image_features_shape"`
	ImageFeatures      []float64 `json:"image_features"`
}

func TestAnchorQwen25VLVisionTiny(t *testing.T) {
	t.Parallel()

	raw, err := os.ReadFile(filepath.Join("..", "testdata", "qwen25vl_vision_golden.json"))
	if err != nil {
		t.Fatalf("read qwen25vl_vision_golden.json: %v", err)
	}
	var g qwen25VLVisionGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse qwen25vl_vision_golden.json: %v", err)
	}

	m, err := LoadQwen25VL(filepath.Join("..", "testdata", "qwen25vl-vision-tiny"))
	if err != nil {
		t.Fatalf("LoadQwen25VL: %v", err)
	}
	defer m.Close()

	if len(g.PixelValuesShape) != 2 || g.PixelValuesShape[0] != g.NPatches {
		t.Fatalf("unexpected pixel_values_shape %v", g.PixelValuesShape)
	}
	pixels := reshapePatches(g.PixelValues, g.PixelValuesShape[0], g.PixelValuesShape[1])

	out, err := m.Forward(pixels, g.GridTHW)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}
	if len(out.LastHiddenState) != g.VitHiddenShape[0] || len(out.LastHiddenState[0]) != g.VitHiddenShape[1] {
		t.Fatalf("vit_hidden shape [%d, %d] != %v", len(out.LastHiddenState), len(out.LastHiddenState[0]), g.VitHiddenShape)
	}
	if len(out.PoolerOutput) != g.ImageFeaturesShape[0] || len(out.PoolerOutput[0]) != g.ImageFeaturesShape[1] {
		t.Fatalf("image_features shape [%d, %d] != %v", len(out.PoolerOutput), len(out.PoolerOutput[0]), g.ImageFeaturesShape)
	}

	checkAnchorBar(t, "qwen25vl-vision-tiny vit_hidden", flatten2D(out.LastHiddenState), g.VitHidden)
	checkAnchorBar(t, "qwen25vl-vision-tiny image_features", flatten2D(out.PoolerOutput), g.ImageFeatures)
}

func TestParseQwen25VLConfigAndRejections(t *testing.T) {
	t.Parallel()

	t.Run("standalone_defaults", func(t *testing.T) {
		t.Parallel()
		cfg, err := ParseQwen25VLConfig([]byte(`{"model_type":"qwen2_5_vl_vision"}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.Depth != 32 || cfg.HiddenSize != 3584 || cfg.NumHeads != 16 || cfg.HeadDim != 224 ||
			cfg.PatchSize != 14 || cfg.TemporalPatchSize != 2 || cfg.SpatialMergeSize != 2 ||
			cfg.WindowSize != 112 || cfg.OutHiddenSize != 3584 || cfg.HiddenAct != ActSiLU {
			t.Fatalf("unexpected defaults: %+v", cfg)
		}
		if !slices.Equal(cfg.FullAttBlockIndexes, []int{7, 15, 23, 31}) {
			t.Fatalf("FullAttBlockIndexes = %v", cfg.FullAttBlockIndexes)
		}
	})

	t.Run("explicit_empty_fullatt_and_in_chans", func(t *testing.T) {
		t.Parallel()
		cfg, err := ParseQwen25VLConfig([]byte(`{"model_type":"qwen2_5_vl","vision_config":{"depth":2,"hidden_size":16,"num_heads":2,"in_chans":1,"fullatt_block_indexes":[]}}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.InChannels != 1 || len(cfg.FullAttBlockIndexes) != 0 {
			t.Fatalf("unexpected cfg: %+v", cfg)
		}
	})

	rejects := []struct {
		name    string
		json    string
		wantSub string
	}{
		{"bad_model_type", `{"model_type":"pixtral"}`, "qwen2_5_vl_vision"},
		{"conflicting_in_chans", `{"model_type":"qwen2_5_vl_vision","in_channels":3,"in_chans":1}`, "conflicting"},
		{"indivisible_heads", `{"model_type":"qwen2_5_vl_vision","hidden_size":30,"num_heads":4}`, "not divisible"},
		{"head_dim_not_mult_4", `{"model_type":"qwen2_5_vl_vision","hidden_size":20,"num_heads":2}`, "divisible by 4"},
		{"window_too_small", `{"model_type":"qwen2_5_vl_vision","patch_size":14,"spatial_merge_size":2,"window_size":20}`, "window_size"},
		{"bad_act", `{"model_type":"qwen2_5_vl_vision","hidden_act":"relu2"}`, "relu2"},
	}
	for _, tc := range rejects {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := ParseQwen25VLConfig([]byte(tc.json))
			if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("ParseQwen25VLConfig err=%v, want substring %q", err, tc.wantSub)
			}
		})
	}
}

// TestSyntheticQwen25VLWindowReorderAndMultiFrame exercises features not seen
// by qwen25vl-vision-tiny (whose 4x6 grid fits inside a single 112px window):
// non-identity window reordering across multiple partial windows, multi-frame
// (t=2) and multi-image grid_thw, "model.visual." tensor prefix, and exact-erf
// GELU MLP activation.
func TestSyntheticQwen25VLWindowReorderAndMultiFrame(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(2501, 2502))

	const (
		hidden    = 8
		inter     = 12
		outHidden = 10
		nHeads    = 2
		headDim   = hidden / nHeads // 4
		inChans   = 1
		patchSz   = 2
		tempPatch = 1
		mergeSz   = 2
		mergeUnit = mergeSz * mergeSz // 4
		mergeDim  = hidden * mergeUnit
		winSize   = 8 // vit_merger_window_size = 8 / 2 / 2 = 2
		patchDim  = inChans * tempPatch * patchSz * patchSz
	)

	// Two items: item0 is 2 frames of 6x6 (llm 3x3 -> 4 windows of sizes 2x2, 2x1, 1x2, 1x1 per frame),
	// item1 is 1 frame of 4x6 (llm 2x3 -> 2 windows of sizes 2x2, 2x1).
	gridTHW := [][3]int{{2, 6, 6}, {1, 4, 6}}
	winIdx, cuWin := qwen25VLWindowIndex(gridTHW, mergeSz, winSize, patchSz)
	wantWinIdx := []int{
		// frame 0 (llm 3x3): win(0,0)=[0,1,3,4], win(0,1)=[2,5], win(1,0)=[6,7], win(1,1)=[8]
		0, 1, 3, 4, 2, 5, 6, 7, 8,
		// frame 1 (offset 9):
		9, 10, 12, 13, 11, 14, 15, 16, 17,
		// item 1 (llm 2x3, offset 18): win(0,0)=[18,19,21,22], win(0,1)=[20,23]
		18, 19, 21, 22, 20, 23,
	}
	wantCuWin := []int{0, 16, 24, 32, 36, 52, 60, 68, 72, 88, 96}
	if !slices.Equal(winIdx, wantWinIdx) {
		t.Fatalf("windowIndex = %v, want %v", winIdx, wantWinIdx)
	}
	if !slices.Equal(cuWin, wantCuWin) {
		t.Fatalf("cuWindowSeqlens = %v, want %v", cuWin, wantCuWin)
	}

	pfx := "model.visual."
	patchW := randF32(rng, hidden*patchDim, 0, 0.3)
	tensors := []synthTensor{
		{pfx + "patch_embed.proj.weight", []int{hidden, inChans, tempPatch, patchSz, patchSz}, patchW},
	}
	for i := range 2 {
		bp := fmt.Sprintf("%sblocks.%d.", pfx, i)
		tensors = append(tensors,
			synthTensor{bp + "norm1.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.15)},
			synthTensor{bp + "attn.qkv.weight", []int{3 * hidden, hidden}, randF32(rng, 3*hidden*hidden, 0, 0.25)},
			synthTensor{bp + "attn.qkv.bias", []int{3 * hidden}, randF32(rng, 3*hidden, 0, 0.1)},
			synthTensor{bp + "attn.proj.weight", []int{hidden, hidden}, randF32(rng, hidden*hidden, 0, 0.25)},
			synthTensor{bp + "attn.proj.bias", []int{hidden}, randF32(rng, hidden, 0, 0.1)},
			synthTensor{bp + "norm2.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.15)},
			synthTensor{bp + "mlp.gate_proj.weight", []int{inter, hidden}, randF32(rng, inter*hidden, 0, 0.25)},
			synthTensor{bp + "mlp.gate_proj.bias", []int{inter}, randF32(rng, inter, 0, 0.1)},
			synthTensor{bp + "mlp.up_proj.weight", []int{inter, hidden}, randF32(rng, inter*hidden, 0, 0.25)},
			synthTensor{bp + "mlp.up_proj.bias", []int{inter}, randF32(rng, inter, 0, 0.1)},
			synthTensor{bp + "mlp.down_proj.weight", []int{hidden, inter}, randF32(rng, hidden*inter, 0, 0.25)},
			synthTensor{bp + "mlp.down_proj.bias", []int{hidden}, randF32(rng, hidden, 0, 0.1)},
		)
	}
	tensors = append(tensors,
		synthTensor{pfx + "merger.ln_q.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.15)},
		synthTensor{pfx + "merger.mlp.0.weight", []int{mergeDim, mergeDim}, randF32(rng, mergeDim*mergeDim, 0, 0.2)},
		synthTensor{pfx + "merger.mlp.0.bias", []int{mergeDim}, randF32(rng, mergeDim, 0, 0.1)},
		synthTensor{pfx + "merger.mlp.2.weight", []int{outHidden, mergeDim}, randF32(rng, outHidden*mergeDim, 0, 0.2)},
		synthTensor{pfx + "merger.mlp.2.bias", []int{outHidden}, randF32(rng, outHidden, 0, 0.1)},
	)

	cfgJSON := fmt.Sprintf(`{"model_type":"qwen2_5_vl","vision_config":{
		"model_type":"qwen2_5_vl_vision","depth":2,"hidden_size":%d,"intermediate_size":%d,
		"out_hidden_size":%d,"num_heads":%d,"in_channels":%d,"patch_size":%d,
		"temporal_patch_size":%d,"spatial_merge_size":%d,"window_size":%d,
		"fullatt_block_indexes":[1],"hidden_act":"gelu"}}`,
		hidden, inter, outHidden, nHeads, inChans, patchSz, tempPatch, mergeSz, winSize)

	dir := t.TempDir()
	writeSynthCheckpoint(t, dir, cfgJSON, tensors)

	m, err := LoadQwen25VL(dir)
	if err != nil {
		t.Fatalf("LoadQwen25VL: %v", err)
	}
	defer m.Close()

	totalPatches := 2*6*6 + 1*4*6 // 96
	pixels := make([][]float64, totalPatches)
	for i := range totalPatches {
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

	// Verify frame isolation: running item1 (1x4x6) alone must produce bit-identical
	// outputs to item1's slice of the two-item batch.
	item1Pixels := pixels[72:]
	alone, err := m.Forward(item1Pixels, [][3]int{{1, 4, 6}})
	if err != nil {
		t.Fatalf("Forward(item1 alone): %v", err)
	}
	if d := maxAbsDiff(flatten2D(out.LastHiddenState[72:]), flatten2D(alone.LastHiddenState)); d != 0 {
		t.Errorf("item1 last_hidden_state batched vs alone differ by %.3e (want 0)", d)
	}
	if d := maxAbsDiff(flatten2D(out.PoolerOutput[18:]), flatten2D(alone.PoolerOutput)); d != 0 {
		t.Errorf("item1 pooler_output batched vs alone differ by %.3e (want 0)", d)
	}

	// Verify frame 0 and frame 1 of item0 are independent (same pixels -> identical outputs).
	sameFrames := make([][]float64, 72)
	copy(sameFrames[:36], pixels[:36])
	copy(sameFrames[36:], pixels[:36])
	outSame, err := m.Forward(sameFrames, [][3]int{{2, 6, 6}})
	if err != nil {
		t.Fatalf("Forward(duplicate frames): %v", err)
	}
	if d := maxAbsDiff(flatten2D(outSame.PoolerOutput[:9]), flatten2D(outSame.PoolerOutput[9:])); d != 0 {
		t.Errorf("identical video frames produced different pooler outputs (diff %.3e)", d)
	}

	// Verify windowed block (block 0) differs from full-attention block: if we
	// change block 0 to full attention, the output must change.
	cfgFullJSON := strings.ReplaceAll(cfgJSON, `"fullatt_block_indexes":[1]`, `"fullatt_block_indexes":[0,1]`)
	dirFull := t.TempDir()
	writeSynthCheckpoint(t, dirFull, cfgFullJSON, tensors)
	mFull, err := LoadQwen25VL(dirFull)
	if err != nil {
		t.Fatalf("LoadQwen25VL(all full): %v", err)
	}
	defer mFull.Close()
	outFull, err := mFull.Forward(pixels, gridTHW)
	if err != nil {
		t.Fatalf("Forward(all full): %v", err)
	}
	if d := maxAbsDiff(flatten2D(out.PoolerOutput), flatten2D(outFull.PoolerOutput)); d < 1e-4 {
		t.Errorf("windowed vs full attention differed by only %.3e (expected windowing to change output)", d)
	}

	// Verify non-zero qkv.bias contributes (tiny fixture has default zero linear biases).
	tensorsZeroBias := make([]synthTensor, len(tensors))
	copy(tensorsZeroBias, tensors)
	for i := range tensorsZeroBias {
		if strings.HasSuffix(tensorsZeroBias[i].name, "attn.qkv.bias") {
			tensorsZeroBias[i] = synthTensor{
				name:  tensorsZeroBias[i].name,
				shape: tensorsZeroBias[i].shape,
				data:  make([]float32, len(tensorsZeroBias[i].data)),
			}
		}
	}
	dirZeroB := t.TempDir()
	writeSynthCheckpoint(t, dirZeroB, cfgJSON, tensorsZeroBias)
	mZeroB, err := LoadQwen25VL(dirZeroB)
	if err != nil {
		t.Fatalf("LoadQwen25VL(zero qkv bias): %v", err)
	}
	defer mZeroB.Close()
	outZeroB, err := mZeroB.Forward(pixels, gridTHW)
	if err != nil {
		t.Fatalf("Forward(zero qkv bias): %v", err)
	}
	if d := maxAbsDiff(flatten2D(out.PoolerOutput), flatten2D(outZeroB.PoolerOutput)); d < 1e-4 {
		t.Errorf("zeroing qkv.bias changed output by only %.3e (< 1e-4)", d)
	}

	// Verify no NaN/Inf.
	for i, v := range flatten2D(out.PoolerOutput) {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("non-finite pooler output at %d: %v", i, v)
		}
	}
}
