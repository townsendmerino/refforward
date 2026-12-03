package vision

import (
	"compress/gzip"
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

type qwen35VLVisionGolden struct {
	GridTHW       [][3]int  `json:"grid_thw"`
	NPatches      int       `json:"n_patches"`
	NMerged       int       `json:"n_merged"`
	Hidden        int       `json:"hidden"`
	OutHidden     int       `json:"out_hidden"`
	PixelValues   []float64 `json:"pixel_values"`
	S1            []float64 `json:"s1"`
	S2            []float64 `json:"s2"`
	S3            []float64 `json:"s3"`
	InterpIndices []int     `json:"interp_indices"`
	InterpWeights []float64 `json:"interp_weights"`
	PosIDs        []int     `json:"pos_ids"`
}

func TestAnchorQwen35VLVisionTiny(t *testing.T) {
	t.Parallel()

	raw, err := os.ReadFile(filepath.Join("..", "testdata", "qwen35vl_vision_golden.json"))
	if err != nil {
		t.Fatalf("read qwen35vl_vision_golden.json: %v", err)
	}
	var g qwen35VLVisionGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse qwen35vl_vision_golden.json: %v", err)
	}

	m, err := LoadQwen3VL(filepath.Join("..", "testdata", "qwen35vl-vision-tiny"))
	if err != nil {
		t.Fatalf("LoadQwen3VL: %v", err)
	}
	defer m.Close()

	cfg := m.Config()
	if cfg.HiddenSize != g.Hidden || cfg.OutHiddenSize != g.OutHidden {
		t.Fatalf("config dims (%d, %d) != golden (%d, %d)", cfg.HiddenSize, cfg.OutHiddenSize, g.Hidden, g.OutHidden)
	}
	if len(cfg.DeepstackVisualIndexes) != 0 {
		t.Fatalf("expected empty deepstack_visual_indexes, got %v", cfg.DeepstackVisualIndexes)
	}

	// Verify interpolation taps and rotary position IDs match HF exactly.
	idx, wts := bilinearAlignCornersTaps(g.GridTHW, cfg.NumGridPerSide, cfg.SpatialMergeSize)
	flatIdx := make([]int, 0, len(idx)*4)
	flatWts := make([]float64, 0, len(wts)*4)
	for i := range idx {
		flatIdx = append(flatIdx, idx[i][:]...)
		flatWts = append(flatWts, wts[i][:]...)
	}
	if !slices.Equal(flatIdx, g.InterpIndices) {
		t.Fatalf("interp_indices mismatch")
	}
	if d := maxAbsDiff(flatWts, g.InterpWeights); d > 1e-6 {
		t.Fatalf("interp_weights max_abs_diff=%.3e > 1e-6", d)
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
	if len(out.DeepstackFeatures) != 0 {
		t.Fatalf("expected 0 deepstack features, got %d", len(out.DeepstackFeatures))
	}

	checkAnchorBar(t, "qwen35vl-vision-tiny s1 (embeddings)", flatten2D(out.Embeddings), g.S1)
	checkAnchorBar(t, "qwen35vl-vision-tiny s2 (last_hidden_state)", flatten2D(out.LastHiddenState), g.S2)
	checkAnchorBarAt(t, "qwen35vl-vision-tiny s3 (pooler_output)", flatten2D(out.PoolerOutput), g.S3, 2e-5) // golden is 1.02e-5 from HF float64, as refforward is
}

type qwen3VLVisionGolden struct {
	Grids       [][3]int    `json:"grids"`
	PixelValues []float64   `json:"pixel_values"`
	Merged      []float64   `json:"merged"`
	Deepstack   [][]float64 `json:"deepstack"`
	OutHidden   int         `json:"out_hidden"`
}

func TestAnchorQwen3VLVisionTiny(t *testing.T) {
	t.Parallel()

	f, err := os.Open(filepath.Join("..", "testdata", "qwen3vl-vision-tiny", "golden.json.gz"))
	if err != nil {
		t.Fatalf("open qwen3vl-vision-tiny/golden.json.gz: %v", err)
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		t.Fatalf("gzip reader: %v", err)
	}
	defer gz.Close()
	var g qwen3VLVisionGolden
	if err := json.NewDecoder(gz).Decode(&g); err != nil {
		t.Fatalf("decode golden.json.gz: %v", err)
	}

	m, err := LoadQwen3VL(filepath.Join("..", "testdata", "qwen3vl-vision-tiny"))
	if err != nil {
		t.Fatalf("LoadQwen3VL: %v", err)
	}
	defer m.Close()

	cfg := m.Config()
	if cfg.OutHiddenSize != g.OutHidden {
		t.Fatalf("OutHiddenSize=%d, want %d", cfg.OutHiddenSize, g.OutHidden)
	}
	nPatches := len(g.PixelValues) / cfg.PatchInputDim
	pixels := reshapePatches(g.PixelValues, nPatches, cfg.PatchInputDim)

	out, err := m.Forward(pixels, g.Grids)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}
	if len(out.DeepstackFeatures) != len(g.Deepstack) {
		t.Fatalf("deepstack count %d != %d", len(out.DeepstackFeatures), len(g.Deepstack))
	}

	checkAnchorBar(t, "qwen3vl-vision-tiny merged", flatten2D(out.PoolerOutput), g.Merged)
	for i, want := range g.Deepstack {
		checkAnchorBar(t, fmt.Sprintf("qwen3vl-vision-tiny deepstack[%d]", i), flatten2D(out.DeepstackFeatures[i]), want)
	}
}

func TestParseQwen3VLConfigAndRejections(t *testing.T) {
	t.Parallel()

	t.Run("qwen3_vl_defaults", func(t *testing.T) {
		t.Parallel()
		cfg, err := ParseQwen3VLConfig([]byte(`{"model_type":"qwen3_vl_vision"}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.Depth != 27 || cfg.HiddenSize != 1152 || cfg.NumHeads != 16 || cfg.HeadDim != 72 ||
			cfg.PatchSize != 16 || cfg.NumPositionEmbeddings != 2304 || cfg.NumGridPerSide != 48 ||
			cfg.HiddenAct != ActGELUTanh {
			t.Fatalf("unexpected defaults: %+v", cfg)
		}
		if !slices.Equal(cfg.DeepstackVisualIndexes, []int{8, 16, 24}) {
			t.Fatalf("DeepstackVisualIndexes = %v", cfg.DeepstackVisualIndexes)
		}
	})

	t.Run("qwen3_5_defaults_no_deepstack", func(t *testing.T) {
		t.Parallel()
		cfg, err := ParseQwen3VLConfig([]byte(`{"model_type":"qwen3_5_moe","vision_config":{"depth":4,"hidden_size":32,"num_heads":2,"num_position_embeddings":16}}`))
		if err != nil {
			t.Fatal(err)
		}
		if len(cfg.DeepstackVisualIndexes) != 0 || cfg.NumGridPerSide != 4 {
			t.Fatalf("unexpected qwen3_5 cfg: %+v", cfg)
		}
	})

	rejects := []struct {
		name    string
		json    string
		wantSub string
	}{
		{"bad_model_type", `{"model_type":"qwen2_5_vl_vision"}`, "unsupported model_type"},
		{"non_square_pos", `{"model_type":"qwen3_vl_vision","num_position_embeddings":20}`, "perfect square"},
		{"conflicting_in_chans", `{"model_type":"qwen3_vl_vision","in_channels":3,"in_chans":1}`, "conflicting"},
		{"indivisible_heads", `{"model_type":"qwen3_vl_vision","hidden_size":30,"num_heads":4}`, "not divisible"},
		{"head_dim_not_mult_4", `{"model_type":"qwen3_vl_vision","hidden_size":20,"num_heads":2}`, "divisible by 4"},
		{"dup_deepstack", `{"model_type":"qwen3_vl_vision","deepstack_visual_indexes":[1,1]}`, "duplicate"},
		{"neg_deepstack", `{"model_type":"qwen3_vl_vision","deepstack_visual_indexes":[-1]}`, "negative"},
		{"bad_act", `{"model_type":"qwen3_vl_vision","hidden_act":"relu2"}`, "relu2"},
	}
	for _, tc := range rejects {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := ParseQwen3VLConfig([]byte(tc.json))
			if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("ParseQwen3VLConfig err=%v, want substring %q", err, tc.wantSub)
			}
		})
	}
}

// TestSyntheticQwen3VLMultiFrameAndMerge3 exercises Qwen3-VL options not
// covered by the tiny goldens: multi-frame (t=2), spatial_merge_size=3,
// hidden_act="silu", in_channels=1, standalone "" tensor prefix, and verifies
// frame isolation and post-shuffle DeepStack merger norm behavior.
func TestSyntheticQwen3VLMultiFrameAndMerge3(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(3501, 3502))

	const (
		hidden    = 8
		inter     = 12
		outHidden = 10
		nHeads    = 2
		inChans   = 1
		patchSz   = 2
		tempPatch = 1
		mergeSz   = 3
		mergeUnit = mergeSz * mergeSz // 9
		mergeDim  = hidden * mergeUnit
		numPos    = 25 // 5x5 table
		patchDim  = inChans * tempPatch * patchSz * patchSz
	)

	tensors := []synthTensor{
		{"patch_embed.proj.weight", []int{hidden, inChans, tempPatch, patchSz, patchSz}, randF32(rng, hidden*patchDim, 0, 0.25)},
		{"patch_embed.proj.bias", []int{hidden}, randF32(rng, hidden, 0, 0.1)},
		{"pos_embed.weight", []int{numPos, hidden}, randF32(rng, numPos*hidden, 0, 0.2)},
	}
	for i := range 2 {
		bp := fmt.Sprintf("blocks.%d.", i)
		tensors = append(tensors,
			synthTensor{bp + "norm1.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.2)},
			synthTensor{bp + "norm1.bias", []int{hidden}, randF32(rng, hidden, 0, 0.1)},
			synthTensor{bp + "attn.qkv.weight", []int{3 * hidden, hidden}, randF32(rng, 3*hidden*hidden, 0, 0.3)},
			synthTensor{bp + "attn.qkv.bias", []int{3 * hidden}, randF32(rng, 3*hidden, 0, 0.1)},
			synthTensor{bp + "attn.proj.weight", []int{hidden, hidden}, randF32(rng, hidden*hidden, 0, 0.25)},
			synthTensor{bp + "attn.proj.bias", []int{hidden}, randF32(rng, hidden, 0, 0.1)},
			synthTensor{bp + "norm2.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.2)},
			synthTensor{bp + "norm2.bias", []int{hidden}, randF32(rng, hidden, 0, 0.1)},
			synthTensor{bp + "mlp.linear_fc1.weight", []int{inter, hidden}, randF32(rng, inter*hidden, 0, 0.25)},
			synthTensor{bp + "mlp.linear_fc1.bias", []int{inter}, randF32(rng, inter, 0, 0.1)},
			synthTensor{bp + "mlp.linear_fc2.weight", []int{hidden, inter}, randF32(rng, hidden*inter, 0, 0.25)},
			synthTensor{bp + "mlp.linear_fc2.bias", []int{hidden}, randF32(rng, hidden, 0, 0.1)},
		)
	}
	tensors = append(tensors,
		synthTensor{"merger.norm.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.2)},
		synthTensor{"merger.norm.bias", []int{hidden}, randF32(rng, hidden, 0, 0.1)},
		synthTensor{"merger.linear_fc1.weight", []int{mergeDim, mergeDim}, randF32(rng, mergeDim*mergeDim, 0, 0.15)},
		synthTensor{"merger.linear_fc1.bias", []int{mergeDim}, randF32(rng, mergeDim, 0, 0.1)},
		synthTensor{"merger.linear_fc2.weight", []int{outHidden, mergeDim}, randF32(rng, outHidden*mergeDim, 0, 0.15)},
		synthTensor{"merger.linear_fc2.bias", []int{outHidden}, randF32(rng, outHidden, 0, 0.1)},
		synthTensor{"deepstack_merger_list.0.norm.weight", []int{mergeDim}, randF32(rng, mergeDim, 1.0, 0.2)},
		synthTensor{"deepstack_merger_list.0.norm.bias", []int{mergeDim}, randF32(rng, mergeDim, 0, 0.1)},
		synthTensor{"deepstack_merger_list.0.linear_fc1.weight", []int{mergeDim, mergeDim}, randF32(rng, mergeDim*mergeDim, 0, 0.15)},
		synthTensor{"deepstack_merger_list.0.linear_fc1.bias", []int{mergeDim}, randF32(rng, mergeDim, 0, 0.1)},
		synthTensor{"deepstack_merger_list.0.linear_fc2.weight", []int{outHidden, mergeDim}, randF32(rng, outHidden*mergeDim, 0, 0.15)},
		synthTensor{"deepstack_merger_list.0.linear_fc2.bias", []int{outHidden}, randF32(rng, outHidden, 0, 0.1)},
	)

	cfgJSON := fmt.Sprintf(`{"model_type":"qwen3_vl_vision","depth":2,"hidden_size":%d,
		"intermediate_size":%d,"out_hidden_size":%d,"num_heads":%d,"in_channels":%d,
		"patch_size":%d,"temporal_patch_size":%d,"spatial_merge_size":%d,
		"num_position_embeddings":%d,"deepstack_visual_indexes":[0],"hidden_act":"silu"}`,
		hidden, inter, outHidden, nHeads, inChans, patchSz, tempPatch, mergeSz, numPos)

	dir := t.TempDir()
	writeSynthCheckpoint(t, dir, cfgJSON, tensors)
	m, err := LoadQwen3VL(dir)
	if err != nil {
		t.Fatalf("LoadQwen3VL: %v", err)
	}
	defer m.Close()

	// Two items: 2-frame 3x6 and 1-frame 6x3 (total 54 patches, 6 merged tokens).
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
	if len(out.PoolerOutput) != 6 || len(out.DeepstackFeatures) != 1 || len(out.DeepstackFeatures[0]) != 6 {
		t.Fatalf("unexpected output shapes: pooler=%d ds=%d", len(out.PoolerOutput), len(out.DeepstackFeatures))
	}

	// Verify item1 alone matches its slice of the batched call bit-for-bit.
	alone, err := m.Forward(pixels[36:], [][3]int{{1, 6, 3}})
	if err != nil {
		t.Fatalf("Forward(alone): %v", err)
	}
	if d := maxAbsDiff(flatten2D(out.PoolerOutput[4:]), flatten2D(alone.PoolerOutput)); d != 0 {
		t.Errorf("batched vs alone pooler diff = %.3e (want 0)", d)
	}
	if d := maxAbsDiff(flatten2D(out.DeepstackFeatures[0][4:]), flatten2D(alone.DeepstackFeatures[0])); d != 0 {
		t.Errorf("batched vs alone deepstack diff = %.3e (want 0)", d)
	}

	for i, v := range flatten2D(out.PoolerOutput) {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("non-finite pooler output at %d: %v", i, v)
		}
	}
}
