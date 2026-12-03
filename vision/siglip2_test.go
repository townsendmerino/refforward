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

type siglip2TileGolden struct {
	Grid    [2]int               `json:"grid"`
	Patches []float64            `json:"patches"`
	Stages  map[string][]float64 `json:"stages"`
}

type siglip2FloatResizeGolden struct {
	Size [2]int    `json:"size"`
	Out  []float64 `json:"out"`
}

type siglip2Golden struct {
	Note         string                       `json:"note"`
	Hidden       int                          `json:"hidden"`
	Patch        int                          `json:"patch"`
	Tiles        map[string]siglip2TileGolden `json:"tiles"`
	FloatSrc     []float64                    `json:"float_src"`
	FloatSrcSize [3]int                       `json:"float_src_size"` // [H, W, C]
	Floats       []siglip2FloatResizeGolden   `json:"floats"`
}

func reshapePatches(flat []float64, nPatches, patchDim int) [][]float64 {
	out := make([][]float64, nPatches)
	for i := range nPatches {
		out[i] = flat[i*patchDim : (i+1)*patchDim]
	}
	return out
}

func TestAnchorSiglip2NaFlexTiny(t *testing.T) {
	t.Parallel()

	raw, err := os.ReadFile(filepath.Join("..", "testdata", "siglip2_naflex_golden.json"))
	if err != nil {
		t.Fatalf("read siglip2_naflex_golden.json: %v", err)
	}
	var g siglip2Golden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse siglip2_naflex_golden.json: %v", err)
	}

	// Verify ResizeBilinearAA directly against PyTorch F.interpolate(bilinear, align_corners=False, antialias=True).
	for _, fr := range g.Floats {
		got := ResizeBilinearAA(g.FloatSrc, g.FloatSrcSize[0], g.FloatSrcSize[1], g.FloatSrcSize[2], fr.Size[0], fr.Size[1])
		label := fmt.Sprintf("siglip2-naflex resizeBilinearAA %dx%d->%dx%d", g.FloatSrcSize[0], g.FloatSrcSize[1], fr.Size[0], fr.Size[1])
		checkAnchorBar(t, label, got, fr.Out)
	}

	m, err := LoadSiglip2(filepath.Join("..", "testdata", "siglip2-naflex-tiny"))
	if err != nil {
		t.Fatalf("LoadSiglip2: %v", err)
	}
	defer m.Close()

	cfg := m.Config()
	if cfg.HiddenSize != g.Hidden || cfg.PatchSize != g.Patch {
		t.Fatalf("config hidden=%d patch=%d, want %d %d", cfg.HiddenSize, cfg.PatchSize, g.Hidden, g.Patch)
	}

	// Run each tile unpadded and also padded to maxLen=30 with key mask, matching HF's batched NaFlex path.
	maxLen := 0
	tileOrder := []string{"grow", "shrink", "same"}
	for _, name := range tileOrder {
		tile := g.Tiles[name]
		maxLen = max(maxLen, tile.Grid[0]*tile.Grid[1])
	}

	for _, name := range tileOrder {
		tile := g.Tiles[name]
		gh, gw := tile.Grid[0], tile.Grid[1]
		nValid := gh * gw
		patches := reshapePatches(tile.Patches, nValid, cfg.PatchInputDim)

		out, err := m.Forward(patches, gh, gw, nil)
		if err != nil {
			t.Fatalf("Forward(%s): %v", name, err)
		}
		checkAnchorBar(t, fmt.Sprintf("siglip2-naflex %s(%dx%d) embeddings", name, gh, gw), flatten2D(out.Embeddings), tile.Stages["embeddings"])
		checkAnchorBar(t, fmt.Sprintf("siglip2-naflex %s(%dx%d) layer0", name, gh, gw), flatten2D(out.LayerStates[0]), tile.Stages["layer0"])
		checkAnchorBar(t, fmt.Sprintf("siglip2-naflex %s(%dx%d) layer1", name, gh, gw), flatten2D(out.LayerStates[1]), tile.Stages["layer1"])
		checkAnchorBar(t, fmt.Sprintf("siglip2-naflex %s(%dx%d) last", name, gh, gw), flatten2D(out.LastHiddenState), tile.Stages["last"])

		// Padded run with non-zero garbage in padded slots: attention mask must keep valid rows bit-identical.
		padded := make([][]float64, maxLen)
		mask := make([]bool, maxLen)
		for i := range nValid {
			padded[i] = patches[i]
			mask[i] = true
		}
		for i := nValid; i < maxLen; i++ {
			junk := make([]float64, cfg.PatchInputDim)
			for j := range junk {
				junk[j] = float64(i+1) * 10.0
			}
			padded[i] = junk
		}
		padOut, err := m.Forward(padded, gh, gw, mask)
		if err != nil {
			t.Fatalf("Forward(%s padded): %v", name, err)
		}
		if d := maxAbsDiff(flatten2D(padOut.LastHiddenState[:nValid]), flatten2D(out.LastHiddenState)); d != 0 {
			t.Errorf("%s padded vs unpadded valid rows differ by %.3e (want bit-identical 0)", name, d)
		}
	}
}

func TestParseSiglip2ConfigAndRejections(t *testing.T) {
	t.Parallel()

	t.Run("defaults_and_wrapper", func(t *testing.T) {
		t.Parallel()
		cfg, err := ParseSiglip2Config([]byte(`{"model_type":"lfm2_vl","vision_config":{"model_type":"siglip2_vision_model","num_patches":64,"patch_size":8}}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.HiddenSize != 768 || cfg.PosGridSize != 8 || cfg.PatchInputDim != 3*8*8 {
			t.Fatalf("unexpected config: %+v", cfg)
		}
	})

	rejects := []struct {
		name    string
		json    string
		wantSub string
	}{
		{"bad_model_type", `{"model_type":"siglip_vision_model"}`, "siglip2_vision_model"},
		{"non_square_num_patches", `{"model_type":"siglip2_vision_model","num_patches":20}`, "perfect square"},
		{"zero_num_patches", `{"model_type":"siglip2_vision_model","num_patches":0}`, "num_patches"},
		{"indivisible_heads", `{"model_type":"siglip2_vision_model","hidden_size":30,"num_attention_heads":4}`, "not divisible"},
		{"bad_act", `{"model_type":"siglip2_vision_model","hidden_act":"silu_nope"}`, "silu_nope"},
		{"zero_eps", `{"model_type":"siglip2_vision_model","layer_norm_eps":0}`, "layer_norm_eps"},
	}
	for _, tc := range rejects {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := ParseSiglip2Config([]byte(tc.json))
			if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("ParseSiglip2Config err=%v, want substring %q", err, tc.wantSub)
			}
		})
	}
}

// TestSyntheticSiglip2PoolHeadWithMask exercises SigLIP2 options not present
// in siglip2-naflex-tiny: vision_use_head=true with a padded attention mask
// (proving the pooling head masks padded keys) and hidden_act="gelu".
func TestSyntheticSiglip2PoolHeadWithMask(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(911, 912))

	const (
		hidden     = 8
		inter      = 12
		nHeads     = 2
		channels   = 2
		patchSz    = 2
		patchDim   = channels * patchSz * patchSz
		numPatches = 9 // 3x3 table
		eps        = 1e-4
	)

	cfgJSON := fmt.Sprintf(`{"model_type":"lfm2_vl","vision_config":{
		"model_type":"siglip2_vision_model","hidden_size":%d,"intermediate_size":%d,
		"num_hidden_layers":1,"num_attention_heads":%d,"num_channels":%d,
		"patch_size":%d,"num_patches":%d,"hidden_act":"gelu","layer_norm_eps":%g,
		"vision_use_head":true}}`, hidden, inter, nHeads, channels, patchSz, numPatches, eps)

	pfx := "vision_tower."
	ts := []synthTensor{
		{pfx + "embeddings.patch_embedding.weight", []int{hidden, patchDim}, randF32(rng, hidden*patchDim, 0, 0.3)},
		{pfx + "embeddings.patch_embedding.bias", []int{hidden}, randF32(rng, hidden, 0, 0.1)},
		{pfx + "embeddings.position_embedding.weight", []int{numPatches, hidden}, randF32(rng, numPatches*hidden, 0, 0.25)},
		{pfx + "encoder.layers.0.layer_norm1.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.2)},
		{pfx + "encoder.layers.0.layer_norm1.bias", []int{hidden}, randF32(rng, hidden, 0, 0.1)},
		{pfx + "encoder.layers.0.self_attn.q_proj.weight", []int{hidden, hidden}, randF32(rng, hidden*hidden, 0, 0.3)},
		{pfx + "encoder.layers.0.self_attn.q_proj.bias", []int{hidden}, randF32(rng, hidden, 0, 0.1)},
		{pfx + "encoder.layers.0.self_attn.k_proj.weight", []int{hidden, hidden}, randF32(rng, hidden*hidden, 0, 0.3)},
		{pfx + "encoder.layers.0.self_attn.k_proj.bias", []int{hidden}, randF32(rng, hidden, 0, 0.1)},
		{pfx + "encoder.layers.0.self_attn.v_proj.weight", []int{hidden, hidden}, randF32(rng, hidden*hidden, 0, 0.3)},
		{pfx + "encoder.layers.0.self_attn.v_proj.bias", []int{hidden}, randF32(rng, hidden, 0, 0.1)},
		{pfx + "encoder.layers.0.self_attn.out_proj.weight", []int{hidden, hidden}, randF32(rng, hidden*hidden, 0, 0.3)},
		{pfx + "encoder.layers.0.self_attn.out_proj.bias", []int{hidden}, randF32(rng, hidden, 0, 0.1)},
		{pfx + "encoder.layers.0.layer_norm2.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.2)},
		{pfx + "encoder.layers.0.layer_norm2.bias", []int{hidden}, randF32(rng, hidden, 0, 0.1)},
		{pfx + "encoder.layers.0.mlp.fc1.weight", []int{inter, hidden}, randF32(rng, inter*hidden, 0, 0.3)},
		{pfx + "encoder.layers.0.mlp.fc1.bias", []int{inter}, randF32(rng, inter, 0, 0.1)},
		{pfx + "encoder.layers.0.mlp.fc2.weight", []int{hidden, inter}, randF32(rng, hidden*inter, 0, 0.3)},
		{pfx + "encoder.layers.0.mlp.fc2.bias", []int{hidden}, randF32(rng, hidden, 0, 0.1)},
		{pfx + "post_layernorm.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.2)},
		{pfx + "post_layernorm.bias", []int{hidden}, randF32(rng, hidden, 0, 0.1)},
		{pfx + "head.probe", []int{1, 1, hidden}, randF32(rng, hidden, 0, 0.3)},
		{pfx + "head.attention.in_proj_weight", []int{3 * hidden, hidden}, randF32(rng, 3*hidden*hidden, 0, 0.3)},
		{pfx + "head.attention.in_proj_bias", []int{3 * hidden}, randF32(rng, 3*hidden, 0, 0.1)},
		{pfx + "head.attention.out_proj.weight", []int{hidden, hidden}, randF32(rng, hidden*hidden, 0, 0.3)},
		{pfx + "head.attention.out_proj.bias", []int{hidden}, randF32(rng, hidden, 0, 0.1)},
		{pfx + "head.layernorm.weight", []int{hidden}, randF32(rng, hidden, 1.0, 0.2)},
		{pfx + "head.layernorm.bias", []int{hidden}, randF32(rng, hidden, 0, 0.1)},
		{pfx + "head.mlp.fc1.weight", []int{inter, hidden}, randF32(rng, inter*hidden, 0, 0.3)},
		{pfx + "head.mlp.fc1.bias", []int{inter}, randF32(rng, inter, 0, 0.1)},
		{pfx + "head.mlp.fc2.weight", []int{hidden, inter}, randF32(rng, hidden*inter, 0, 0.3)},
		{pfx + "head.mlp.fc2.bias", []int{hidden}, randF32(rng, hidden, 0, 0.1)},
	}

	dir := t.TempDir()
	writeSynthCheckpoint(t, dir, cfgJSON, ts)
	m, err := LoadSiglip2(dir)
	if err != nil {
		t.Fatalf("LoadSiglip2: %v", err)
	}
	defer m.Close()

	// 2x3 = 6 valid patches, padded to 10 with large garbage values in slots 6..9.
	valid := make([][]float64, 6)
	for i := range valid {
		row := make([]float64, patchDim)
		for j := range row {
			row[j] = rng.NormFloat64()
		}
		valid[i] = row
	}
	unpadded, err := m.Forward(valid, 2, 3, nil)
	if err != nil {
		t.Fatalf("Forward(unpadded): %v", err)
	}
	padded := make([][]float64, 10)
	copy(padded, valid)
	for i := 6; i < 10; i++ {
		junk := make([]float64, patchDim)
		for j := range junk {
			junk[j] = 50.0 * float64(i)
		}
		padded[i] = junk
	}
	// Passing nil mask with len(padded) > 2*3 auto-masks [6:10].
	withPad, err := m.Forward(padded, 2, 3, nil)
	if err != nil {
		t.Fatalf("Forward(padded): %v", err)
	}
	if len(unpadded.PoolerOutput) != hidden || len(withPad.PoolerOutput) != hidden {
		t.Fatalf("expected pooler_output of len %d", hidden)
	}
	if d := maxAbsDiff(unpadded.PoolerOutput, withPad.PoolerOutput); d != 0 {
		t.Fatalf("padded pooler_output differs from unpadded by %.3e (mask not applied in head)", d)
	}
	// Also verify padded tokens DO change pooler_output if mask leaves them unmasked.
	allTrue := make([]bool, 10)
	for i := range allTrue {
		allTrue[i] = true
	}
	unmasked, err := m.Forward(padded, 2, 3, allTrue)
	if err != nil {
		t.Fatalf("Forward(unmasked): %v", err)
	}
	if d := maxAbsDiff(unpadded.PoolerOutput, unmasked.PoolerOutput); math.IsNaN(d) || d < 1e-3 {
		t.Fatalf("unmasked padded tokens changed pooler_output by only %.3e", d)
	}
}
