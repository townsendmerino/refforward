package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

type goinferVisionGoldenCase struct {
	name          string
	goldenRel     string             // relative to goinfer root
	tinyCkptDir   string             // relative to refforward/testdata; empty if goinferCkptDir/realCkptDir or no-ckpt
	goinferCkpt   string             // relative to goinfer root; used when checkpoint lives only in goinfer
	realCkptDir   string             // relative to REFFORWARD_MODELS_DIR; opt-in
	kind          visionKind         // optional explicit -kind (required when no -ckpt)
	gridField     string             // optional -grid-field
	emit          string             // -emit flag
	needsKeyOrder bool               // whether key_order is required to match golden key order
	fieldMaxDiff  map[string]float64 // per-field max abs diff overrides (docs/anchors.md); default 1e-5
}

// TestVisionAgainstGoinferGoldens regenerates every covered goinfer vision
// tower and projector golden from an inputs file derived directly from the
// committed goinfer golden, runs `refforward vision`, and verifies:
//  1. top-level and nested key sets and exact key order match the goinfer golden,
//  2. passthrough values are identical, and
//  3. computed numbers match within the anchor bar (1e-5 and cosine >= 0.99999,
//     with the three documented 2e-5 float32 golden bars from docs/anchors.md).
func TestVisionAgainstGoinferGoldens(t *testing.T) {
	goinferRoot := requireGoinferDir(t)

	cases := []goinferVisionGoldenCase{
		{
			name:        "siglip_vision",
			goldenRel:   "testdata/siglip_vision_golden.json",
			tinyCkptDir: "siglip-tiny",
			emit:        "last_hidden_state_shape=last_hidden_state_shape,last_hidden_state=last_hidden_state",
		},
		{
			name:        "siglip_vision_internal",
			goldenRel:   "internal/vision/testdata/siglip_vision_golden.json",
			goinferCkpt: "internal/vision/testdata/siglip-tiny",
			emit:        "last_hidden_state_shape=last_hidden_state_shape,last_hidden_state=last_hidden_state",
		},
		{
			name:          "siglip2_naflex",
			goldenRel:     "internal/vision/testdata/siglip2_naflex_golden.json",
			tinyCkptDir:   "siglip2-naflex-tiny",
			emit:          "tiles=tiles,batched_max_abs_diff=batched_max_abs_diff,floats=floats",
			needsKeyOrder: true,
		},
		{
			name:          "pixtral_vision",
			goldenRel:     "internal/vision/testdata/pixtral_vision_golden.json",
			tinyCkptDir:   "pixtral-vision-tiny",
			emit:          "grids=grids,stages=stages,alone=alone",
			needsKeyOrder: true,
		},
		{
			name:          "pixtral_projector",
			goldenRel:     "testdata/pixtral_projector_golden.json",
			tinyCkptDir:   "pixtral-projector-tiny",
			emit:          "output=output",
			needsKeyOrder: true,
		},
		{
			name:          "lfm2vl_projector",
			goldenRel:     "testdata/lfm2vl_projector_golden.json",
			kind:          vkindLFM2VLProjector,
			emit:          "tiles=tiles",
			needsKeyOrder: true,
		},
		{
			name:        "qwen25vl_vision",
			goldenRel:   "internal/vision/testdata/qwen25vl_vision_golden.json",
			tinyCkptDir: "qwen25vl-vision-tiny",
			emit:        "vit_hidden_shape=last_hidden_state_shape,vit_hidden=last_hidden_state,image_features_shape=pooler_output_shape,image_features=pooler_output",
		},
		{
			name:        "qwen35vl_vision",
			goldenRel:   "internal/vision/testdata/qwen35vl_vision_golden.json",
			tinyCkptDir: "qwen35vl-vision-tiny",
			emit:        "s1=embeddings,s2=last_hidden_state,s3=pooler_output,interp_indices=interp_indices,interp_weights=interp_weights,pos_ids=pos_ids",
			fieldMaxDiff: map[string]float64{
				"s3": 2e-5, // docs/anchors.md: golden is 1.018e-5 from HF float64
			},
		},
		{
			name:          "qwen3vl_vision_tiny",
			goldenRel:     "internal/vision/testdata/qwen3vl-vision-tiny/golden.json.gz",
			tinyCkptDir:   "qwen3vl-vision-tiny",
			gridField:     "grids",
			emit:          "merged=pooler_output,deepstack=deepstack",
			needsKeyOrder: true,
		},
		{
			name:        "glm_ocr_vision",
			goldenRel:   "internal/vision/testdata/glm_ocr_vision_golden.json",
			tinyCkptDir: "glm-ocr-vision-tiny",
			emit:        "s1=embeddings,s2=post_layernorm,s3=last_hidden_state,s4=pooler_output,pos_ids=pos_ids",
			fieldMaxDiff: map[string]float64{
				"s4": 2e-5, // docs/anchors.md: golden is 1.428e-5 from HF float64
			},
		},
		{
			name:        "gemma4_vision",
			goldenRel:   "testdata/gemma4_vision_golden.json",
			tinyCkptDir: "gemma4-vision-tiny",
			emit:        "pooled_shape=last_hidden_state_shape,pooled=last_hidden_state,projected_shape=projected_shape,projected=projected",
			fieldMaxDiff: map[string]float64{
				"pooled": 2e-5, // docs/anchors.md: golden is 1.139e-5 from HF float64
			},
		},
		{
			name:        "gemma4_vision_real",
			goldenRel:   "testdata/gemma4_vision_real_golden.json.gz",
			realCkptDir: "gemma-4-E2B-unq",
			emit:        "projected_shape=projected_shape,projected=projected",
		},
		{
			name:        "gemma4_vision_real_26b",
			goldenRel:   "testdata/gemma4_vision_real_26b_golden.json.gz",
			realCkptDir: "gemma-4-26b-a4b-it",
			emit:        "projected_shape=projected_shape,projected=projected",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var ckpt string
			switch {
			case tc.realCkptDir != "":
				ckpt = requireModelDir(t, tc.realCkptDir)
			case tc.goinferCkpt != "":
				ckpt = filepath.Join(goinferRoot, filepath.FromSlash(tc.goinferCkpt))
				if _, err := os.Stat(filepath.Join(ckpt, "config.json")); err != nil {
					t.Skipf("goinfer fixture %s not present: %v", ckpt, err)
				}
			case tc.tinyCkptDir != "":
				ckpt = filepath.Join("..", "..", "testdata", tc.tinyCkptDir)
			}

			goldenPath := filepath.Join(goinferRoot, filepath.FromSlash(tc.goldenRel))
			wantTop := readOrderedGolden(t, goldenPath)

			specs, err := parseVisionEmitSpec(tc.emit)
			if err != nil {
				t.Fatal(err)
			}
			inBytes, needsOrder := buildVisionInputsFromGolden(t, wantTop, specs)
			if needsOrder != tc.needsKeyOrder {
				t.Fatalf("needsKeyOrder = %v, table says %v", needsOrder, tc.needsKeyOrder)
			}

			dir := t.TempDir()
			inPath := filepath.Join(dir, "inputs.json")
			outName := "golden.json"
			if strings.HasSuffix(tc.goldenRel, ".gz") {
				outName = "golden.json.gz"
			}
			outPath := filepath.Join(dir, outName)
			if err := os.WriteFile(inPath, inBytes, 0o644); err != nil {
				t.Fatal(err)
			}

			var args []string
			if ckpt != "" {
				args = append(args, "-ckpt", ckpt)
			}
			if tc.kind != "" {
				args = append(args, "-kind", string(tc.kind))
			}
			args = append(args, "-inputs", inPath, "-out", outPath, "-emit", tc.emit)
			if tc.gridField != "" {
				args = append(args, "-grid-field", tc.gridField)
			}

			var stderr bytes.Buffer
			if err := runVision(args, &stderr); err != nil {
				t.Fatalf("runVision: %v\n%s", err, stderr.String())
			}

			gotTop := readOrderedGolden(t, outPath)
			computedQty := make(map[string]visionQuantity, len(specs))
			for _, sp := range specs {
				computedQty[sp.Name] = sp.Quantity
			}
			stats, err := compareVisionGoldens(gotTop, wantTop, computedQty, tc.fieldMaxDiff)
			for _, line := range stats {
				t.Logf("%s: %s", tc.name, line)
			}
			if err != nil {
				t.Fatal(err)
			}
		})
	}
}

// TestVisionGoldenComparatorFailsOnDiff verifies that regenerating a vision
// golden and perturbing a computed output, a key order, or a passthrough field
// is caught as a failure.
func TestVisionGoldenComparatorFailsOnDiff(t *testing.T) {
	t.Parallel()

	goldenPath := filepath.Join("..", "..", "testdata", "siglip_vision_golden.json")
	wantTop := readOrderedGolden(t, goldenPath)
	specs, err := parseVisionEmitSpec("last_hidden_state_shape=last_hidden_state_shape,last_hidden_state=last_hidden_state")
	if err != nil {
		t.Fatal(err)
	}
	inBytes, _ := buildVisionInputsFromGolden(t, wantTop, specs)
	dir := t.TempDir()
	inPath := filepath.Join(dir, "in.json")
	outPath := filepath.Join(dir, "out.json")
	if err := os.WriteFile(inPath, inBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	var stderr bytes.Buffer
	ckpt := filepath.Join("..", "..", "testdata", "siglip-tiny")
	if err := runVision([]string{"-ckpt", ckpt, "-inputs", inPath, "-out", outPath}, &stderr); err != nil {
		t.Fatalf("runVision: %v", err)
	}
	gotTop := readOrderedGolden(t, outPath)
	computedQty := map[string]visionQuantity{
		"last_hidden_state_shape": vqtyLastHiddenStateShape,
		"last_hidden_state":       vqtyLastHiddenState,
	}
	if _, err := compareVisionGoldens(gotTop, wantTop, computedQty, nil); err != nil {
		t.Fatalf("unperturbed output failed comparison: %v", err)
	}

	// 1. Perturb a computed output value beyond 1e-5.
	badVal := append(orderedObject(nil), gotTop...)
	rawLHS, _ := badVal.get("last_hidden_state")
	var vals []float64
	if err := json.Unmarshal(rawLHS, &vals); err != nil {
		t.Fatal(err)
	}
	vals[0] += 1e-3
	mutRaw, _ := json.Marshal(vals)
	badVal.set("last_hidden_state", mutRaw)
	if _, err := compareVisionGoldens(badVal, wantTop, computedQty, nil); err == nil || !strings.Contains(err.Error(), "max_abs_diff") {
		t.Fatalf("perturbed output: err = %v, want max_abs_diff failure", err)
	}

	// 2. Swap two top-level keys to perturb key order.
	badOrder := append(orderedObject(nil), gotTop...)
	badOrder[0], badOrder[1] = badOrder[1], badOrder[0]
	if _, err := compareVisionGoldens(badOrder, wantTop, computedQty, nil); err == nil || !strings.Contains(err.Error(), "keys =") {
		t.Fatalf("perturbed key order: err = %v, want key order failure", err)
	}

	// 3. Perturb a passthrough metadata field.
	badMeta := append(orderedObject(nil), gotTop...)
	badMeta.set("note", json.RawMessage(`"tampered"`))
	if _, err := compareVisionGoldens(badMeta, wantTop, computedQty, nil); err == nil || !strings.Contains(err.Error(), "passthrough") {
		t.Fatalf("perturbed passthrough: err = %v, want passthrough mismatch", err)
	}
}

func readOrderedGolden(t *testing.T, path string) orderedObject {
	t.Helper()
	var raw []byte
	if strings.HasSuffix(path, ".gz") {
		raw = readGzip(t, path)
	} else {
		var err error
		raw, err = os.ReadFile(path)
		if err != nil {
			t.Fatalf("read %s: %v", path, err)
		}
	}
	var obj orderedObject
	if err := json.Unmarshal(raw, &obj); err != nil {
		t.Fatalf("parse %s: %v", path, err)
	}
	return obj
}

func buildVisionInputsFromGolden(t *testing.T, wantTop orderedObject, specs []visionEmitSpec) ([]byte, bool) {
	t.Helper()
	computedQty := make(map[string]visionQuantity, len(specs))
	emitNames := make([]string, len(specs))
	for i, sp := range specs {
		computedQty[sp.Name] = sp.Quantity
		emitNames[i] = sp.Name
	}

	var meta orderedObject
	for _, f := range wantTop {
		if _, isComputed := computedQty[f.Key]; !isComputed {
			meta = append(meta, f)
		}
	}
	metaRaw, err := json.Marshal(meta)
	if err != nil {
		t.Fatal(err)
	}
	inTop := orderedObject{{Key: "meta", Raw: metaRaw}}

	for _, sp := range specs {
		switch sp.Quantity {
		case vqtyTiles:
			raw, ok := wantTop.get(sp.Name)
			if !ok {
				t.Fatalf("golden missing %q", sp.Name)
			}
			trimmed := bytes.TrimSpace(raw)
			if len(trimmed) > 0 && trimmed[0] == '{' {
				// SigLIP2 tiles: ordered object of tiles; strip "stages" from each tile.
				var tiles orderedObject
				if err := json.Unmarshal(raw, &tiles); err != nil {
					t.Fatalf("parse tiles object: %v", err)
				}
				stripped := make(orderedObject, 0, len(tiles))
				for _, tf := range tiles {
					var tobj orderedObject
					if err := json.Unmarshal(tf.Raw, &tobj); err != nil {
						t.Fatalf("parse tile %s: %v", tf.Key, err)
					}
					var keep orderedObject
					for _, kf := range tobj {
						if kf.Key != "stages" {
							keep = append(keep, kf)
						}
					}
					keepRaw, _ := json.Marshal(keep)
					stripped = append(stripped, jsonField{Key: tf.Key, Raw: keepRaw})
				}
				tilesRaw, _ := json.Marshal(stripped)
				inTop = append(inTop, jsonField{Key: "tiles", Raw: tilesRaw})
			} else {
				// LFM2-VL projector tiles: array of tiles; strip "output" from each tile.
				var tiles []orderedObject
				if err := json.Unmarshal(raw, &tiles); err != nil {
					t.Fatalf("parse tiles array: %v", err)
				}
				stripped := make([]orderedObject, 0, len(tiles))
				for i, tobj := range tiles {
					var keep orderedObject
					for _, kf := range tobj {
						if kf.Key != "output" {
							keep = append(keep, kf)
						}
					}
					if len(keep) == len(tobj) {
						t.Fatalf("tiles[%d] had no output field to strip", i)
					}
					stripped = append(stripped, keep)
				}
				tilesRaw, _ := json.Marshal(stripped)
				inTop = append(inTop, jsonField{Key: "tiles", Raw: tilesRaw})
			}
		case vqtyFloats:
			raw, ok := wantTop.get(sp.Name)
			if !ok {
				t.Fatalf("golden missing %q", sp.Name)
			}
			var entries []orderedObject
			if err := json.Unmarshal(raw, &entries); err != nil {
				t.Fatalf("parse floats array: %v", err)
			}
			stripped := make([]orderedObject, 0, len(entries))
			for _, e := range entries {
				var keep orderedObject
				for _, kf := range e {
					if kf.Key != "out" {
						keep = append(keep, kf)
					}
				}
				stripped = append(stripped, keep)
			}
			fRaw, _ := json.Marshal(stripped)
			inTop = append(inTop, jsonField{Key: "floats", Raw: fRaw})
		}
	}

	defaultOrder := append(meta.keys(), emitNames...)
	needsOrder := !slices.Equal(defaultOrder, wantTop.keys())
	if needsOrder {
		orderRaw, _ := json.Marshal(wantTop.keys())
		inTop = append(inTop, jsonField{Key: "key_order", Raw: orderRaw})
	}
	inBytes, err := json.Marshal(inTop)
	if err != nil {
		t.Fatal(err)
	}
	return inBytes, needsOrder
}

func compareVisionGoldens(gotTop, wantTop orderedObject, computedQty map[string]visionQuantity, fieldMaxDiff map[string]float64) ([]string, error) {
	const (
		defaultMaxDiff = 1e-5
		minCos         = 0.99999
	)
	if !slices.Equal(gotTop.keys(), wantTop.keys()) {
		return nil, fmt.Errorf("keys = %v, want %v", gotTop.keys(), wantTop.keys())
	}

	var logs []string
	maxDiffFor := func(name string) float64 {
		if d, ok := fieldMaxDiff[name]; ok {
			return d
		}
		return defaultMaxDiff
	}

	checkVec := func(label string, g, w []float64, bar float64) error {
		if len(g) != len(w) {
			return fmt.Errorf("%s len = %d, want %d", label, len(g), len(w))
		}
		d := maxAbs(g, w)
		c := cosineSim(g, w)
		logs = append(logs, fmt.Sprintf("%s cos=%.10f max_abs_diff=%.3e", label, c, d))
		if d > bar {
			return fmt.Errorf("%s max_abs_diff = %.3e > %.1e (cos=%.10f)", label, d, bar, c)
		}
		if c < minCos {
			return fmt.Errorf("%s cosine = %.10f < %.5f", label, c, minCos)
		}
		return nil
	}

	for _, wf := range wantTop {
		gr, _ := gotTop.get(wf.Key)
		qty, isComputed := computedQty[wf.Key]
		if !isComputed {
			if !jsonRawDeepEqual(gr, wf.Raw) {
				return logs, fmt.Errorf("passthrough %q mismatch", wf.Key)
			}
			continue
		}
		bar := maxDiffFor(wf.Key)

		switch qty {
		case vqtyLastHiddenStateShape, vqtyPoolerOutputShape, vqtyProjectedShape, vqtyInterpIndices, vqtyPosIDs:
			var g, w []int
			if err := json.Unmarshal(gr, &g); err != nil {
				return logs, fmt.Errorf("%s got: %w", wf.Key, err)
			}
			if err := json.Unmarshal(wf.Raw, &w); err != nil {
				return logs, fmt.Errorf("%s want: %w", wf.Key, err)
			}
			if !slices.Equal(g, w) {
				return logs, fmt.Errorf("%s = %v, want %v", wf.Key, g, w)
			}
		case vqtyGrids:
			var g, w [][2]int
			if err := json.Unmarshal(gr, &g); err != nil {
				return logs, fmt.Errorf("%s got: %w", wf.Key, err)
			}
			if err := json.Unmarshal(wf.Raw, &w); err != nil {
				return logs, fmt.Errorf("%s want: %w", wf.Key, err)
			}
			if !slices.Equal(g, w) {
				return logs, fmt.Errorf("%s = %v, want %v", wf.Key, g, w)
			}
		case vqtyEmbeddings, vqtyPostLayerNorm, vqtyLastHiddenState, vqtyPoolerOutput, vqtyProjected, vqtyOutput, vqtyInterpWeights:
			var g, w []float64
			if err := json.Unmarshal(gr, &g); err != nil {
				return logs, fmt.Errorf("%s got: %w", wf.Key, err)
			}
			if err := json.Unmarshal(wf.Raw, &w); err != nil {
				return logs, fmt.Errorf("%s want: %w", wf.Key, err)
			}
			if err := checkVec(wf.Key, g, w, bar); err != nil {
				return logs, err
			}
		case vqtyDeepstack, vqtyAlone:
			var g, w [][]float64
			if err := json.Unmarshal(gr, &g); err != nil {
				return logs, fmt.Errorf("%s got: %w", wf.Key, err)
			}
			if err := json.Unmarshal(wf.Raw, &w); err != nil {
				return logs, fmt.Errorf("%s want: %w", wf.Key, err)
			}
			if len(g) != len(w) {
				return logs, fmt.Errorf("%s count = %d, want %d", wf.Key, len(g), len(w))
			}
			for i := range w {
				if err := checkVec(fmt.Sprintf("%s[%d]", wf.Key, i), g[i], w[i], bar); err != nil {
					return logs, err
				}
			}
		case vqtyStages:
			var gObj, wObj orderedObject
			if err := json.Unmarshal(gr, &gObj); err != nil {
				return logs, fmt.Errorf("%s got: %w", wf.Key, err)
			}
			if err := json.Unmarshal(wf.Raw, &wObj); err != nil {
				return logs, fmt.Errorf("%s want: %w", wf.Key, err)
			}
			if !slices.Equal(gObj.keys(), wObj.keys()) {
				return logs, fmt.Errorf("%s keys = %v, want %v", wf.Key, gObj.keys(), wObj.keys())
			}
			for i := range wObj {
				var g, w []float64
				if err := json.Unmarshal(gObj[i].Raw, &g); err != nil {
					return logs, fmt.Errorf("%s.%s got: %w", wf.Key, wObj[i].Key, err)
				}
				if err := json.Unmarshal(wObj[i].Raw, &w); err != nil {
					return logs, fmt.Errorf("%s.%s want: %w", wf.Key, wObj[i].Key, err)
				}
				if err := checkVec(wf.Key+"."+wObj[i].Key, g, w, bar); err != nil {
					return logs, err
				}
			}
		case vqtyBatchedMaxAbsDiff:
			var g, w float64
			if err := json.Unmarshal(gr, &g); err != nil {
				return logs, fmt.Errorf("%s got: %w", wf.Key, err)
			}
			if err := json.Unmarshal(wf.Raw, &w); err != nil {
				return logs, fmt.Errorf("%s want: %w", wf.Key, err)
			}
			d := math.Abs(g - w)
			logs = append(logs, fmt.Sprintf("%s got=%.3e want=%.3e diff=%.3e", wf.Key, g, w, d))
			if d > bar {
				return logs, fmt.Errorf("%s diff = %.3e > %.1e (got=%.3e want=%.3e)", wf.Key, d, bar, g, w)
			}
		case vqtyTiles:
			trimmed := bytes.TrimSpace(wf.Raw)
			if len(trimmed) > 0 && trimmed[0] == '{' {
				var gTiles, wTiles orderedObject
				if err := json.Unmarshal(gr, &gTiles); err != nil {
					return logs, fmt.Errorf("%s got: %w", wf.Key, err)
				}
				if err := json.Unmarshal(wf.Raw, &wTiles); err != nil {
					return logs, fmt.Errorf("%s want: %w", wf.Key, err)
				}
				if !slices.Equal(gTiles.keys(), wTiles.keys()) {
					return logs, fmt.Errorf("%s keys = %v, want %v", wf.Key, gTiles.keys(), wTiles.keys())
				}
				for i := range wTiles {
					tName := wTiles[i].Key
					var gTile, wTile orderedObject
					if err := json.Unmarshal(gTiles[i].Raw, &gTile); err != nil {
						return logs, fmt.Errorf("tiles.%s got: %w", tName, err)
					}
					if err := json.Unmarshal(wTiles[i].Raw, &wTile); err != nil {
						return logs, fmt.Errorf("tiles.%s want: %w", tName, err)
					}
					if !slices.Equal(gTile.keys(), wTile.keys()) {
						return logs, fmt.Errorf("tiles.%s keys = %v, want %v", tName, gTile.keys(), wTile.keys())
					}
					for j := range wTile {
						k := wTile[j].Key
						if k != "stages" {
							if !jsonRawDeepEqual(gTile[j].Raw, wTile[j].Raw) {
								return logs, fmt.Errorf("tiles.%s.%s passthrough mismatch", tName, k)
							}
							continue
						}
						var gSt, wSt orderedObject
						if err := json.Unmarshal(gTile[j].Raw, &gSt); err != nil {
							return logs, fmt.Errorf("tiles.%s.stages got: %w", tName, err)
						}
						if err := json.Unmarshal(wTile[j].Raw, &wSt); err != nil {
							return logs, fmt.Errorf("tiles.%s.stages want: %w", tName, err)
						}
						if !slices.Equal(gSt.keys(), wSt.keys()) {
							return logs, fmt.Errorf("tiles.%s.stages keys = %v, want %v", tName, gSt.keys(), wSt.keys())
						}
						for s := range wSt {
							var g, w []float64
							if err := json.Unmarshal(gSt[s].Raw, &g); err != nil {
								return logs, fmt.Errorf("tiles.%s.stages.%s got: %w", tName, wSt[s].Key, err)
							}
							if err := json.Unmarshal(wSt[s].Raw, &w); err != nil {
								return logs, fmt.Errorf("tiles.%s.stages.%s want: %w", tName, wSt[s].Key, err)
							}
							if err := checkVec(fmt.Sprintf("tiles.%s.%s", tName, wSt[s].Key), g, w, bar); err != nil {
								return logs, err
							}
						}
					}
				}
			} else {
				var gTiles, wTiles []orderedObject
				if err := json.Unmarshal(gr, &gTiles); err != nil {
					return logs, fmt.Errorf("%s got: %w", wf.Key, err)
				}
				if err := json.Unmarshal(wf.Raw, &wTiles); err != nil {
					return logs, fmt.Errorf("%s want: %w", wf.Key, err)
				}
				if len(gTiles) != len(wTiles) {
					return logs, fmt.Errorf("%s len = %d, want %d", wf.Key, len(gTiles), len(wTiles))
				}
				for i := range wTiles {
					if !slices.Equal(gTiles[i].keys(), wTiles[i].keys()) {
						return logs, fmt.Errorf("tiles[%d] keys = %v, want %v", i, gTiles[i].keys(), wTiles[i].keys())
					}
					for j := range wTiles[i] {
						k := wTiles[i][j].Key
						if k != "output" {
							if !jsonRawDeepEqual(gTiles[i][j].Raw, wTiles[i][j].Raw) {
								return logs, fmt.Errorf("tiles[%d].%s passthrough mismatch", i, k)
							}
							continue
						}
						var g, w []float64
						if err := json.Unmarshal(gTiles[i][j].Raw, &g); err != nil {
							return logs, fmt.Errorf("tiles[%d].output got: %w", i, err)
						}
						if err := json.Unmarshal(wTiles[i][j].Raw, &w); err != nil {
							return logs, fmt.Errorf("tiles[%d].output want: %w", i, err)
						}
						if err := checkVec(fmt.Sprintf("tiles[%d].output", i), g, w, bar); err != nil {
							return logs, err
						}
					}
				}
			}
		case vqtyFloats:
			var gList, wList []orderedObject
			if err := json.Unmarshal(gr, &gList); err != nil {
				return logs, fmt.Errorf("%s got: %w", wf.Key, err)
			}
			if err := json.Unmarshal(wf.Raw, &wList); err != nil {
				return logs, fmt.Errorf("%s want: %w", wf.Key, err)
			}
			if len(gList) != len(wList) {
				return logs, fmt.Errorf("%s len = %d, want %d", wf.Key, len(gList), len(wList))
			}
			for i := range wList {
				if !slices.Equal(gList[i].keys(), wList[i].keys()) {
					return logs, fmt.Errorf("floats[%d] keys = %v, want %v", i, gList[i].keys(), wList[i].keys())
				}
				for j := range wList[i] {
					k := wList[i][j].Key
					if k != "out" {
						if !jsonRawDeepEqual(gList[i][j].Raw, wList[i][j].Raw) {
							return logs, fmt.Errorf("floats[%d].%s passthrough mismatch", i, k)
						}
						continue
					}
					var g, w []float64
					if err := json.Unmarshal(gList[i][j].Raw, &g); err != nil {
						return logs, fmt.Errorf("floats[%d].out got: %w", i, err)
					}
					if err := json.Unmarshal(wList[i][j].Raw, &w); err != nil {
						return logs, fmt.Errorf("floats[%d].out want: %w", i, err)
					}
					if err := checkVec(fmt.Sprintf("floats[%d].out", i), g, w, bar); err != nil {
						return logs, err
					}
				}
			}
		}
	}
	return logs, nil
}

func jsonRawDeepEqual(a, b json.RawMessage) bool {
	var av, bv any
	decA := json.NewDecoder(bytes.NewReader(a))
	decA.UseNumber()
	decB := json.NewDecoder(bytes.NewReader(b))
	decB.UseNumber()
	if err := decA.Decode(&av); err != nil {
		return false
	}
	if err := decB.Decode(&bv); err != nil {
		return false
	}
	ab, errA := json.Marshal(av)
	bb, errB := json.Marshal(bv)
	if errA != nil || errB != nil {
		return false
	}
	return bytes.Equal(ab, bb)
}
