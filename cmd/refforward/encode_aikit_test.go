package main

import (
	"bytes"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// requireModelDir returns the checkpoint directory under REFFORWARD_MODELS_DIR,
// skipping the test if REFFORWARD_MODELS_DIR is unset or the checkpoint download
// is missing or incomplete (e.g. .part files or missing shards).
func requireModelDir(t *testing.T, subdir string) string {
	t.Helper()
	root := os.Getenv("REFFORWARD_MODELS_DIR")
	if root == "" {
		t.Skipf("REFFORWARD_MODELS_DIR is not set; skipping opt-in encode test for %q", subdir)
	}
	dir := filepath.Join(root, subdir)
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Skipf("checkpoint directory %s not found: %v", dir, err)
	}
	for _, ent := range entries {
		if filepath.Ext(ent.Name()) == ".part" {
			t.Skipf("checkpoint directory %s download incomplete (found %s)", dir, ent.Name())
		}
	}
	if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil {
		t.Skipf("checkpoint directory %s missing config.json: %v", dir, err)
	}
	indexPath := filepath.Join(dir, "model.safetensors.index.json")
	if rawIdx, err := os.ReadFile(indexPath); err == nil {
		var idx struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if err := json.Unmarshal(rawIdx, &idx); err != nil {
			t.Fatalf("parse %s: %v", indexPath, err)
		}
		for _, shard := range idx.WeightMap {
			if _, err := os.Stat(filepath.Join(dir, shard)); err != nil {
				t.Skipf("checkpoint directory %s missing shard %s: %v", dir, shard, err)
			}
		}
		return dir
	}
	if _, err := os.Stat(filepath.Join(dir, "model.safetensors")); err != nil {
		t.Skipf("checkpoint directory %s missing model.safetensors: %v", dir, err)
	}
	return dir
}

// TestEncodeMiniLMAgainstAikitGolden runs the legacy no-meta MiniLM path end to
// end on all-MiniLM-L6-v2 and checks hidden states and embeddings against
// aikit's committed golden.
func TestEncodeMiniLMAgainstAikitGolden(t *testing.T) {
	ckpt := requireModelDir(t, "all-minilm-l6-v2")
	raw, err := os.ReadFile(filepath.Join("..", "..", "testdata", "aikit", "minilm_golden.json"))
	if err != nil {
		t.Fatal(err)
	}
	var want EncodeGolden
	if err := json.Unmarshal(raw, &want); err != nil {
		t.Fatal(err)
	}
	var in EncodeInputs
	in.Model = want.Model
	for _, c := range want.Cases {
		in.Cases = append(in.Cases, struct {
			Text     string `json:"text"`
			InputIDs []int  `json:"input_ids"`
		}{c.Text, c.InputIDs})
	}
	dir := t.TempDir()
	inPath, outPath := filepath.Join(dir, "in.json"), filepath.Join(dir, "out.json")
	inRaw, _ := json.Marshal(in)
	if err := os.WriteFile(inPath, inRaw, 0o644); err != nil {
		t.Fatal(err)
	}
	var stderr bytes.Buffer
	if err := runEncode([]string{"-ckpt", ckpt, "-inputs", inPath, "-out", outPath}, &stderr); err != nil {
		t.Fatalf("runEncode: %v\n%s", err, stderr.String())
	}
	outRaw, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatal(err)
	}
	var got EncodeGolden
	if err := json.Unmarshal(outRaw, &got); err != nil {
		t.Fatal(err)
	}
	if got.Hidden != want.Hidden || len(got.Cases) != len(want.Cases) {
		t.Fatalf("hidden=%d cases=%d, want hidden=%d cases=%d", got.Hidden, len(got.Cases), want.Hidden, len(want.Cases))
	}
	// aikit's golden is float32 rounded to six decimals, so 1e-5 is the bar the C4a anchor uses.
	const maxDiff = 1e-5
	for i := range want.Cases {
		g, w := got.Cases[i], want.Cases[i]
		if g.L != w.L || len(g.Hidden) != len(w.Hidden) || len(g.Embedding) != len(w.Embedding) {
			t.Fatalf("case %d (%q): shapes L=%d/%d hidden=%d/%d emb=%d/%d", i, w.Text, g.L, w.L,
				len(g.Hidden), len(w.Hidden), len(g.Embedding), len(w.Embedding))
		}
		if d := maxAbs(g.Hidden, w.Hidden); d > maxDiff {
			t.Errorf("case %d (%q): hidden max abs diff %.3e > %.0e", i, w.Text, d, maxDiff)
		}
		if d := maxAbs(g.Embedding, w.Embedding); d > maxDiff {
			t.Errorf("case %d (%q): embedding max abs diff %.3e > %.0e", i, w.Text, d, maxDiff)
		}
	}
}

type aikitGoldenCase struct {
	name          string
	ckptDir       string
	goldenFile    string
	idsField      string // empty means default ("input_ids")
	emit          string
	hiddenMaxDiff float64
	embedMaxDiff  float64
	normMaxDiff   float64
	scoreMaxDiff  float64
	spladeMaxDiff float64
}

// TestEncodeAgainstAikitGoldens regenerates every in-scope aikit encoder golden
// from an inputs file derived directly from that golden (meta = top-level keys
// except cases; case = input fields minus emitted computed keys) and checks:
//  1. top-level and per-case key sets and key orders match the golden exactly,
//  2. passthrough values match identically, and
//  3. computed numbers match within the forward anchor tolerances.
func TestEncodeAgainstAikitGoldens(t *testing.T) {
	cases := []aikitGoldenCase{
		{
			name:          "minilm",
			ckptDir:       "all-minilm-l6-v2",
			goldenFile:    "minilm_golden.json",
			emit:          "L=len,hidden=hidden,embedding=pooled",
			hiddenMaxDiff: 1e-5,
			embedMaxDiff:  1e-5,
		},
		{
			name:          "bge",
			ckptDir:       "bge-small-en-v1.5",
			goldenFile:    "bge_golden.json",
			emit:          "L=len,hidden=hidden,embedding=pooled",
			hiddenMaxDiff: 1e-5,
			embedMaxDiff:  1e-5,
		},
		{
			name:          "e5",
			ckptDir:       "multilingual-e5-base",
			goldenFile:    "e5_golden.json",
			emit:          "L=len,hidden=hidden,embedding=pooled",
			hiddenMaxDiff: 2e-5,
			embedMaxDiff:  1e-5,
		},
		{
			name:          "xlmr",
			ckptDir:       "xlm-roberta-base",
			goldenFile:    "xlmr_golden.json",
			emit:          "L=len,hidden=hidden",
			hiddenMaxDiff: 2e-5,
		},
		{
			name:          "granite",
			ckptDir:       "granite-embedding-125m-english",
			goldenFile:    "granite_golden.json",
			emit:          "L=len,hidden=hidden,embedding=pooled",
			hiddenMaxDiff: 1e-5,
			embedMaxDiff:  1e-5,
		},
		{
			name:          "nomic_embed",
			ckptDir:       "nomic-embed-text-v1.5",
			goldenFile:    "nomic_embed_golden.json",
			emit:          "L=len,hidden=hidden,embedding=pooled_l2",
			hiddenMaxDiff: 5e-5,
			embedMaxDiff:  1e-5,
		},
		{
			name:          "gte",
			ckptDir:       "snowflake-arctic-embed-m-v2.0",
			goldenFile:    "gte_golden.json",
			emit:          "L=len,hidden=hidden,embedding=pooled",
			hiddenMaxDiff: 1e-5,
			embedMaxDiff:  1e-5,
		},
		{
			name:          "nomic_moe",
			ckptDir:       "nomic-embed-text-v2-moe",
			goldenFile:    "nomic_moe_golden.json",
			emit:          "L=len,hidden=hidden,embedding=pooled",
			hiddenMaxDiff: 2e-5,
			embedMaxDiff:  1e-5,
		},
		{
			name:          "bge_large",
			ckptDir:       "bge-large-en-v1.5",
			goldenFile:    "bge_large_golden.json",
			emit:          "L=len,hidden=hidden,embedding=pooled_l2",
			hiddenMaxDiff: 2e-5,
			embedMaxDiff:  1e-5,
		},
		{
			name:          "mxbai",
			ckptDir:       "mxbai-embed-large-v1",
			goldenFile:    "mxbai_golden.json",
			emit:          "L=len,hidden=hidden,embedding=pooled_l2",
			hiddenMaxDiff: 3e-5,
			embedMaxDiff:  1e-5,
		},
		{
			name:          "arctic",
			ckptDir:       "snowflake-arctic-embed-m",
			goldenFile:    "arctic_golden.json",
			emit:          "L=len,hidden=hidden,embedding=pooled_l2",
			hiddenMaxDiff: 1e-5,
			embedMaxDiff:  1e-5,
		},
		{
			name:          "paraphrase_ml",
			ckptDir:       "paraphrase-multilingual-minilm-l12-v2",
			goldenFile:    "paraphrase_ml_golden.json",
			emit:          "L=len,hidden=hidden,embedding=pooled_l2",
			hiddenMaxDiff: 1e-5,
			embedMaxDiff:  1e-5,
		},
		{
			name:          "bge_m3",
			ckptDir:       "bge-m3",
			goldenFile:    "bge_m3_golden.json",
			emit:          "L=len,hidden=hidden,embedding=pooled_l2",
			hiddenMaxDiff: 2e-5,
			embedMaxDiff:  1e-5,
		},
		{
			name:         "crossencoder",
			ckptDir:      "ms-marco-minilm-l6-v2",
			goldenFile:   "crossencoder_golden.json",
			emit:         "score=score",
			scoreMaxDiff: 1e-5,
		},
		{
			name:          "splade",
			ckptDir:       "splade-cocondenser-ensembledistil",
			goldenFile:    "splade_golden.json",
			emit:          "terms=splade_terms,weights=splade_weights",
			spladeMaxDiff: 1e-5,
		},
		{
			name:         "coderankembed",
			ckptDir:      "coderankembed-3c4b608",
			goldenFile:   "encoder_golden.json",
			idsField:     "token_ids",
			emit:         "embedding=cls_raw,embedding_l2=cls_norm",
			embedMaxDiff: 4e-5,
			normMaxDiff:  1e-5,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ckpt := requireModelDir(t, tc.ckptDir)

			goldenRaw, err := os.ReadFile(filepath.Join("..", "..", "testdata", "aikit", tc.goldenFile))
			if err != nil {
				t.Fatalf("read %s: %v", tc.goldenFile, err)
			}
			var wantTop orderedObject
			if err := json.Unmarshal(goldenRaw, &wantTop); err != nil {
				t.Fatalf("parse %s: %v", tc.goldenFile, err)
			}
			wantCasesRaw, ok := wantTop.get("cases")
			if !ok {
				t.Fatalf("%s: missing cases", tc.goldenFile)
			}
			var wantCases []orderedObject
			if err := json.Unmarshal(wantCasesRaw, &wantCases); err != nil {
				t.Fatalf("%s cases: %v", tc.goldenFile, err)
			}

			specs, err := parseEmitSpec(tc.emit)
			if err != nil {
				t.Fatal(err)
			}
			computedQty := make(map[string]emitQuantity, len(specs))
			for _, sp := range specs {
				computedQty[sp.Name] = sp.Quantity
			}

			// Build inputs object from golden: meta = top-level minus cases;
			// each case = fields minus computed keys.
			var meta orderedObject
			for _, f := range wantTop {
				if f.Key != "cases" {
					meta = append(meta, f)
				}
			}
			inCases := make([]orderedObject, len(wantCases))
			for i, wc := range wantCases {
				var ic orderedObject
				for _, f := range wc {
					if _, isComputed := computedQty[f.Key]; !isComputed {
						ic = append(ic, f)
					}
				}
				inCases[i] = ic
			}
			metaRaw, err := json.Marshal(meta)
			if err != nil {
				t.Fatal(err)
			}
			inCasesRaw, err := json.Marshal(inCases)
			if err != nil {
				t.Fatal(err)
			}
			inTop := orderedObject{{Key: "meta", Raw: metaRaw}}
			if tc.idsField != "" {
				idfRaw, _ := json.Marshal(tc.idsField)
				inTop = append(inTop, jsonField{Key: "ids_field", Raw: idfRaw})
			}
			inTop = append(inTop, jsonField{Key: "cases", Raw: inCasesRaw})
			inBytes, err := json.Marshal(inTop)
			if err != nil {
				t.Fatal(err)
			}

			dir := t.TempDir()
			inPath := filepath.Join(dir, "inputs.json")
			outPath := filepath.Join(dir, "golden.json")
			if err := os.WriteFile(inPath, inBytes, 0o644); err != nil {
				t.Fatal(err)
			}

			var stderr bytes.Buffer
			if err := runEncode([]string{"-ckpt", ckpt, "-inputs", inPath, "-out", outPath, "-emit", tc.emit}, &stderr); err != nil {
				t.Fatalf("runEncode: %v\n%s", err, stderr.String())
			}

			outRaw, err := os.ReadFile(outPath)
			if err != nil {
				t.Fatal(err)
			}
			var gotTop orderedObject
			if err := json.Unmarshal(outRaw, &gotTop); err != nil {
				t.Fatalf("parse output: %v", err)
			}

			// (a) Top-level key set & order.
			if !slices.Equal(gotTop.keys(), wantTop.keys()) {
				t.Fatalf("top-level keys = %v, want %v", gotTop.keys(), wantTop.keys())
			}
			// (c) Top-level passthrough values.
			for _, wf := range wantTop {
				if wf.Key == "cases" {
					continue
				}
				gr, _ := gotTop.get(wf.Key)
				if !jsonValuesEqual(t, gr, wf.Raw) {
					t.Errorf("top-level %q mismatch:\ngot:  %s\nwant: %s", wf.Key, string(gr), string(wf.Raw))
				}
			}

			gotCasesRaw, _ := gotTop.get("cases")
			var gotCases []orderedObject
			if err := json.Unmarshal(gotCasesRaw, &gotCases); err != nil {
				t.Fatalf("parse output cases: %v", err)
			}
			if len(gotCases) != len(wantCases) {
				t.Fatalf("len(cases) = %d, want %d", len(gotCases), len(wantCases))
			}

			const minCos = 0.99999
			var worstHidDiff, worstEmbDiff, worstNormDiff, worstScoreDiff, worstSpladeDiff float64
			for i := range wantCases {
				gc, wc := gotCases[i], wantCases[i]
				// (a) Per-case key set & order.
				if !slices.Equal(gc.keys(), wc.keys()) {
					t.Fatalf("case[%d] keys = %v, want %v", i, gc.keys(), wc.keys())
				}
				for _, wf := range wc {
					gr, _ := gc.get(wf.Key)
					qty, isComputed := computedQty[wf.Key]
					if !isComputed {
						// (c) Per-case passthrough values.
						if !jsonValuesEqual(t, gr, wf.Raw) {
							t.Errorf("case[%d] passthrough %q mismatch:\ngot:  %s\nwant: %s", i, wf.Key, string(gr), string(wf.Raw))
						}
						continue
					}
					// (b) Computed numeric bars.
					switch qty {
					case qtyLen:
						var g, w int
						if err := json.Unmarshal(gr, &g); err != nil {
							t.Fatalf("case[%d].%s: %v", i, wf.Key, err)
						}
						if err := json.Unmarshal(wf.Raw, &w); err != nil {
							t.Fatalf("case[%d].%s want: %v", i, wf.Key, err)
						}
						if g != w {
							t.Errorf("case[%d].%s = %d, want %d", i, wf.Key, g, w)
						}
					case qtyHidden:
						var g, w []float64
						if err := json.Unmarshal(gr, &g); err != nil {
							t.Fatalf("case[%d].%s: %v", i, wf.Key, err)
						}
						if err := json.Unmarshal(wf.Raw, &w); err != nil {
							t.Fatalf("case[%d].%s want: %v", i, wf.Key, err)
						}
						if len(g) != len(w) {
							t.Fatalf("case[%d].%s len = %d, want %d", i, wf.Key, len(g), len(w))
						}
						d := maxAbs(g, w)
						c := cosineSim(g, w)
						worstHidDiff = max(worstHidDiff, d)
						if d > tc.hiddenMaxDiff {
							t.Errorf("case[%d].%s max_abs_diff = %.3e > %.1e (cos=%.10f)", i, wf.Key, d, tc.hiddenMaxDiff, c)
						}
						if c < minCos {
							t.Errorf("case[%d].%s cosine = %.10f < %.5f", i, wf.Key, c, minCos)
						}
					case qtyPooled, qtyPooledRaw, qtyPooledL2, qtyCLSRaw, qtyCLSL2, qtyMeanRaw, qtyMeanL2:
						var g, w []float64
						if err := json.Unmarshal(gr, &g); err != nil {
							t.Fatalf("case[%d].%s: %v", i, wf.Key, err)
						}
						if err := json.Unmarshal(wf.Raw, &w); err != nil {
							t.Fatalf("case[%d].%s want: %v", i, wf.Key, err)
						}
						if len(g) != len(w) {
							t.Fatalf("case[%d].%s len = %d, want %d", i, wf.Key, len(g), len(w))
						}
						d := maxAbs(g, w)
						c := cosineSim(g, w)
						worstEmbDiff = max(worstEmbDiff, d)
						if d > tc.embedMaxDiff {
							t.Errorf("case[%d].%s max_abs_diff = %.3e > %.1e (cos=%.10f)", i, wf.Key, d, tc.embedMaxDiff, c)
						}
						if c < minCos {
							t.Errorf("case[%d].%s cosine = %.10f < %.5f", i, wf.Key, c, minCos)
						}
					case qtyPooledNorm, qtyCLSNorm, qtyMeanNorm:
						var g, w float64
						if err := json.Unmarshal(gr, &g); err != nil {
							t.Fatalf("case[%d].%s: %v", i, wf.Key, err)
						}
						if err := json.Unmarshal(wf.Raw, &w); err != nil {
							t.Fatalf("case[%d].%s want: %v", i, wf.Key, err)
						}
						d := math.Abs(g - w)
						worstNormDiff = max(worstNormDiff, d)
						if d > tc.normMaxDiff {
							t.Errorf("case[%d].%s diff = %.3e > %.1e (got=%.8f want=%.8f)", i, wf.Key, d, tc.normMaxDiff, g, w)
						}
					case qtyScore:
						var g, w []float64
						if err := json.Unmarshal(gr, &g); err != nil {
							t.Fatalf("case[%d].%s: %v", i, wf.Key, err)
						}
						if err := json.Unmarshal(wf.Raw, &w); err != nil {
							t.Fatalf("case[%d].%s want: %v", i, wf.Key, err)
						}
						if len(g) != len(w) {
							t.Fatalf("case[%d].%s len = %d, want %d", i, wf.Key, len(g), len(w))
						}
						d := maxAbs(g, w)
						worstScoreDiff = max(worstScoreDiff, d)
						if d > tc.scoreMaxDiff {
							t.Errorf("case[%d].%s max_abs_diff = %.3e > %.1e", i, wf.Key, d, tc.scoreMaxDiff)
						}
					case qtySPLADETerms:
						var g, w []int
						if err := json.Unmarshal(gr, &g); err != nil {
							t.Fatalf("case[%d].%s: %v", i, wf.Key, err)
						}
						if err := json.Unmarshal(wf.Raw, &w); err != nil {
							t.Fatalf("case[%d].%s want: %v", i, wf.Key, err)
						}
						if !slices.Equal(g, w) {
							t.Errorf("case[%d].%s mismatch: got %v, want %v", i, wf.Key, g, w)
						}
					case qtySPLADEWeights:
						var g, w []float64
						if err := json.Unmarshal(gr, &g); err != nil {
							t.Fatalf("case[%d].%s: %v", i, wf.Key, err)
						}
						if err := json.Unmarshal(wf.Raw, &w); err != nil {
							t.Fatalf("case[%d].%s want: %v", i, wf.Key, err)
						}
						if len(g) != len(w) {
							t.Fatalf("case[%d].%s len = %d, want %d", i, wf.Key, len(g), len(w))
						}
						d := maxAbs(g, w)
						worstSpladeDiff = max(worstSpladeDiff, d)
						if d > tc.spladeMaxDiff {
							t.Errorf("case[%d].%s max_abs_diff = %.3e > %.1e", i, wf.Key, d, tc.spladeMaxDiff)
						}
					default:
						t.Fatalf("unhandled quantity %q in test", qty)
					}
				}
			}
			t.Logf("%s (%d cases): worst_hidden=%.3e worst_embed=%.3e worst_norm=%.3e worst_score=%.3e worst_splade=%.3e",
				tc.goldenFile, len(wantCases), worstHidDiff, worstEmbDiff, worstNormDiff, worstScoreDiff, worstSpladeDiff)
		})
	}
}
