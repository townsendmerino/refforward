package main

import (
	"bytes"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/refforward/forward"
)

func TestDecodeRequiresFlags(t *testing.T) {
	t.Parallel()
	var stderr bytes.Buffer
	if err := runDecode([]string{"-ckpt", "x"}, &stderr); err == nil || !strings.Contains(err.Error(), "required") {
		t.Fatalf("runDecode without -inputs/-out: err = %v, want required-flags error", err)
	}
	if err := runDecode([]string{"-ckpt", "x", "-inputs", "i", "-out", "o", "-n-new", "-1"}, &stderr); err == nil || !strings.Contains(err.Error(), "non-negative") {
		t.Fatalf("runDecode with negative -n-new: err = %v, want non-negative error", err)
	}
	if err := runDecode([]string{"-ckpt", "x", "-inputs", "i", "-out", "o", "-top-k", "0"}, &stderr); err == nil || !strings.Contains(err.Error(), "positive") {
		t.Fatalf("runDecode with -top-k 0: err = %v, want positive error", err)
	}
}

func TestParseDecodeEmitSpec(t *testing.T) {
	t.Parallel()

	t.Run("valid", func(t *testing.T) {
		cases := []struct {
			in   string
			want []decodeEmitSpec
		}{
			{
				defaultDecodeEmit,
				[]decodeEmitSpec{
					{Name: "argmax", Quantity: dqtyArgmax},
					{Name: "last_logits", Quantity: dqtyLastLogits},
					{Name: "n_new", Quantity: dqtyNNew},
					{Name: "continuation_ids", Quantity: dqtyContinuationIDs},
				},
			},
			{
				" argmax = argmax , vocab_size = vocab_size , stats = stats , top_k = top_k , sample = sample ",
				[]decodeEmitSpec{
					{Name: "argmax", Quantity: dqtyArgmax},
					{Name: "vocab_size", Quantity: dqtyVocabSize},
					{Name: "stats", Quantity: dqtyStats},
					{Name: "top_k", Quantity: dqtyTopK},
					{Name: "sample", Quantity: dqtySample},
				},
			},
			{
				"cos=scalar_position_logits_cosine",
				[]decodeEmitSpec{
					{Name: "cos", Quantity: dqtyScalarPositionLogitsCosin},
				},
			},
		}
		for _, tc := range cases {
			got, err := parseDecodeEmitSpec(tc.in)
			if err != nil {
				t.Errorf("parseDecodeEmitSpec(%q): unexpected error: %v", tc.in, err)
				continue
			}
			if !slices.Equal(got, tc.want) {
				t.Errorf("parseDecodeEmitSpec(%q) = %+v, want %+v", tc.in, got, tc.want)
			}
		}
	})

	t.Run("invalid", func(t *testing.T) {
		bad := []struct {
			in      string
			wantSub string
		}{
			{"", "at least one"},
			{"   ", "at least one"},
			{"argmax=argmax,", "empty entry"},
			{"argmax=argmax,,stats=stats", "empty entry"},
			{"argmax", "expected name=quantity"},
			{"=argmax", "empty field name"},
			{"argmax=", "empty quantity"},
			{"argmax=bogus", "unknown -emit quantity"},
			{"x=argmax,x=vocab_size", "duplicate field name"},
		}
		for _, tc := range bad {
			_, err := parseDecodeEmitSpec(tc.in)
			if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Errorf("parseDecodeEmitSpec(%q): err = %v, want substring %q", tc.in, err, tc.wantSub)
			}
		}
	})
}

func TestComputeTopKAndIDValuePairJSON(t *testing.T) {
	t.Parallel()
	// Ties at 2.0 (indices 1 and 3) must break by ascending index.
	logits := []float64{-1.0, 2.0, 0.5, 2.0, 3.25}
	got, err := computeTopK(logits, 4)
	if err != nil {
		t.Fatalf("computeTopK: %v", err)
	}
	want := []idValuePair{
		{ID: 4, Val: 3.25},
		{ID: 1, Val: 2.0},
		{ID: 3, Val: 2.0},
		{ID: 2, Val: 0.5},
	}
	if !slices.Equal(got, want) {
		t.Fatalf("computeTopK = %+v, want %+v", got, want)
	}
	raw, err := json.Marshal(got[0])
	if err != nil {
		t.Fatalf("marshal pair: %v", err)
	}
	if string(raw) != "[4,3.25]" {
		t.Fatalf("marshaled pair = %s, want [4,3.25]", string(raw))
	}
	if _, err := computeTopK(logits, 6); err == nil {
		t.Fatal("computeTopK with k > len(logits) should fail")
	}
	if _, err := computeSample(logits, []int{0, 5}); err == nil {
		t.Fatal("computeSample with out-of-range index should fail")
	}
}

func TestDecodeKeyOrderAndPassthrough(t *testing.T) {
	t.Parallel()
	ckpt := filepath.Join("..", "..", "testdata", "llama-tiny")

	t.Run("default_order_and_gz", func(t *testing.T) {
		dir := t.TempDir()
		inPath := filepath.Join(dir, "in.json")
		outPath := filepath.Join(dir, "out.json.gz")
		inJSON := `{
			"meta": {
				"note": "llama test",
				"custom_null": null,
				"custom_obj": {"b": 2, "a": 1},
				"prompt_ids": [2, 7, 42, 100, 5, 200, 13, 88]
			}
		}`
		if err := os.WriteFile(inPath, []byte(inJSON), 0o644); err != nil {
			t.Fatal(err)
		}
		var stderr bytes.Buffer
		if err := runDecode([]string{"-ckpt", ckpt, "-inputs", inPath, "-out", outPath, "-n-new", "3"}, &stderr); err != nil {
			t.Fatalf("runDecode: %v\n%s", err, stderr.String())
		}

		var got orderedObject
		if err := json.Unmarshal(readGzip(t, outPath), &got); err != nil {
			t.Fatalf("unmarshal gzipped output: %v", err)
		}
		wantKeys := []string{"note", "custom_null", "custom_obj", "prompt_ids", "argmax", "last_logits", "n_new", "continuation_ids"}
		if !slices.Equal(got.keys(), wantKeys) {
			t.Fatalf("keys = %v, want %v", got.keys(), wantKeys)
		}
		if raw, _ := got.get("custom_null"); string(bytes.TrimSpace(raw)) != "null" {
			t.Errorf("custom_null = %s, want null", string(raw))
		}
		var nNew int
		if raw, _ := got.get("n_new"); json.Unmarshal(raw, &nNew) != nil || nNew != 3 {
			t.Errorf("n_new = %s, want 3", string(raw))
		}
	})

	t.Run("interleaved_key_order_summary_and_full_out", func(t *testing.T) {
		dir := t.TempDir()
		inPath := filepath.Join(dir, "in.json")
		outPath := filepath.Join(dir, "golden.json")
		fullPath := filepath.Join(dir, "full.json")
		inJSON := `{
			"meta": {
				"model_id": "llama-tiny",
				"note": "summary schema",
				"ids": [2, 7, 42, 100],
				"argmax_token": "",
				"sample_seed": 1234
			},
			"ids_field": "ids",
			"sample_ids": [200, 5, 42, 0],
			"key_order": [
				"model_id", "note", "ids",
				"argmax", "argmax_token", "vocab_size",
				"stats", "top_k", "sample_seed", "sample"
			]
		}`
		if err := os.WriteFile(inPath, []byte(inJSON), 0o644); err != nil {
			t.Fatal(err)
		}
		var stderr bytes.Buffer
		err := runDecode([]string{
			"-ckpt", ckpt,
			"-inputs", inPath,
			"-out", outPath,
			"-full-out", fullPath,
			"-emit", "argmax=argmax,vocab_size=vocab_size,stats=stats,top_k=top_k,sample=sample",
			"-top-k", "5",
		}, &stderr)
		if err != nil {
			t.Fatalf("runDecode: %v\n%s", err, stderr.String())
		}

		outRaw, err := os.ReadFile(outPath)
		if err != nil {
			t.Fatal(err)
		}
		var got orderedObject
		if err := json.Unmarshal(outRaw, &got); err != nil {
			t.Fatal(err)
		}
		wantKeys := []string{
			"model_id", "note", "ids",
			"argmax", "argmax_token", "vocab_size",
			"stats", "top_k", "sample_seed", "sample",
		}
		if !slices.Equal(got.keys(), wantKeys) {
			t.Fatalf("keys = %v, want %v", got.keys(), wantKeys)
		}

		fullRaw, err := os.ReadFile(fullPath)
		if err != nil {
			t.Fatal(err)
		}
		var fullObj orderedObject
		if err := json.Unmarshal(fullRaw, &fullObj); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(fullObj.keys(), []string{"argmax", "logits"}) {
			t.Fatalf("full keys = %v, want [argmax logits]", fullObj.keys())
		}
		var full decodeFullGolden
		if err := json.Unmarshal(fullRaw, &full); err != nil {
			t.Fatal(err)
		}

		// Cross-check sample, top_k, and stats against full logits.
		var sample [][2]float64
		if raw, _ := got.get("sample"); json.Unmarshal(raw, &sample) != nil {
			t.Fatal("unmarshal sample")
		}
		wantSampleIDs := []int{200, 5, 42, 0}
		if len(sample) != len(wantSampleIDs) {
			t.Fatalf("len(sample) = %d, want %d", len(sample), len(wantSampleIDs))
		}
		for i, id := range wantSampleIDs {
			if int(sample[i][0]) != id || sample[i][1] != full.Logits[id] {
				t.Errorf("sample[%d] = %v, want [%d %g]", i, sample[i], id, full.Logits[id])
			}
		}

		var topK [][2]float64
		if raw, _ := got.get("top_k"); json.Unmarshal(raw, &topK) != nil {
			t.Fatal("unmarshal top_k")
		}
		if len(topK) != 5 || int(topK[0][0]) != full.Argmax || topK[0][1] != full.Logits[full.Argmax] {
			t.Errorf("top_k[0] = %v, want argmax %d (%g)", topK[0], full.Argmax, full.Logits[full.Argmax])
		}

		var stats decodeStats
		if raw, _ := got.get("stats"); json.Unmarshal(raw, &stats) != nil {
			t.Fatal("unmarshal stats")
		}
		if stats.N != len(full.Logits) || stats.Max != full.Logits[full.Argmax] {
			t.Errorf("stats = %+v, want N=%d Max=%g", stats, len(full.Logits), full.Logits[full.Argmax])
		}
	})

	t.Run("key_order_errors", func(t *testing.T) {
		meta := orderedObject{
			{Key: "a", Raw: json.RawMessage(`1`)},
			{Key: "b", Raw: json.RawMessage(`2`)},
		}
		emitted := orderedObject{
			{Key: "c", Raw: json.RawMessage(`3`)},
		}
		if _, err := assembleDecodeOutput(meta, emitted, []string{"a", "b", "c", "a"}); err == nil || !strings.Contains(err.Error(), "duplicate") {
			t.Errorf("duplicate key_order: err = %v", err)
		}
		if _, err := assembleDecodeOutput(meta, emitted, []string{"a", "b", "c", "bogus"}); err == nil || !strings.Contains(err.Error(), "unknown key") {
			t.Errorf("unknown key_order: err = %v", err)
		}
		if _, err := assembleDecodeOutput(meta, emitted, []string{"a", "c"}); err == nil || !strings.Contains(err.Error(), "omits keys") {
			t.Errorf("omitted key_order: err = %v", err)
		}
	})
}

func TestDecodeTokenGuards(t *testing.T) {
	t.Parallel()
	ckpt := filepath.Join("..", "..", "testdata", "llama-tiny")
	prompt := []int{2, 7, 42, 100, 5, 200, 13, 88}

	// Compute the true argmax and 3-token continuation from forward.Load directly.
	model, err := forward.Load(ckpt)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	logits, cont, err := model.GreedyContinue(prompt, 3)
	model.Close()
	if err != nil {
		t.Fatalf("GreedyContinue: %v", err)
	}
	trueArgmax := forward.Argmax(logits)
	wrongArgmax := (trueArgmax + 1) % len(logits)
	wrongCont := slices.Clone(cont)
	wrongCont[len(wrongCont)-1] = (wrongCont[len(wrongCont)-1] + 1) % len(logits)

	runCase := func(t *testing.T, input map[string]any, emit string, nNew int) (string, error) {
		t.Helper()
		dir := t.TempDir()
		inPath := filepath.Join(dir, "in.json")
		outPath := filepath.Join(dir, "out.json")
		raw, err := json.Marshal(input)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(inPath, raw, 0o644); err != nil {
			t.Fatal(err)
		}
		var stderr bytes.Buffer
		args := []string{"-ckpt", ckpt, "-inputs", inPath, "-out", outPath, "-emit", emit}
		if nNew >= 0 {
			args = append(args, "-n-new", string(rune('0'+nNew)))
		}
		return outPath, runDecode(args, &stderr)
	}

	t.Run("argmax_token_without_expect_argmax_fails", func(t *testing.T) {
		outPath, err := runCase(t, map[string]any{
			"meta": map[string]any{
				"prompt_ids":   prompt,
				"argmax_token": " hello",
			},
		}, "argmax=argmax", -1)
		if err == nil || !strings.Contains(err.Error(), "expect_argmax") {
			t.Fatalf("err = %v, want expect_argmax error", err)
		}
		if _, statErr := os.Stat(outPath); statErr == nil {
			t.Fatal("output file must not be written when guard fails")
		}
	})

	t.Run("argmax_token_with_wrong_expect_argmax_fails", func(t *testing.T) {
		outPath, err := runCase(t, map[string]any{
			"meta": map[string]any{
				"prompt_ids":   prompt,
				"argmax_token": " hello",
			},
			"expect_argmax": wrongArgmax,
		}, "vocab_size=vocab_size", -1) // note: argmax not even in -emit; guard must still run
		if err == nil || !strings.Contains(err.Error(), "computed argmax") {
			t.Fatalf("err = %v, want argmax mismatch error", err)
		}
		if _, statErr := os.Stat(outPath); statErr == nil {
			t.Fatal("output file must not be written when guard fails")
		}
	})

	t.Run("argmax_token_with_matching_expect_argmax_passes", func(t *testing.T) {
		outPath, err := runCase(t, map[string]any{
			"meta": map[string]any{
				"prompt_ids":   prompt,
				"argmax_token": " hello",
			},
			"expect_argmax": trueArgmax,
		}, "argmax=argmax", -1)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if _, statErr := os.Stat(outPath); statErr != nil {
			t.Fatalf("expected output file: %v", statErr)
		}
	})

	t.Run("continuation_text_without_expect_fails", func(t *testing.T) {
		outPath, err := runCase(t, map[string]any{
			"meta": map[string]any{
				"prompt_ids":        prompt,
				"continuation_text": " world",
			},
		}, "argmax=argmax,n_new=n_new,continuation_ids=continuation_ids", 3)
		if err == nil || !strings.Contains(err.Error(), "expect_continuation_ids") {
			t.Fatalf("err = %v, want expect_continuation_ids error", err)
		}
		if _, statErr := os.Stat(outPath); statErr == nil {
			t.Fatal("output file must not be written when guard fails")
		}
	})

	t.Run("continuation_text_with_wrong_expect_fails", func(t *testing.T) {
		outPath, err := runCase(t, map[string]any{
			"meta": map[string]any{
				"prompt_ids":        prompt,
				"continuation_text": " world",
			},
			"expect_continuation_ids": wrongCont,
		}, "argmax=argmax,n_new=n_new,continuation_ids=continuation_ids", 3)
		if err == nil || !strings.Contains(err.Error(), "computed continuation_ids") {
			t.Fatalf("err = %v, want continuation_ids mismatch error", err)
		}
		if _, statErr := os.Stat(outPath); statErr == nil {
			t.Fatal("output file must not be written when guard fails")
		}
	})

	t.Run("continuation_text_with_matching_expect_passes", func(t *testing.T) {
		outPath, err := runCase(t, map[string]any{
			"meta": map[string]any{
				"prompt_ids":        prompt,
				"continuation_text": " world",
			},
			"expect_continuation_ids": cont,
		}, "argmax=argmax,n_new=n_new,continuation_ids=continuation_ids", 3)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if _, statErr := os.Stat(outPath); statErr != nil {
			t.Fatalf("expected output file: %v", statErr)
		}
	})
}

func TestDecodeMetaValidationAndInputErrors(t *testing.T) {
	t.Parallel()
	ckpt := filepath.Join("..", "..", "testdata", "llama-tiny")

	cases := []struct {
		name    string
		inJSON  string
		args    []string
		wantSub string
	}{
		{
			name:    "missing_meta",
			inJSON:  `{"ids_field":"ids"}`,
			wantSub: `missing required top-level key "meta"`,
		},
		{
			name:    "null_meta",
			inJSON:  `{"meta":null}`,
			wantSub: "meta must be a JSON object",
		},
		{
			name:    "unknown_top_key",
			inJSON:  `{"meta":{"prompt_ids":[1]},"bogus":1}`,
			wantSub: `unknown top-level key "bogus"`,
		},
		{
			name:    "missing_prompt_ids",
			inJSON:  `{"meta":{"note":"x"}}`,
			wantSub: `meta missing required "prompt_ids"`,
		},
		{
			name:    "empty_prompt_ids",
			inJSON:  `{"meta":{"prompt_ids":[]}}`,
			wantSub: "meta.prompt_ids is empty",
		},
		{
			name:    "ids_field_conflict",
			inJSON:  `{"meta":{"ids":[1,2]},"ids_field":"ids"}`,
			args:    []string{"-ids-field", "prompt_ids"},
			wantSub: "disagrees with inputs ids_field",
		},
		{
			name:    "n_new_conflict",
			inJSON:  `{"meta":{"prompt_ids":[1,2],"n_new":6}}`,
			args:    []string{"-emit", "argmax=argmax,continuation_ids=continuation_ids", "-n-new", "4"},
			wantSub: "disagrees with meta.n_new",
		},
		{
			name:    "emit_collides_with_meta",
			inJSON:  `{"meta":{"prompt_ids":[1,2],"argmax":0}}`,
			args:    []string{"-emit", "argmax=argmax"},
			wantSub: `collides with meta field`,
		},
		{
			name:    "sample_without_sample_ids",
			inJSON:  `{"meta":{"prompt_ids":[1,2]}}`,
			args:    []string{"-emit", "sample=sample"},
			wantSub: "omits sample_ids",
		},
		{
			name:    "scalar_cos_without_positions",
			inJSON:  `{"meta":{"prompt_ids":[1,2]}}`,
			args:    []string{"-emit", "scalar_position_logits_cosine=scalar_position_logits_cosine"},
			wantSub: "meta omits positions",
		},
		{
			name:    "stale_vocab_size_in_meta",
			inJSON:  `{"meta":{"prompt_ids":[1,2],"vocab_size":999}}`,
			args:    []string{"-emit", "argmax=argmax"},
			wantSub: "meta.vocab_size = 999, checkpoint has 256",
		},
		{
			name:    "stale_nested_hidden_size",
			inJSON:  `{"meta":{"prompt_ids":[1,2],"config":{"hidden_size":999}}}`,
			args:    []string{"-emit", "argmax=argmax"},
			wantSub: "meta.config.hidden_size = 999, checkpoint has 64",
		},
		{
			name:    "stale_groups_in_meta",
			inJSON:  `{"meta":{"prompt_ids":[1,2],"groups":7}}`,
			args:    []string{"-emit", "argmax=argmax"},
			wantSub: "meta.groups = 7, checkpoint has 2",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			inPath := filepath.Join(dir, "in.json")
			outPath := filepath.Join(dir, "out.json")
			if err := os.WriteFile(inPath, []byte(tc.inJSON), 0o644); err != nil {
				t.Fatal(err)
			}
			args := append([]string{"-ckpt", ckpt, "-inputs", inPath, "-out", outPath}, tc.args...)
			var stderr bytes.Buffer
			err := runDecode(args, &stderr)
			if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("runDecode: err = %v, want substring %q", err, tc.wantSub)
			}
		})
	}
}

// TestDecodeMRoPEAndEmbedPatch tests M-RoPE positions, image_features splicing,
// scalar_position_logits_cosine, and shifted-position greedy continuation using
// refforward's own committed glm-ocr-tiny fixture and golden (no external paths).
func TestDecodeMRoPEAndEmbedPatch(t *testing.T) {
	t.Parallel()
	ckpt := filepath.Join("..", "..", "testdata", "glm-ocr-tiny")
	goldenPath := filepath.Join("..", "..", "testdata", "glm_ocr_tiny_mrope_golden.json")
	goldenRaw, err := os.ReadFile(goldenPath)
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var wantTop orderedObject
	if err := json.Unmarshal(goldenRaw, &wantTop); err != nil {
		t.Fatalf("unmarshal golden: %v", err)
	}

	computed := map[string]bool{
		"argmax":                        true,
		"vocab_size":                    true,
		"last_logits":                   true,
		"scalar_position_logits_cosine": true,
		"n_new":                         true,
		"continuation_ids":              true,
	}
	var meta orderedObject
	for _, f := range wantTop {
		if !computed[f.Key] {
			meta = append(meta, f)
		}
	}
	metaRaw, _ := json.Marshal(meta)
	inBytes, _ := json.Marshal(orderedObject{{Key: "meta", Raw: metaRaw}})

	dir := t.TempDir()
	inPath := filepath.Join(dir, "inputs.json")
	outPath := filepath.Join(dir, "golden.json")
	if err := os.WriteFile(inPath, inBytes, 0o644); err != nil {
		t.Fatal(err)
	}

	var stderr bytes.Buffer
	err = runDecode([]string{
		"-ckpt", ckpt,
		"-inputs", inPath,
		"-out", outPath,
		"-n-new", "6",
		"-emit", "argmax=argmax,vocab_size=vocab_size,last_logits=last_logits,scalar_position_logits_cosine=scalar_position_logits_cosine,n_new=n_new,continuation_ids=continuation_ids",
	}, &stderr)
	if err != nil {
		t.Fatalf("runDecode: %v\n%s", err, stderr.String())
	}

	outRaw, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatal(err)
	}
	var gotTop orderedObject
	if err := json.Unmarshal(outRaw, &gotTop); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(gotTop.keys(), wantTop.keys()) {
		t.Fatalf("keys = %v, want %v", gotTop.keys(), wantTop.keys())
	}

	var gotLogits, wantLogits []float64
	gr, _ := gotTop.get("last_logits")
	wr, _ := wantTop.get("last_logits")
	_ = json.Unmarshal(gr, &gotLogits)
	_ = json.Unmarshal(wr, &wantLogits)
	if d := maxAbs(gotLogits, wantLogits); d > 1e-5 {
		t.Errorf("last_logits max_abs_diff = %.3e > 1e-5", d)
	}

	var gotCos, wantCos float64
	gcr, _ := gotTop.get("scalar_position_logits_cosine")
	wcr, _ := wantTop.get("scalar_position_logits_cosine")
	_ = json.Unmarshal(gcr, &gotCos)
	_ = json.Unmarshal(wcr, &wantCos)
	if d := math.Abs(gotCos - wantCos); d > 1e-5 {
		t.Errorf("scalar_position_logits_cosine diff = %.3e > 1e-5 (got=%g want=%g)", d, gotCos, wantCos)
	}
}

// TestDecodeFlatImageFeaturesAndPositionIDs verifies that flat []float64
// image_features + image_token_start + [3][seq] position_ids produce the exact
// same logits as 2D [][]float64 image_features + image_start + [seq][3]
// positions, and that bidirectional Gemma 3 VL image blocks differ from
// causal_only_last_logits.
func TestDecodeFlatImageFeaturesAndPositionIDs(t *testing.T) {
	t.Parallel()
	ckpt := filepath.Join("..", "..", "testdata", "glm-ocr-tiny")
	goldenPath := filepath.Join("..", "..", "testdata", "glm_ocr_tiny_mrope_golden.json")
	goldenRaw, err := os.ReadFile(goldenPath)
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var src struct {
		PromptIDs     []int       `json:"prompt_ids"`
		Positions     [][3]int    `json:"positions"`
		ImageStart    int         `json:"image_start"`
		NImageTokens  int         `json:"n_image_tokens"`
		ImageFeatures [][]float64 `json:"image_features"`
		LastLogits    []float64   `json:"last_logits"`
		Argmax        int         `json:"argmax"`
	}
	if err := json.Unmarshal(goldenRaw, &src); err != nil {
		t.Fatalf("unmarshal golden: %v", err)
	}

	var flat []float64
	for _, row := range src.ImageFeatures {
		flat = append(flat, row...)
	}
	posIDs := make([][]int, 3)
	for s := range 3 {
		posIDs[s] = make([]int, len(src.Positions))
		for i, p := range src.Positions {
			posIDs[s][i] = p[s]
		}
	}

	dir := t.TempDir()
	inPath := filepath.Join(dir, "flat_inputs.json")
	outPath := filepath.Join(dir, "flat_golden.json")
	inDoc := map[string]any{
		"ids_field": "input_ids",
		"meta": map[string]any{
			"input_ids":            src.PromptIDs,
			"position_ids":         posIDs,
			"image_token_start":    src.ImageStart,
			"n_image_tokens":       src.NImageTokens,
			"image_features_shape": []int{1, len(src.ImageFeatures), len(src.ImageFeatures[0])},
			"image_features":       flat,
		},
	}
	rawIn, _ := json.Marshal(inDoc)
	if err := os.WriteFile(inPath, rawIn, 0o644); err != nil {
		t.Fatal(err)
	}
	var stderr bytes.Buffer
	if err := runDecode([]string{
		"-ckpt", ckpt,
		"-inputs", inPath,
		"-out", outPath,
		"-emit", "argmax=argmax,last_logits=last_logits",
	}, &stderr); err != nil {
		t.Fatalf("runDecode flat: %v\n%s", err, stderr.String())
	}
	outRaw, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatal(err)
	}
	var got struct {
		Argmax     int       `json:"argmax"`
		LastLogits []float64 `json:"last_logits"`
	}
	if err := json.Unmarshal(outRaw, &got); err != nil {
		t.Fatal(err)
	}
	if got.Argmax != src.Argmax {
		t.Errorf("argmax = %d, want %d", got.Argmax, src.Argmax)
	}
	if d := maxAbs(got.LastLogits, src.LastLogits); d > 1e-5 {
		t.Errorf("flat vs golden last_logits max_abs_diff = %.3e > 1e-5", d)
	}

	// Bidirectional vs causal_only on committed gemma3-vl-tiny.
	g3Ckpt := filepath.Join("..", "..", "testdata", "gemma3-vl-tiny")
	g3Feats := make([]float64, 4*64)
	for i := range g3Feats {
		g3Feats[i] = float64((i%17)-8) * 0.05
	}
	g3In := filepath.Join(dir, "g3_inputs.json")
	g3Out := filepath.Join(dir, "g3_golden.json")
	g3Doc := map[string]any{
		"ids_field": "input_ids",
		"meta": map[string]any{
			"input_ids":            []int{2, 7, 42, 260, 260, 260, 260, 13, 88},
			"image_token_start":    3,
			"mm_tokens_per_image":  4,
			"image_features_shape": []int{1, 4, 64},
			"image_features":       g3Feats,
		},
	}
	rawG3, _ := json.Marshal(g3Doc)
	if err := os.WriteFile(g3In, rawG3, 0o644); err != nil {
		t.Fatal(err)
	}
	stderr.Reset()
	if err := runDecode([]string{
		"-ckpt", g3Ckpt,
		"-inputs", g3In,
		"-out", g3Out,
		"-emit", "argmax=argmax,last_logits=last_logits,causal_only_argmax=causal_only_argmax,causal_only_last_logits=causal_only_last_logits",
	}, &stderr); err != nil {
		t.Fatalf("runDecode gemma3 bidir: %v\n%s", err, stderr.String())
	}
	g3Raw, err := os.ReadFile(g3Out)
	if err != nil {
		t.Fatal(err)
	}
	var g3Got struct {
		LastLogits           []float64 `json:"last_logits"`
		CausalOnlyLastLogits []float64 `json:"causal_only_last_logits"`
	}
	if err := json.Unmarshal(g3Raw, &g3Got); err != nil {
		t.Fatal(err)
	}
	if d := maxAbs(g3Got.LastLogits, g3Got.CausalOnlyLastLogits); d < 1e-3 {
		t.Errorf("gemma3 bidirectional vs causal_only diff = %.3e, want >= 1e-3 (bidirectional mask had no effect)", d)
	}

	// Negative check: shape mismatch fails loudly.
	badIn := filepath.Join(dir, "bad_shape.json")
	badDoc := map[string]any{
		"ids_field": "input_ids",
		"meta": map[string]any{
			"input_ids":            []int{2, 7, 42, 260, 260, 260, 260, 13, 88},
			"image_token_start":    3,
			"image_features_shape": []int{1, 3, 64},
			"image_features":       g3Feats,
		},
	}
	rawBad, _ := json.Marshal(badDoc)
	if err := os.WriteFile(badIn, rawBad, 0o644); err != nil {
		t.Fatal(err)
	}
	stderr.Reset()
	if err := runDecode([]string{
		"-ckpt", g3Ckpt,
		"-inputs", badIn,
		"-out", filepath.Join(dir, "bad_out.json"),
		"-emit", "argmax=argmax",
	}, &stderr); err == nil || !strings.Contains(err.Error(), "image_features_shape") {
		t.Errorf("expected image_features_shape error, got %v", err)
	}
}

// TestDecodeMultiLayoutsAndSections verifies multi-image layouts (with
// bidirectional second_causal_logits) and named sections (with DeepStack
// residual injection).
func TestDecodeMultiLayoutsAndSections(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()

	// 1. Two-image layouts on committed gemma3-vl-tiny.
	g3Ckpt := filepath.Join("..", "..", "testdata", "gemma3-vl-tiny")
	f0 := make([]float64, 4*64)
	f1 := make([]float64, 4*64)
	for i := range f0 {
		f0[i] = float64((i%13)-6) * 0.04
		f1[i] = float64((i%11)-5) * 0.05
	}
	layIn := filepath.Join(dir, "two_in.json")
	layOut := filepath.Join(dir, "two_out.json")
	layDoc := map[string]any{
		"meta": map[string]any{
			"image_features": [][]float64{f0, f1},
		},
		"layouts": map[string]any{
			"interleaved": map[string]any{
				"input_ids": []int{2, 7, 254, 260, 260, 260, 260, 253, 13, 254, 260, 260, 260, 260, 253, 21},
				"spans":     [][2]int{{3, 4}, {10, 4}},
			},
		},
	}
	rawLay, _ := json.Marshal(layDoc)
	if err := os.WriteFile(layIn, rawLay, 0o644); err != nil {
		t.Fatal(err)
	}
	var stderr bytes.Buffer
	if err := runDecode([]string{
		"-ckpt", g3Ckpt, "-inputs", layIn, "-out", layOut, "-n-new", "3",
	}, &stderr); err != nil {
		t.Fatalf("runDecode layouts: %v\n%s", err, stderr.String())
	}
	outBytes, err := os.ReadFile(layOut)
	if err != nil {
		t.Fatal(err)
	}
	var layGot struct {
		Layouts struct {
			Interleaved struct {
				Logits              [][]float64 `json:"logits"`
				SecondCausalLogits  [][]float64 `json:"second_causal_logits"`
				SecondCausalMaxDiff float64     `json:"second_causal_max_abs_diff"`
				ContinuationIDs     []int       `json:"continuation_ids"`
			} `json:"interleaved"`
		} `json:"layouts"`
	}
	if err := json.Unmarshal(outBytes, &layGot); err != nil {
		t.Fatal(err)
	}
	if len(layGot.Layouts.Interleaved.Logits) != 16 || len(layGot.Layouts.Interleaved.ContinuationIDs) != 3 {
		t.Fatalf("unexpected layout output shapes: logits=%d cont=%d",
			len(layGot.Layouts.Interleaved.Logits), len(layGot.Layouts.Interleaved.ContinuationIDs))
	}
	if layGot.Layouts.Interleaved.SecondCausalMaxDiff < 1e-3 {
		t.Errorf("second_causal_max_abs_diff = %g, want >= 1e-3", layGot.Layouts.Interleaved.SecondCausalMaxDiff)
	}

	// 2. Named sections with DeepStack on committed glm-ocr-tiny (hidden_size=48).
	glmCkpt := filepath.Join("..", "..", "testdata", "glm-ocr-tiny")
	merged := make([]float64, 2*48)
	ds0 := make([]float64, 2*48)
	for i := range merged {
		merged[i] = float64((i%9)-4) * 0.05
		ds0[i] = float64((i%7)-3) * 0.1
	}
	secIn := filepath.Join(dir, "sec_in.json")
	secOut := filepath.Join(dir, "sec_out.json")
	secDoc := map[string]any{
		"meta": map[string]any{"image_token": 150},
		"sections": map[string]any{
			"text":  map[string]any{"ids": []int{1, 2, 3}},
			"plain": map[string]any{"ids": []int{1, 150, 150, 3}, "merged": merged},
			"image": map[string]any{"ids": []int{1, 150, 150, 3}, "merged": merged, "deepstack": [][]float64{ds0}},
		},
	}
	rawSec, _ := json.Marshal(secDoc)
	if err := os.WriteFile(secIn, rawSec, 0o644); err != nil {
		t.Fatal(err)
	}
	stderr.Reset()
	if err := runDecode([]string{"-ckpt", glmCkpt, "-inputs", secIn, "-out", secOut}, &stderr); err != nil {
		t.Fatalf("runDecode sections: %v\n%s", err, stderr.String())
	}
	secBytes, err := os.ReadFile(secOut)
	if err != nil {
		t.Fatal(err)
	}
	var secGot struct {
		Text  struct{ Logits []float64 } `json:"text"`
		Plain struct{ Logits []float64 } `json:"plain"`
		Image struct{ Logits []float64 } `json:"image"`
	}
	if err := json.Unmarshal(secBytes, &secGot); err != nil {
		t.Fatal(err)
	}
	if len(secGot.Text.Logits) == 0 || len(secGot.Image.Logits) != len(secGot.Plain.Logits) {
		t.Fatalf("unexpected section logits lengths: text=%d plain=%d image=%d",
			len(secGot.Text.Logits), len(secGot.Plain.Logits), len(secGot.Image.Logits))
	}
	if d := maxAbs(secGot.Image.Logits, secGot.Plain.Logits); d < 1e-3 {
		t.Errorf("deepstack vs plain max_abs_diff = %g, want >= 1e-3 (DeepStack had no effect)", d)
	}
}

// TestQwen25VLMRoPEPositions verifies 3D M-RoPE position generation for
// single-image and two-image Qwen2.5-VL prompts.
func TestQwen25VLMRoPEPositions(t *testing.T) {
	t.Parallel()
	// prefix [2,7,42,298] (len 4) + 6 image tokens (grid [1,4,6], merge=2 -> 1x2x3) + suffix [13,88,5]
	ids := []int{2, 7, 42, 298, 299, 299, 299, 299, 299, 299, 13, 88, 5}
	got, err := qwen25VLMRoPEPositions(ids, 299, [][3]int{{1, 4, 6}}, 2)
	if err != nil {
		t.Fatalf("qwen25VLMRoPEPositions: %v", err)
	}
	want := [][3]int{
		{0, 0, 0}, {1, 1, 1}, {2, 2, 2}, {3, 3, 3},
		{4, 4, 4}, {4, 4, 5}, {4, 4, 6}, {4, 5, 4}, {4, 5, 5}, {4, 5, 6},
		{7, 7, 7}, {8, 8, 8}, {9, 9, 9},
	}
	if !slices.Equal(got, want) {
		t.Fatalf("positions = %v, want %v", got, want)
	}
}
