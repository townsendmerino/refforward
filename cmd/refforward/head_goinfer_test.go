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

	"github.com/townsendmerino/refforward/safetensors"
)

// TestHeadAgainstGoinferGoldens regenerates every tracked, reproducible head
// golden in goinfer from an inputs file derived directly from the committed
// goinfer golden, runs `refforward head`, and verifies:
//  1. top-level and nested per-item key sets and exact key order match,
//  2. passthrough values are identical, and
//  3. computed numbers match within the anchor bar (1e-5 and cosine >= 0.99999).
//
// Goldens whose released checkpoints are not on this machine (dflash_qwen3_4b,
// dspark_qwen3_4b, clef-flash isolated head) are covered by opt-in subtests
// that skip clearly when REFFORWARD_MODELS_DIR lacks those checkpoints.
func TestHeadAgainstGoinferGoldens(t *testing.T) {
	goinferRoot := requireGoinferDir(t)

	t.Run("clef_e2e_tiny", func(t *testing.T) {
		goldenPath := filepath.Join(goinferRoot, "internal", "clef", "testdata", "tiny", "golden.json")
		wantRaw, err := os.ReadFile(goldenPath)
		if err != nil {
			t.Fatalf("read %s: %v", goldenPath, err)
		}

		computed := map[string]bool{"n_tokens": true, "logits": true, "probs": true}
		inBytes := deriveHeadInputsFromGoldenObject(t, wantRaw, "items", computed, nil, nil)

		dir := t.TempDir()
		inPath := filepath.Join(dir, "inputs.json")
		outPath := filepath.Join(dir, "golden.json")
		if err := os.WriteFile(inPath, inBytes, 0o644); err != nil {
			t.Fatal(err)
		}

		var stderr bytes.Buffer
		args := []string{
			"-ckpt", filepath.Join("..", "..", "testdata", "clef-tiny"),
			"-backbone", filepath.Join("..", "..", "testdata", "qwen3_5-tiny-normw"),
			"-inputs", inPath,
			"-out", outPath,
			"-emit", "n_tokens=n_tokens,logits=logits,probs=probs",
		}
		if err := runHead(args, &stderr); err != nil {
			t.Fatalf("runHead(clef_e2e_tiny): %v\n%s", err, stderr.String())
		}

		gotRaw, err := os.ReadFile(outPath)
		if err != nil {
			t.Fatalf("read %s: %v", outPath, err)
		}
		res, err := compareHeadGoldenObjects(gotRaw, wantRaw, "items", computed, nil, nil, 1e-5, 0.99999)
		for _, line := range res.logs {
			t.Logf("clef_e2e_tiny: %s", line)
		}
		if err != nil {
			t.Fatal(err)
		}
	})

	t.Run("jev_head_tiny", func(t *testing.T) {
		goldenPath := filepath.Join(goinferRoot, "testdata", "decisions", "head_tiny_golden.json")
		wantRaw, err := os.ReadFile(goldenPath)
		if err != nil {
			t.Fatalf("read %s: %v", goldenPath, err)
		}

		computed := map[string]bool{"logits": true, "T": true, "p": true}
		inBytes := deriveHeadInputsFromGoldenObject(t, wantRaw, "cases", computed, nil, nil)

		dir := t.TempDir()
		inPath := filepath.Join(dir, "inputs.json")
		outPath := filepath.Join(dir, "golden.json")
		if err := os.WriteFile(inPath, inBytes, 0o644); err != nil {
			t.Fatal(err)
		}

		var stderr bytes.Buffer
		args := []string{
			"-ckpt", filepath.Join("..", "..", "testdata", "jev-tiny"),
			"-backbone", filepath.Join("..", "..", "testdata", "qwen3_5-tiny"),
			"-inputs", inPath,
			"-out", outPath,
		}
		if err := runHead(args, &stderr); err != nil {
			t.Fatalf("runHead(jev_head_tiny): %v\n%s", err, stderr.String())
		}

		gotRaw, err := os.ReadFile(outPath)
		if err != nil {
			t.Fatalf("read %s: %v", outPath, err)
		}
		res, err := compareHeadGoldenObjects(gotRaw, wantRaw, "cases", computed, nil, nil, 1e-5, 0.99999)
		for _, line := range res.logs {
			t.Logf("jev_head_tiny: %s", line)
		}
		if err != nil {
			t.Fatal(err)
		}
	})

	t.Run("dflash_qwen3_4b_opt_in", func(t *testing.T) {
		modelsDir := os.Getenv("REFFORWARD_MODELS_DIR")
		if modelsDir == "" {
			t.Skip("REFFORWARD_MODELS_DIR not set (z-lab/Qwen3-4B-DFlash-b16 not on this machine)")
		}
		draftDir := filepath.Join(modelsDir, "qwen3-4b-dflash")
		if _, err := os.Stat(filepath.Join(draftDir, "config.json")); err != nil {
			t.Skipf("qwen3-4b-dflash not found at %s", draftDir)
		}
		targetDir := filepath.Join(modelsDir, "qwen3-4b")
		hasTarget := false
		if _, err := os.Stat(filepath.Join(targetDir, "config.json")); err == nil {
			hasTarget = true
		}

		goldenPath := filepath.Join(goinferRoot, "testdata", "dflash_qwen3_4b_golden.json")
		refPath := filepath.Join(goinferRoot, "testdata", "dflash_qwen3_4b_ref.safetensors")
		wantRaw, err := os.ReadFile(goldenPath)
		if err != nil {
			t.Fatalf("read %s: %v", goldenPath, err)
		}

		computed := map[string]bool{"tensors": true}
		var omitItemKeys map[string]bool
		omitTensorKeys := map[string]bool{"fused_context": true}
		refInKeys := []string{"fused_context"}
		if hasTarget {
			computed["drafted_ids"] = true
			computed["draft_logits_topk"] = true
			computed["draft_logits_pos0_first64"] = true
		} else {
			omitTensorKeys["block_in"] = true
			refInKeys = append(refInKeys, "block_in")
			omitItemKeys = map[string]bool{
				"drafted_ids":               true,
				"drafted_text":              true,
				"draft_logits_topk":         true,
				"draft_logits_pos0_first64": true,
			}
		}
		inBytes := deriveHeadInputsFromGoldenObject(t, wantRaw, "traces", computed, omitItemKeys, func(item orderedObject) orderedObject {
			if hasTarget {
				if raw, ok := item.get("drafted_ids"); ok {
					return orderedObject{{Key: "expect_drafted_ids", Raw: raw}}
				}
			}
			return nil
		})

		dir := t.TempDir()
		inPath := filepath.Join(dir, "inputs.json")
		refInPath := filepath.Join(dir, "ref_in.safetensors")
		outPath := filepath.Join(dir, "golden.json")
		refOutPath := filepath.Join(dir, "ref_out.safetensors")
		if err := os.WriteFile(inPath, inBytes, 0o644); err != nil {
			t.Fatal(err)
		}
		copyRefInputTensors(t, refPath, refInPath, []string{"raw", "chat"}, refInKeys)

		args := []string{
			"-ckpt", draftDir,
			"-inputs", inPath,
			"-ref-in", refInPath,
			"-out", outPath,
			"-ref-out", refOutPath,
		}
		if hasTarget {
			args = append(args, "-backbone", targetDir)
		} else {
			args = append(args, "-emit", "tensors=tensors")
		}
		var stderr bytes.Buffer
		if err := runHead(args, &stderr); err != nil {
			t.Fatalf("runHead(dflash): %v\n%s", err, stderr.String())
		}

		gotRaw, err := os.ReadFile(outPath)
		if err != nil {
			t.Fatal(err)
		}
		res, err := compareHeadGoldenObjects(gotRaw, wantRaw, "traces", computed, omitItemKeys, omitTensorKeys, 1e-5, 0.99999)
		for _, line := range res.logs {
			t.Logf("dflash_qwen3_4b: %s", line)
		}
		if err != nil {
			t.Fatal(err)
		}
		if err := compareSafetensorsFiles(refOutPath, refPath, omitTensorKeys, 1e-5, 0.99999); err != nil {
			t.Fatal(err)
		}
	})

	t.Run("dspark_qwen3_4b_opt_in", func(t *testing.T) {
		modelsDir := os.Getenv("REFFORWARD_MODELS_DIR")
		if modelsDir == "" {
			t.Skip("REFFORWARD_MODELS_DIR not set (deepseek-ai/dspark_qwen3_4b_block7 not on this machine)")
		}
		draftDir := filepath.Join(modelsDir, "dspark-qwen3-4b")
		if _, err := os.Stat(filepath.Join(draftDir, "config.json")); err != nil {
			t.Skipf("dspark-qwen3-4b not found at %s", draftDir)
		}

		goldenPath := filepath.Join(goinferRoot, "testdata", "dspark_qwen3_4b_golden.json")
		refPath := filepath.Join(goinferRoot, "testdata", "dspark_qwen3_4b_ref.safetensors")
		wantRaw, err := os.ReadFile(goldenPath)
		if err != nil {
			t.Fatalf("read %s: %v", goldenPath, err)
		}

		computed := map[string]bool{
			"tensors":                  true,
			"drafted_ids":              true,
			"confidence_logits":        true,
			"markov_topk":              true,
			"base_logits_pos0_first64": true,
		}
		omitTensorKeys := map[string]bool{"fused_context": true}
		inBytes := deriveHeadInputsFromGoldenObject(t, wantRaw, "traces", computed, nil, func(item orderedObject) orderedObject {
			if raw, ok := item.get("drafted_ids"); ok {
				return orderedObject{{Key: "expect_drafted_ids", Raw: raw}}
			}
			return nil
		})

		dir := t.TempDir()
		inPath := filepath.Join(dir, "inputs.json")
		refInPath := filepath.Join(dir, "ref_in.safetensors")
		outPath := filepath.Join(dir, "golden.json")
		refOutPath := filepath.Join(dir, "ref_out.safetensors")
		if err := os.WriteFile(inPath, inBytes, 0o644); err != nil {
			t.Fatal(err)
		}
		copyRefInputTensors(t, refPath, refInPath, []string{"raw", "chat"}, []string{"fused_context"})

		var stderr bytes.Buffer
		args := []string{
			"-ckpt", draftDir,
			"-inputs", inPath,
			"-ref-in", refInPath,
			"-out", outPath,
			"-ref-out", refOutPath,
		}
		if err := runHead(args, &stderr); err != nil {
			t.Fatalf("runHead(dspark): %v\n%s", err, stderr.String())
		}

		gotRaw, err := os.ReadFile(outPath)
		if err != nil {
			t.Fatal(err)
		}
		res, err := compareHeadGoldenObjects(gotRaw, wantRaw, "traces", computed, nil, omitTensorKeys, 1e-5, 0.99999)
		for _, line := range res.logs {
			t.Logf("dspark_qwen3_4b: %s", line)
		}
		if err != nil {
			t.Fatal(err)
		}
		if err := compareSafetensorsFiles(refOutPath, refPath, omitTensorKeys, 1e-5, 0.99999); err != nil {
			t.Fatal(err)
		}
	})

	t.Run("clef_real_head_opt_in", func(t *testing.T) {
		modelsDir := os.Getenv("REFFORWARD_MODELS_DIR")
		goldenDir := os.Getenv("REFFORWARD_CLEF_HEAD_GOLDEN")
		if modelsDir == "" || goldenDir == "" {
			t.Skip("REFFORWARD_MODELS_DIR or REFFORWARD_CLEF_HEAD_GOLDEN not set (Cloudflare/clef-flash not on this machine)")
		}
		headDir := filepath.Join(modelsDir, "clef-flash")
		if _, err := os.Stat(filepath.Join(headDir, "joint_head_config.json")); err != nil {
			t.Skipf("clef-flash not found at %s", headDir)
		}

		wantRaw, err := os.ReadFile(filepath.Join(goldenDir, "golden.json"))
		if err != nil {
			t.Fatalf("read golden.json: %v", err)
		}
		computed := map[string]bool{"logits": true, "probs": true}
		inBytes := deriveHeadInputsFromGoldenArray(t, wantRaw, computed)

		dir := t.TempDir()
		inPath := filepath.Join(dir, "inputs.json")
		outDir := filepath.Join(dir, "out")
		outPath := filepath.Join(outDir, "golden.json")
		if err := os.WriteFile(inPath, inBytes, 0o644); err != nil {
			t.Fatal(err)
		}

		var stderr bytes.Buffer
		args := []string{
			"-ckpt", headDir,
			"-inputs", inPath,
			"-ref-in", goldenDir,
			"-out", outPath,
			"-ref-out", outDir,
		}
		if err := runHead(args, &stderr); err != nil {
			t.Fatalf("runHead(clef_real): %v\n%s", err, stderr.String())
		}

		gotRaw, err := os.ReadFile(outPath)
		if err != nil {
			t.Fatal(err)
		}
		res, err := compareHeadGoldenArrays(gotRaw, wantRaw, computed, 1e-5, 0.99999)
		for _, line := range res.logs {
			t.Logf("clef_real_head: %s", line)
		}
		if err != nil {
			t.Fatal(err)
		}
	})
}

// deriveHeadInputsFromGoldenObject strips computed and omitted keys from every
// element of itemsField and records top-level and per-item key_order so
// refforward head can reproduce the golden's exact key order and passthrough fields.
func deriveHeadInputsFromGoldenObject(
	t *testing.T,
	goldenRaw []byte,
	itemsField string,
	computed map[string]bool,
	omitItemKeys map[string]bool,
	extraItemFields func(item orderedObject) orderedObject,
) []byte {
	t.Helper()
	var top orderedObject
	if err := json.Unmarshal(goldenRaw, &top); err != nil {
		t.Fatalf("parse golden: %v", err)
	}
	var (
		meta     orderedObject
		rawItems []orderedObject
	)
	topKeys := top.keys()
	for _, f := range top {
		if f.Key == itemsField {
			if err := json.Unmarshal(f.Raw, &rawItems); err != nil {
				t.Fatalf("parse golden.%s: %v", itemsField, err)
			}
			continue
		}
		meta = append(meta, f)
	}

	inItems := make([]orderedObject, 0, len(rawItems))
	for _, item := range rawItems {
		itemKeys := make([]string, 0, len(item))
		inItem := make(orderedObject, 0, len(item)+2)
		for _, f := range item {
			if omitItemKeys[f.Key] {
				continue
			}
			itemKeys = append(itemKeys, f.Key)
			if computed[f.Key] {
				continue
			}
			inItem = append(inItem, f)
		}
		if extraItemFields != nil {
			inItem = append(inItem, extraItemFields(item)...)
		}
		ko, err := json.Marshal(itemKeys)
		if err != nil {
			t.Fatal(err)
		}
		inItem = append(inItem, jsonField{Key: "key_order", Raw: ko})
		inItems = append(inItems, inItem)
	}

	metaRaw, err := json.Marshal(meta)
	if err != nil {
		t.Fatal(err)
	}
	itemsRaw, err := json.Marshal(inItems)
	if err != nil {
		t.Fatal(err)
	}
	topOrderRaw, err := json.Marshal(topKeys)
	if err != nil {
		t.Fatal(err)
	}
	inObj := orderedObject{
		{Key: "meta", Raw: metaRaw},
		{Key: itemsField, Raw: itemsRaw},
		{Key: "key_order", Raw: topOrderRaw},
	}
	b, err := json.Marshal(inObj)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func deriveHeadInputsFromGoldenArray(t *testing.T, goldenRaw []byte, computed map[string]bool) []byte {
	t.Helper()
	var rawItems []orderedObject
	if err := json.Unmarshal(goldenRaw, &rawItems); err != nil {
		t.Fatalf("parse golden array: %v", err)
	}
	inItems := make([]orderedObject, 0, len(rawItems))
	for _, item := range rawItems {
		itemKeys := item.keys()
		inItem := make(orderedObject, 0, len(item)+1)
		for _, f := range item {
			if computed[f.Key] {
				continue
			}
			inItem = append(inItem, f)
		}
		ko, err := json.Marshal(itemKeys)
		if err != nil {
			t.Fatal(err)
		}
		inItem = append(inItem, jsonField{Key: "key_order", Raw: ko})
		inItems = append(inItems, inItem)
	}
	itemsRaw, err := json.Marshal(inItems)
	if err != nil {
		t.Fatal(err)
	}
	inObj := orderedObject{
		{Key: "meta", Raw: json.RawMessage(`{}`)},
		{Key: "array_output", Raw: json.RawMessage(`true`)},
		{Key: "items", Raw: itemsRaw},
	}
	b, err := json.Marshal(inObj)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func copyRefInputTensors(t *testing.T, srcPath, dstPath string, traceNames, tensorKeys []string) {
	t.Helper()
	st, err := safetensors.OpenFile(srcPath)
	if err != nil {
		t.Fatalf("open %s: %v", srcPath, err)
	}
	defer st.Close()
	var out []safetensorsF32Tensor
	for _, tn := range traceNames {
		for _, tk := range tensorKeys {
			name := tn + "/" + tk
			ts, err := st.Read(name)
			if err != nil {
				t.Fatalf("read %s from %s: %v", name, srcPath, err)
			}
			f32 := make([]float32, len(ts.Data))
			for i, v := range ts.Data {
				f32[i] = float32(v)
			}
			out = append(out, safetensorsF32Tensor{Name: name, Shape: ts.Shape, Data: f32})
		}
	}
	if err := writeSafetensorsF32(dstPath, map[string]string{"format": "pt"}, out); err != nil {
		t.Fatalf("write %s: %v", dstPath, err)
	}
}

type headCompareResult struct {
	worstDiff float64
	worstCos  float64
	logs      []string
}

func compareHeadGoldenObjects(
	gotRaw, wantRaw []byte,
	itemsField string,
	computed map[string]bool,
	omitItemKeys map[string]bool,
	omitTensorKeys map[string]bool,
	maxDiff, minCos float64,
) (headCompareResult, error) {
	var gotTop, wantTop orderedObject
	if err := json.Unmarshal(gotRaw, &gotTop); err != nil {
		return headCompareResult{}, fmt.Errorf("parse got golden: %w", err)
	}
	if err := json.Unmarshal(wantRaw, &wantTop); err != nil {
		return headCompareResult{}, fmt.Errorf("parse want golden: %w", err)
	}
	if !slices.Equal(gotTop.keys(), wantTop.keys()) {
		return headCompareResult{}, fmt.Errorf("top-level key order mismatch:\n got %v\nwant %v", gotTop.keys(), wantTop.keys())
	}

	var gotItems, wantItems []orderedObject
	for i := range wantTop {
		k := wantTop[i].Key
		if k == itemsField {
			if err := json.Unmarshal(gotTop[i].Raw, &gotItems); err != nil {
				return headCompareResult{}, fmt.Errorf("parse got.%s: %w", k, err)
			}
			if err := json.Unmarshal(wantTop[i].Raw, &wantItems); err != nil {
				return headCompareResult{}, fmt.Errorf("parse want.%s: %w", k, err)
			}
			continue
		}
		if err := compareJSONExact(k, gotTop[i].Raw, wantTop[i].Raw); err != nil {
			return headCompareResult{}, err
		}
	}
	return compareHeadItemSlices(gotItems, wantItems, computed, omitItemKeys, omitTensorKeys, maxDiff, minCos)
}

func compareHeadGoldenArrays(
	gotRaw, wantRaw []byte,
	computed map[string]bool,
	maxDiff, minCos float64,
) (headCompareResult, error) {
	var gotItems, wantItems []orderedObject
	if err := json.Unmarshal(gotRaw, &gotItems); err != nil {
		return headCompareResult{}, fmt.Errorf("parse got array: %w", err)
	}
	if err := json.Unmarshal(wantRaw, &wantItems); err != nil {
		return headCompareResult{}, fmt.Errorf("parse want array: %w", err)
	}
	return compareHeadItemSlices(gotItems, wantItems, computed, nil, nil, maxDiff, minCos)
}

func compareHeadItemSlices(
	gotItems, wantItems []orderedObject,
	computed map[string]bool,
	omitItemKeys map[string]bool,
	omitTensorKeys map[string]bool,
	maxDiff, minCos float64,
) (headCompareResult, error) {
	if len(gotItems) != len(wantItems) {
		return headCompareResult{}, fmt.Errorf("item count = %d, want %d", len(gotItems), len(wantItems))
	}
	res := headCompareResult{worstCos: 1.0}
	for idx := range wantItems {
		gItem := gotItems[idx]
		wItem := make(orderedObject, 0, len(wantItems[idx]))
		for _, f := range wantItems[idx] {
			if !omitItemKeys[f.Key] {
				wItem = append(wItem, f)
			}
		}
		if !slices.Equal(gItem.keys(), wItem.keys()) {
			return res, fmt.Errorf("item %d key order mismatch:\n got %v\nwant %v", idx, gItem.keys(), wItem.keys())
		}
		for fi := range wItem {
			k := wItem[fi].Key
			label := fmt.Sprintf("item[%d].%s", idx, k)
			if !computed[k] {
				if err := compareJSONExact(label, gItem[fi].Raw, wItem[fi].Raw); err != nil {
					return res, err
				}
				continue
			}
			if err := compareComputedHeadField(label, k, gItem[fi].Raw, wItem[fi].Raw, omitTensorKeys, maxDiff, minCos, &res); err != nil {
				return res, err
			}
		}
	}
	return res, nil
}

func compareComputedHeadField(
	label, key string,
	gotRaw, wantRaw json.RawMessage,
	omitTensorKeys map[string]bool,
	maxDiff, minCos float64,
	res *headCompareResult,
) error {
	switch key {
	case "n_tokens":
		var g, w int
		if err := json.Unmarshal(gotRaw, &g); err != nil {
			return fmt.Errorf("%s got: %w", label, err)
		}
		if err := json.Unmarshal(wantRaw, &w); err != nil {
			return fmt.Errorf("%s want: %w", label, err)
		}
		if g != w {
			return fmt.Errorf("%s = %d, want %d", label, g, w)
		}
		res.logs = append(res.logs, fmt.Sprintf("%s: exact match (%d)", label, g))
		return nil

	case "T":
		var g, w float64
		if err := json.Unmarshal(gotRaw, &g); err != nil {
			return fmt.Errorf("%s got: %w", label, err)
		}
		if err := json.Unmarshal(wantRaw, &w); err != nil {
			return fmt.Errorf("%s want: %w", label, err)
		}
		d := math.Abs(g - w)
		res.logs = append(res.logs, fmt.Sprintf("%s: diff=%.3e", label, d))
		if d > 1e-12 {
			return fmt.Errorf("%s = %g, want %g (diff %.3e)", label, g, w, d)
		}
		return nil

	case "drafted_ids":
		var g, w []int
		if err := json.Unmarshal(gotRaw, &g); err != nil {
			return fmt.Errorf("%s got: %w", label, err)
		}
		if err := json.Unmarshal(wantRaw, &w); err != nil {
			return fmt.Errorf("%s want: %w", label, err)
		}
		if !slices.Equal(g, w) {
			return fmt.Errorf("%s = %v, want %v", label, g, w)
		}
		res.logs = append(res.logs, fmt.Sprintf("%s: exact match (%d ids)", label, len(g)))
		return nil

	case "draft_logits_topk", "markov_topk":
		var g, w [][][2]float64
		if err := json.Unmarshal(gotRaw, &g); err != nil {
			return fmt.Errorf("%s got: %w", label, err)
		}
		if err := json.Unmarshal(wantRaw, &w); err != nil {
			return fmt.Errorf("%s want: %w", label, err)
		}
		if len(g) != len(w) {
			return fmt.Errorf("%s len = %d, want %d", label, len(g), len(w))
		}
		var flatG, flatW []float64
		for p := range w {
			if len(g[p]) != len(w[p]) {
				return fmt.Errorf("%s[%d] len = %d, want %d", label, p, len(g[p]), len(w[p]))
			}
			for j := range w[p] {
				if int(g[p][j][0]) != int(w[p][j][0]) {
					return fmt.Errorf("%s[%d][%d] id = %d, want %d", label, p, j, int(g[p][j][0]), int(w[p][j][0]))
				}
				flatG = append(flatG, g[p][j][1])
				flatW = append(flatW, w[p][j][1])
			}
		}
		return checkHeadFloatSlice(label, flatG, flatW, maxDiff, minCos, res)

	case "tensors":
		var gObj, wObjRaw orderedObject
		if err := json.Unmarshal(gotRaw, &gObj); err != nil {
			return fmt.Errorf("%s got: %w", label, err)
		}
		if err := json.Unmarshal(wantRaw, &wObjRaw); err != nil {
			return fmt.Errorf("%s want: %w", label, err)
		}
		wObj := make(orderedObject, 0, len(wObjRaw))
		for _, f := range wObjRaw {
			if !omitTensorKeys[f.Key] {
				wObj = append(wObj, f)
			}
		}
		if !slices.Equal(gObj.keys(), wObj.keys()) {
			return fmt.Errorf("%s key order mismatch:\n got %v\nwant %v", label, gObj.keys(), wObj.keys())
		}
		for i := range wObj {
			var gs, ws headTensorStats
			if err := json.Unmarshal(gObj[i].Raw, &gs); err != nil {
				return fmt.Errorf("%s.%s got: %w", label, wObj[i].Key, err)
			}
			if err := json.Unmarshal(wObj[i].Raw, &ws); err != nil {
				return fmt.Errorf("%s.%s want: %w", label, wObj[i].Key, err)
			}
			if !slices.Equal(gs.Shape, ws.Shape) {
				return fmt.Errorf("%s.%s shape = %v, want %v", label, wObj[i].Key, gs.Shape, ws.Shape)
			}
			gVec := append([]float64{gs.Mean, gs.Std, gs.Min, gs.Max}, gs.First8...)
			wVec := append([]float64{ws.Mean, ws.Std, ws.Min, ws.Max}, ws.First8...)
			if err := checkHeadFloatSlice(label+"."+wObj[i].Key, gVec, wVec, maxDiff, minCos, res); err != nil {
				return err
			}
		}
		return nil

	default:
		// 1D or 2D float slices (logits, probs, p, confidence_logits, *_pos0_first64).
		var g1, w1 []float64
		if err := json.Unmarshal(wantRaw, &w1); err == nil {
			if err := json.Unmarshal(gotRaw, &g1); err != nil {
				return fmt.Errorf("%s got: %w", label, err)
			}
			return checkHeadFloatSlice(label, g1, w1, maxDiff, minCos, res)
		}
		var g2, w2 [][]float64
		if err := json.Unmarshal(wantRaw, &w2); err == nil {
			if err := json.Unmarshal(gotRaw, &g2); err != nil {
				return fmt.Errorf("%s got: %w", label, err)
			}
			if len(g2) != len(w2) {
				return fmt.Errorf("%s rows = %d, want %d", label, len(g2), len(w2))
			}
			var flatG, flatW []float64
			for r := range w2 {
				if len(g2[r]) != len(w2[r]) {
					return fmt.Errorf("%s[%d] len = %d, want %d", label, r, len(g2[r]), len(w2[r]))
				}
				flatG = append(flatG, g2[r]...)
				flatW = append(flatW, w2[r]...)
			}
			return checkHeadFloatSlice(label, flatG, flatW, maxDiff, minCos, res)
		}
		return fmt.Errorf("%s: unsupported computed JSON shape", label)
	}
}

func checkHeadFloatSlice(label string, got, want []float64, maxDiff, minCos float64, res *headCompareResult) error {
	if len(got) != len(want) {
		return fmt.Errorf("%s len = %d, want %d", label, len(got), len(want))
	}
	var worst float64
	for i := range want {
		d := math.Abs(got[i] - want[i])
		if math.IsNaN(d) || math.IsInf(d, 0) {
			return fmt.Errorf("%s[%d]: non-finite diff (got=%v want=%v)", label, i, got[i], want[i])
		}
		worst = max(worst, d)
	}
	cos := cosineSimNoFMA(got, want)
	res.worstDiff = max(res.worstDiff, worst)
	if cos < res.worstCos {
		res.worstCos = cos
	}
	res.logs = append(res.logs, fmt.Sprintf("%s: max_abs_diff=%.3e cosine=%.10f", label, worst, cos))
	if worst > maxDiff || cos < minCos {
		return fmt.Errorf("%s exceeded bar: max_abs_diff=%.3e (limit %.0e), cosine=%.10f (min %.5f)",
			label, worst, maxDiff, cos, minCos)
	}
	return nil
}

func compareJSONExact(label string, gotRaw, wantRaw json.RawMessage) error {
	var gVal, wVal any
	if err := json.Unmarshal(gotRaw, &gVal); err != nil {
		return fmt.Errorf("%s got: %w", label, err)
	}
	if err := json.Unmarshal(wantRaw, &wVal); err != nil {
		return fmt.Errorf("%s want: %w", label, err)
	}
	gb, err := json.Marshal(gVal)
	if err != nil {
		return err
	}
	wb, err := json.Marshal(wVal)
	if err != nil {
		return err
	}
	if !bytes.Equal(gb, wb) {
		return fmt.Errorf("%s passthrough mismatch:\n got %s\nwant %s", label, truncateForLog(gb), truncateForLog(wb))
	}
	// If both are JSON objects, verify nested key order too.
	if bytes.HasPrefix(bytes.TrimSpace(wantRaw), []byte("{")) {
		var gObj, wObj orderedObject
		if err := json.Unmarshal(gotRaw, &gObj); err == nil {
			if err := json.Unmarshal(wantRaw, &wObj); err == nil {
				if !slices.Equal(gObj.keys(), wObj.keys()) {
					return fmt.Errorf("%s nested key order mismatch:\n got %v\nwant %v", label, gObj.keys(), wObj.keys())
				}
				for i := range wObj {
					if err := compareJSONExact(label+"."+wObj[i].Key, gObj[i].Raw, wObj[i].Raw); err != nil {
						return err
					}
				}
			}
		}
	}
	return nil
}

func truncateForLog(b []byte) string {
	s := string(b)
	if len(s) > 200 {
		return s[:200] + "..."
	}
	return s
}

func compareSafetensorsFiles(gotPath, wantPath string, omitSuffixes map[string]bool, maxDiff, minCos float64) error {
	gStore, err := safetensors.OpenFile(gotPath)
	if err != nil {
		return fmt.Errorf("open got safetensors %s: %w", gotPath, err)
	}
	defer gStore.Close()
	wStore, err := safetensors.OpenFile(wantPath)
	if err != nil {
		return fmt.Errorf("open want safetensors %s: %w", wantPath, err)
	}
	defer wStore.Close()

	gNames := gStore.Names()
	var wNames []string
	for _, name := range wStore.Names() {
		if _, suf, ok := strings.Cut(name, "/"); ok && omitSuffixes[suf] {
			continue
		}
		wNames = append(wNames, name)
	}
	if !slices.Equal(gNames, wNames) {
		return fmt.Errorf("safetensors names mismatch:\n got %v\nwant %v", gNames, wNames)
	}
	var res headCompareResult
	res.worstCos = 1.0
	for _, name := range wNames {
		if strings.HasPrefix(name, "__") {
			continue
		}
		gt, err := gStore.Read(name)
		if err != nil {
			return fmt.Errorf("read got %s: %w", name, err)
		}
		wt, err := wStore.Read(name)
		if err != nil {
			return fmt.Errorf("read want %s: %w", name, err)
		}
		if !slices.Equal(gt.Shape, wt.Shape) {
			return fmt.Errorf("safetensors %s shape = %v, want %v", name, gt.Shape, wt.Shape)
		}
		if err := checkHeadFloatSlice("safetensors:"+name, gt.Data, wt.Data, maxDiff, minCos, &res); err != nil {
			return err
		}
	}
	return nil
}
