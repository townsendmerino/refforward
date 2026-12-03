package main

import (
	"archive/zip"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// TestAudioAgainstGoinferGoldens regenerates every tracked, reproducible audio
// golden in goinfer from an inputs archive/file derived directly from the
// committed goinfer golden, runs `refforward audio`, and verifies:
//  1. zip member lists/order (or JSON keys/order) and nested meta.json key
//     order match the committed golden exactly,
//  2. passthrough members and metadata values are identical, and
//  3. computed numbers match within each model's anchor bar (1e-5 and cosine
//     >= 0.99999, with docs/anchors.md float32 bars 2e-4 for whisper-tiny-rand
//     encoder and 5e-5 for whisper-tiny-rand decoder logits).
func TestAudioAgainstGoinferGoldens(t *testing.T) {
	goinferRoot := requireGoinferDir(t)

	t.Run("whisper_tiny_encoder", func(t *testing.T) {
		goldenPath := filepath.Join(goinferRoot, "testdata", "whisper-tiny-rand", "golden.zip")
		wantOrder, wantMembers := readOrderedZip(t, goldenPath)

		computed := map[string]audioQuantity{
			"clip6s5.enc.f32": aqtyEnc,
			"clip25s.enc.f32": aqtyEnc,
		}
		inZip := buildZipInputsFromGolden(t, wantOrder, wantMembers, computed, nil, 0, false)
		dir := t.TempDir()
		inPath := filepath.Join(dir, "inputs.zip")
		outPath := filepath.Join(dir, "golden.zip")
		if err := os.WriteFile(inPath, inZip, 0o644); err != nil {
			t.Fatal(err)
		}

		ckpt := filepath.Join("..", "..", "testdata", "whisper-tiny-rand")
		var stderr bytes.Buffer
		if err := runAudio([]string{"-ckpt", ckpt, "-inputs", inPath, "-out", outPath, "-emit", "enc.f32=enc"}, &stderr); err != nil {
			t.Fatalf("runAudio: %v\n%s", err, stderr.String())
		}

		gotOrder, gotMembers := readOrderedZip(t, outPath)
		bars := map[string]float64{
			"clip6s5.enc.f32": 2e-4, // docs/anchors.md: golden is 1.909e-5 from HF float64
			"clip25s.enc.f32": 2e-4, // docs/anchors.md: golden is 1.159e-4 from HF float64
		}
		logs, err := compareAudioZipGoldens(gotOrder, gotMembers, wantOrder, wantMembers, computed, nil, bars)
		for _, line := range logs {
			t.Logf("whisper_tiny_encoder: %s", line)
		}
		if err != nil {
			t.Fatal(err)
		}
	})

	t.Run("whisper_tiny_decoder", func(t *testing.T) {
		encGoldenPath := filepath.Join(goinferRoot, "testdata", "whisper-tiny-rand", "golden.zip")
		_, encMembers := readOrderedZip(t, encGoldenPath)
		decGoldenPath := filepath.Join(goinferRoot, "testdata", "whisper-tiny-rand", "dec_golden.zip")
		wantOrder, wantMembers := readOrderedZip(t, decGoldenPath)

		var greedy6 []int
		if err := json.Unmarshal(wantMembers["clip6s5.greedy.json"], &greedy6); err != nil {
			t.Fatalf("parse clip6s5.greedy.json: %v", err)
		}

		computed := map[string]audioQuantity{
			"clip6s5.logits.f32":  aqtyLogits,
			"clip6s5.greedy.json": aqtyGreedy,
			"clip25s.logits.f32":  aqtyLogits,
			"clip25s.greedy.json": aqtyGreedy,
		}
		computedCaseFields := map[string]audioQuantity{
			"logit_rms":    aqtyLogitRMS,
			"logit_absmax": aqtyLogitAbsMax,
		}
		extraInputs := []zipMember{
			{Name: "clip6s5.enc.f32", Data: encMembers["clip6s5.enc.f32"]},
			{Name: "clip25s.enc.f32", Data: encMembers["clip25s.enc.f32"]},
		}
		inZip := buildZipInputsFromGoldenWithExtra(t, wantOrder, wantMembers, computed, computedCaseFields, len(greedy6), true, extraInputs)

		dir := t.TempDir()
		inPath := filepath.Join(dir, "inputs.zip")
		outPath := filepath.Join(dir, "dec_golden.zip")
		if err := os.WriteFile(inPath, inZip, 0o644); err != nil {
			t.Fatal(err)
		}

		ckpt := filepath.Join("..", "..", "testdata", "whisper-tiny-rand")
		var stderr bytes.Buffer
		args := []string{
			"-ckpt", ckpt,
			"-kind", "whisper_decoder",
			"-inputs", inPath,
			"-out", outPath,
			"-emit", "logits.f32=logits,greedy.json=greedy,logit_rms=logit_rms,logit_absmax=logit_absmax",
		}
		if err := runAudio(args, &stderr); err != nil {
			t.Fatalf("runAudio: %v\n%s", err, stderr.String())
		}

		gotOrder, gotMembers := readOrderedZip(t, outPath)
		bars := map[string]float64{
			"clip6s5.logits.f32": 5e-5, // docs/anchors.md: golden is 2.590e-5 from HF float64
			"clip25s.logits.f32": 5e-5, // docs/anchors.md: golden is 2.478e-5 from HF float64
			"logit_rms":          5e-5,
			"logit_absmax":       5e-5,
		}
		logs, err := compareAudioZipGoldens(gotOrder, gotMembers, wantOrder, wantMembers, computed, computedCaseFields, bars)
		for _, line := range logs {
			t.Logf("whisper_tiny_decoder: %s", line)
		}
		if err != nil {
			t.Fatal(err)
		}
	})

	t.Run("qwen3asr_tiny", func(t *testing.T) {
		goldenPath := filepath.Join(goinferRoot, "testdata", "qwen3asr-tiny", "golden.zip")
		wantOrder, wantMembers := readOrderedZip(t, goldenPath)

		var textCont []int
		if err := json.Unmarshal(wantMembers["text.cont.json"], &textCont); err != nil {
			t.Fatalf("parse text.cont.json: %v", err)
		}

		computed := map[string]audioQuantity{
			"clip2s.tower.f32":   aqtyTower,
			"clip2s.out.f32":     aqtyOut,
			"clip5s3.tower.f32":  aqtyTower,
			"clip5s3.out.f32":    aqtyOut,
			"clip7s.tower.f32":   aqtyTower,
			"clip7s.out.f32":     aqtyOut,
			"text.logits.f32":    aqtyTextLogits,
			"text.cont.json":     aqtyTextCont,
			"clip2s.logits.f32":  aqtyClipLogits,
			"clip2s.cont.json":   aqtyClipCont,
			"clip5s3.logits.f32": aqtyClipLogits,
			"clip5s3.cont.json":  aqtyClipCont,
			"clip7s.logits.f32":  aqtyClipLogits,
			"clip7s.cont.json":   aqtyClipCont,
		}
		inZip := buildZipInputsFromGolden(t, wantOrder, wantMembers, computed, nil, len(textCont), true)
		dir := t.TempDir()
		inPath := filepath.Join(dir, "inputs.zip")
		outPath := filepath.Join(dir, "golden.zip")
		if err := os.WriteFile(inPath, inZip, 0o644); err != nil {
			t.Fatal(err)
		}

		ckpt := filepath.Join("..", "..", "testdata", "qwen3asr-tiny")
		var stderr bytes.Buffer
		args := []string{
			"-ckpt", ckpt,
			"-inputs", inPath,
			"-out", outPath,
			"-emit", "tower.f32=tower,out.f32=out,text.logits.f32=text_logits,text.cont.json=text_cont,logits.f32=clip_logits,cont.json=clip_cont",
		}
		if err := runAudio(args, &stderr); err != nil {
			t.Fatalf("runAudio: %v\n%s", err, stderr.String())
		}

		gotOrder, gotMembers := readOrderedZip(t, outPath)
		logs, err := compareAudioZipGoldens(gotOrder, gotMembers, wantOrder, wantMembers, computed, nil, nil)
		for _, line := range logs {
			t.Logf("qwen3asr_tiny: %s", line)
		}
		if err != nil {
			t.Fatal(err)
		}
	})

	t.Run("gemma4_audio_tiny", func(t *testing.T) {
		goldenPath := filepath.Join(goinferRoot, "testdata", "gemma4-audio-tiny", "golden.json.gz")
		wantTop := readOrderedGolden(t, goldenPath)

		emitStr := "n_soft=n_soft,sub=sub,blocks=blocks,tower=tower,embed=embed"
		specs, err := parseAudioEmitSpec(emitStr)
		if err != nil {
			t.Fatal(err)
		}
		inBytes := buildGemma4AudioInputsFromGolden(t, wantTop, specs)

		dir := t.TempDir()
		inPath := filepath.Join(dir, "inputs.json")
		outPath := filepath.Join(dir, "golden.json.gz")
		if err := os.WriteFile(inPath, inBytes, 0o644); err != nil {
			t.Fatal(err)
		}

		ckpt := filepath.Join("..", "..", "testdata", "gemma4-audio-tiny")
		var stderr bytes.Buffer
		if err := runAudio([]string{"-ckpt", ckpt, "-inputs", inPath, "-out", outPath, "-emit", emitStr}, &stderr); err != nil {
			t.Fatalf("runAudio: %v\n%s", err, stderr.String())
		}

		gotTop := readOrderedGolden(t, outPath)
		computedQty := make(map[string]audioQuantity, len(specs))
		for _, sp := range specs {
			computedQty[sp.Name] = sp.Quantity
		}
		logs, err := compareAudioJSONGoldens(gotTop, wantTop, computedQty, nil)
		for _, line := range logs {
			t.Logf("gemma4_audio_tiny: %s", line)
		}
		if err != nil {
			t.Fatal(err)
		}
	})
}

// TestAudioGoldenComparatorFailsOnDiff verifies that perturbing a computed
// output, member/key order, or passthrough data is caught as a failure for
// both JSON (`gemma4_audio`) and ZIP (`qwen3_asr`, `whisper_decoder`) goldens.
func TestAudioGoldenComparatorFailsOnDiff(t *testing.T) {
	t.Parallel()

	t.Run("json_gemma4_audio", func(t *testing.T) {
		t.Parallel()
		goldenPath := filepath.Join("..", "..", "testdata", "gemma4-audio-tiny", "golden.json.gz")
		wantTop := readOrderedGolden(t, goldenPath)
		emitStr := defaultAudioEmit(akindGemma4Audio)
		specs, err := parseAudioEmitSpec(emitStr)
		if err != nil {
			t.Fatal(err)
		}
		inBytes := buildGemma4AudioInputsFromGolden(t, wantTop, specs)

		dir := t.TempDir()
		inPath := filepath.Join(dir, "in.json")
		outPath := filepath.Join(dir, "out.json.gz")
		if err := os.WriteFile(inPath, inBytes, 0o644); err != nil {
			t.Fatal(err)
		}
		ckpt := filepath.Join("..", "..", "testdata", "gemma4-audio-tiny")
		var stderr bytes.Buffer
		if err := runAudio([]string{"-ckpt", ckpt, "-inputs", inPath, "-out", outPath}, &stderr); err != nil {
			t.Fatalf("runAudio: %v", err)
		}
		gotTop := readOrderedGolden(t, outPath)
		computedQty := make(map[string]audioQuantity, len(specs))
		for _, sp := range specs {
			computedQty[sp.Name] = sp.Quantity
		}
		if _, err := compareAudioJSONGoldens(gotTop, wantTop, computedQty, nil); err != nil {
			t.Fatalf("unperturbed output failed: %v", err)
		}

		// 1. Perturb a computed float vector beyond 1e-5.
		badVal := append(orderedObject(nil), gotTop...)
		rawEmb, _ := badVal.get("embed")
		var vals []float64
		if err := json.Unmarshal(rawEmb, &vals); err != nil {
			t.Fatal(err)
		}
		vals[0] += 1e-3
		mutRaw, _ := json.Marshal(vals)
		badVal.set("embed", mutRaw)
		if _, err := compareAudioJSONGoldens(badVal, wantTop, computedQty, nil); err == nil || !strings.Contains(err.Error(), "max_abs_diff") {
			t.Fatalf("perturbed output: err = %v, want max_abs_diff failure", err)
		}

		// 2. Swap two top-level keys to perturb key order.
		badOrder := append(orderedObject(nil), gotTop...)
		badOrder[0], badOrder[1] = badOrder[1], badOrder[0]
		if _, err := compareAudioJSONGoldens(badOrder, wantTop, computedQty, nil); err == nil || !strings.Contains(err.Error(), "keys =") {
			t.Fatalf("perturbed key order: err = %v, want key order failure", err)
		}

		// 3. Perturb a passthrough metadata field.
		badMeta := append(orderedObject(nil), gotTop...)
		badMeta.set("attn_implementation", json.RawMessage(`"eager"`))
		if _, err := compareAudioJSONGoldens(badMeta, wantTop, computedQty, nil); err == nil || !strings.Contains(err.Error(), "passthrough") {
			t.Fatalf("perturbed passthrough: err = %v, want passthrough mismatch", err)
		}
	})

	t.Run("zip_qwen3asr", func(t *testing.T) {
		t.Parallel()
		goldenPath := filepath.Join("..", "..", "testdata", "qwen3asr-tiny", "golden.zip")
		wantOrder, wantMembers := readOrderedZip(t, goldenPath)
		computed := map[string]audioQuantity{
			"clip2s.tower.f32":   aqtyTower,
			"clip2s.out.f32":     aqtyOut,
			"clip5s3.tower.f32":  aqtyTower,
			"clip5s3.out.f32":    aqtyOut,
			"clip7s.tower.f32":   aqtyTower,
			"clip7s.out.f32":     aqtyOut,
			"text.logits.f32":    aqtyTextLogits,
			"text.cont.json":     aqtyTextCont,
			"clip2s.logits.f32":  aqtyClipLogits,
			"clip2s.cont.json":   aqtyClipCont,
			"clip5s3.logits.f32": aqtyClipLogits,
			"clip5s3.cont.json":  aqtyClipCont,
			"clip7s.logits.f32":  aqtyClipLogits,
			"clip7s.cont.json":   aqtyClipCont,
		}
		inZip := buildZipInputsFromGolden(t, wantOrder, wantMembers, computed, nil, 8, true)
		dir := t.TempDir()
		inPath := filepath.Join(dir, "in.zip")
		outPath := filepath.Join(dir, "out.zip")
		if err := os.WriteFile(inPath, inZip, 0o644); err != nil {
			t.Fatal(err)
		}
		ckpt := filepath.Join("..", "..", "testdata", "qwen3asr-tiny")
		var stderr bytes.Buffer
		if err := runAudio([]string{"-ckpt", ckpt, "-inputs", inPath, "-out", outPath}, &stderr); err != nil {
			t.Fatalf("runAudio: %v", err)
		}
		gotOrder, gotMembers := readOrderedZip(t, outPath)
		if _, err := compareAudioZipGoldens(gotOrder, gotMembers, wantOrder, wantMembers, computed, nil, nil); err != nil {
			t.Fatalf("unperturbed zip failed: %v", err)
		}

		// 1. Perturb a computed float32 tensor.
		badTensor := copyMemberMap(gotMembers)
		vals, err := decodeF32LE(badTensor["clip2s.out.f32"])
		if err != nil {
			t.Fatal(err)
		}
		vals[0] += 1e-3
		badTensor["clip2s.out.f32"] = encodeF32LE(vals)
		if _, err := compareAudioZipGoldens(gotOrder, badTensor, wantOrder, wantMembers, computed, nil, nil); err == nil || !strings.Contains(err.Error(), "max_abs_diff") {
			t.Fatalf("perturbed tensor: err = %v, want max_abs_diff failure", err)
		}

		// 2. Perturb a greedy continuation token.
		badCont := copyMemberMap(gotMembers)
		badCont["clip2s.cont.json"] = []byte(`[0,0,0,0,0,0,0,0]`)
		if _, err := compareAudioZipGoldens(gotOrder, badCont, wantOrder, wantMembers, computed, nil, nil); err == nil || !strings.Contains(err.Error(), "clip2s.cont.json") {
			t.Fatalf("perturbed continuation: err = %v, want clip2s.cont.json failure", err)
		}

		// 3. Perturb zip member order.
		badOrder := slices.Clone(gotOrder)
		badOrder[0], badOrder[1] = badOrder[1], badOrder[0]
		if _, err := compareAudioZipGoldens(badOrder, gotMembers, wantOrder, wantMembers, computed, nil, nil); err == nil || !strings.Contains(err.Error(), "members =") {
			t.Fatalf("perturbed member order: err = %v, want member order failure", err)
		}

		// 4. Perturb a passthrough binary member.
		badPass := copyMemberMap(gotMembers)
		mutMask := slices.Clone(badPass["clip2s.mask.u8"])
		mutMask[0] ^= 1
		badPass["clip2s.mask.u8"] = mutMask
		if _, err := compareAudioZipGoldens(gotOrder, badPass, wantOrder, wantMembers, computed, nil, nil); err == nil || !strings.Contains(err.Error(), "passthrough") {
			t.Fatalf("perturbed passthrough: err = %v, want passthrough mismatch", err)
		}
	})
}

func copyMemberMap(src map[string][]byte) map[string][]byte {
	dst := make(map[string][]byte, len(src))
	maps.Copy(dst, src)
	return dst
}

func readOrderedZip(t *testing.T, path string) ([]string, map[string][]byte) {
	t.Helper()
	zr, err := zip.OpenReader(path)
	if err != nil {
		t.Fatalf("open zip %s: %v", path, err)
	}
	defer zr.Close()
	order := make([]string, 0, len(zr.File))
	members := make(map[string][]byte, len(zr.File))
	for _, f := range zr.File {
		if f.Method != zip.Deflate {
			t.Fatalf("%s member %q: compress method = %d, want Deflate (%d)", path, f.Name, f.Method, zip.Deflate)
		}
		rc, err := f.Open()
		if err != nil {
			t.Fatalf("open %s/%s: %v", path, f.Name, err)
		}
		b, err := io.ReadAll(rc)
		_ = rc.Close()
		if err != nil {
			t.Fatalf("read %s/%s: %v", path, f.Name, err)
		}
		order = append(order, f.Name)
		members[f.Name] = b
	}
	return order, members
}

func buildZipInputsFromGolden(t *testing.T, wantOrder []string, wantMembers map[string][]byte, computed map[string]audioQuantity, computedCaseFields map[string]audioQuantity, nNew int, hasNNew bool) []byte {
	t.Helper()
	return buildZipInputsFromGoldenWithExtra(t, wantOrder, wantMembers, computed, computedCaseFields, nNew, hasNNew, nil)
}

func buildZipInputsFromGoldenWithExtra(t *testing.T, wantOrder []string, wantMembers map[string][]byte, computed map[string]audioQuantity, computedCaseFields map[string]audioQuantity, nNew int, hasNNew bool, extra []zipMember) []byte {
	t.Helper()
	metaRaw, ok := wantMembers["meta.json"]
	if !ok {
		t.Fatal("golden zip missing meta.json")
	}
	var meta orderedObject
	if err := json.Unmarshal(metaRaw, &meta); err != nil {
		t.Fatalf("parse golden meta.json: %v", err)
	}

	if len(computedCaseFields) > 0 {
		casesRaw, ok := meta.get("cases")
		if !ok {
			t.Fatal("golden meta.json missing cases")
		}
		var cases []orderedObject
		if err := json.Unmarshal(casesRaw, &cases); err != nil {
			t.Fatalf("parse golden meta.cases: %v", err)
		}
		stripped := make([]orderedObject, 0, len(cases))
		for _, cObj := range cases {
			var keep orderedObject
			for _, f := range cObj {
				if _, drop := computedCaseFields[f.Key]; !drop {
					keep = append(keep, f)
				}
			}
			stripped = append(stripped, keep)
		}
		strippedRaw, err := json.Marshal(stripped)
		if err != nil {
			t.Fatal(err)
		}
		meta.set("cases", strippedRaw)
	}

	metaBytes, err := json.Marshal(meta)
	if err != nil {
		t.Fatal(err)
	}
	orderBytes, err := json.Marshal(wantOrder)
	if err != nil {
		t.Fatal(err)
	}
	manifest := orderedObject{{Key: "meta", Raw: metaBytes}}
	if hasNNew {
		nb, err := json.Marshal(nNew)
		if err != nil {
			t.Fatal(err)
		}
		manifest = append(manifest, jsonField{Key: "n_new", Raw: nb})
	}
	manifest = append(manifest, jsonField{Key: "member_order", Raw: orderBytes})
	manifestBytes, err := json.Marshal(manifest)
	if err != nil {
		t.Fatal(err)
	}

	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	writeEntry := func(name string, data []byte) {
		w, err := zw.CreateHeader(&zip.FileHeader{Name: name, Method: zip.Deflate})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write(data); err != nil {
			t.Fatal(err)
		}
	}
	writeEntry("inputs.json", manifestBytes)
	for _, name := range wantOrder {
		if name == "meta.json" {
			continue
		}
		if _, isComp := computed[name]; isComp {
			continue
		}
		writeEntry(name, wantMembers[name])
	}
	for _, em := range extra {
		writeEntry(em.Name, em.Data)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func buildGemma4AudioInputsFromGolden(t *testing.T, wantTop orderedObject, specs []audioEmitSpec) []byte {
	t.Helper()
	computed := make(map[string]bool, len(specs))
	emitNames := make([]string, len(specs))
	for i, sp := range specs {
		computed[sp.Name] = true
		emitNames[i] = sp.Name
	}
	var meta orderedObject
	for _, f := range wantTop {
		if !computed[f.Key] {
			meta = append(meta, f)
		}
	}
	metaRaw, err := json.Marshal(meta)
	if err != nil {
		t.Fatal(err)
	}
	inTop := orderedObject{{Key: "meta", Raw: metaRaw}}
	defaultOrder := append(meta.keys(), emitNames...)
	if !slices.Equal(defaultOrder, wantTop.keys()) {
		orderRaw, _ := json.Marshal(wantTop.keys())
		inTop = append(inTop, jsonField{Key: "key_order", Raw: orderRaw})
	}
	inBytes, err := json.Marshal(inTop)
	if err != nil {
		t.Fatal(err)
	}
	return inBytes
}

func compareAudioZipGoldens(
	gotOrder []string, gotMembers map[string][]byte,
	wantOrder []string, wantMembers map[string][]byte,
	computed map[string]audioQuantity,
	computedCaseFields map[string]audioQuantity,
	bars map[string]float64,
) ([]string, error) {
	const (
		defaultMaxDiff = 1e-5
		minCos         = 0.99999
	)
	if !slices.Equal(gotOrder, wantOrder) {
		return nil, fmt.Errorf("zip members = %v, want %v", gotOrder, wantOrder)
	}

	barFor := func(name string) float64 {
		if b, ok := bars[name]; ok {
			return b
		}
		return defaultMaxDiff
	}

	var logs []string
	for _, name := range wantOrder {
		gBytes := gotMembers[name]
		wBytes := wantMembers[name]

		if name == "meta.json" {
			var gMeta, wMeta orderedObject
			if err := json.Unmarshal(gBytes, &gMeta); err != nil {
				return logs, fmt.Errorf("got meta.json: %w", err)
			}
			if err := json.Unmarshal(wBytes, &wMeta); err != nil {
				return logs, fmt.Errorf("want meta.json: %w", err)
			}
			if !slices.Equal(gMeta.keys(), wMeta.keys()) {
				return logs, fmt.Errorf("meta.json keys = %v, want %v", gMeta.keys(), wMeta.keys())
			}
			for _, wf := range wMeta {
				gr, _ := gMeta.get(wf.Key)
				if wf.Key != "cases" || len(computedCaseFields) == 0 {
					if !jsonRawDeepEqual(gr, wf.Raw) {
						return logs, fmt.Errorf("meta.json passthrough %q mismatch", wf.Key)
					}
					continue
				}
				var gCases, wCases []orderedObject
				if err := json.Unmarshal(gr, &gCases); err != nil {
					return logs, fmt.Errorf("got meta.cases: %w", err)
				}
				if err := json.Unmarshal(wf.Raw, &wCases); err != nil {
					return logs, fmt.Errorf("want meta.cases: %w", err)
				}
				if len(gCases) != len(wCases) {
					return logs, fmt.Errorf("meta.cases len = %d, want %d", len(gCases), len(wCases))
				}
				for i := range wCases {
					if !slices.Equal(gCases[i].keys(), wCases[i].keys()) {
						return logs, fmt.Errorf("meta.cases[%d] keys = %v, want %v", i, gCases[i].keys(), wCases[i].keys())
					}
					for j := range wCases[i] {
						k := wCases[i][j].Key
						if _, isComp := computedCaseFields[k]; !isComp {
							if !jsonRawDeepEqual(gCases[i][j].Raw, wCases[i][j].Raw) {
								return logs, fmt.Errorf("meta.cases[%d].%s passthrough mismatch", i, k)
							}
							continue
						}
						var gv, wv float64
						if err := json.Unmarshal(gCases[i][j].Raw, &gv); err != nil {
							return logs, fmt.Errorf("got meta.cases[%d].%s: %w", i, k, err)
						}
						if err := json.Unmarshal(wCases[i][j].Raw, &wv); err != nil {
							return logs, fmt.Errorf("want meta.cases[%d].%s: %w", i, k, err)
						}
						d := math.Abs(gv - wv)
						bar := barFor(k)
						logs = append(logs, fmt.Sprintf("meta.cases[%d].%s diff=%.3e", i, k, d))
						if d > bar {
							return logs, fmt.Errorf("meta.cases[%d].%s diff = %.3e > %.1e (got=%.9g want=%.9g)", i, k, d, bar, gv, wv)
						}
					}
				}
			}
			continue
		}

		qty, isComp := computed[name]
		if !isComp {
			if !bytes.Equal(gBytes, wBytes) {
				return logs, fmt.Errorf("passthrough member %q byte mismatch (got %d B, want %d B)", name, len(gBytes), len(wBytes))
			}
			continue
		}

		switch qty {
		case aqtyGreedy, aqtyTextCont, aqtyClipCont:
			var gIDs, wIDs []int
			if err := json.Unmarshal(gBytes, &gIDs); err != nil {
				return logs, fmt.Errorf("got %s: %w", name, err)
			}
			if err := json.Unmarshal(wBytes, &wIDs); err != nil {
				return logs, fmt.Errorf("want %s: %w", name, err)
			}
			if !slices.Equal(gIDs, wIDs) {
				return logs, fmt.Errorf("%s = %v, want %v", name, gIDs, wIDs)
			}
			logs = append(logs, fmt.Sprintf("%s exact match (%d tokens)", name, len(gIDs)))
		case aqtyEnc, aqtyLogits, aqtyTower, aqtyOut, aqtyEmbeds, aqtyTextLogits, aqtyClipLogits:
			g, err := decodeF32LE(gBytes)
			if err != nil {
				return logs, fmt.Errorf("got %s: %w", name, err)
			}
			w, err := decodeF32LE(wBytes)
			if err != nil {
				return logs, fmt.Errorf("want %s: %w", name, err)
			}
			if len(g) != len(w) {
				return logs, fmt.Errorf("%s len = %d, want %d", name, len(g), len(w))
			}
			d := maxAbs(g, w)
			c := cosineSim(g, w)
			bar := barFor(name)
			logs = append(logs, fmt.Sprintf("%s cos=%.12f max_abs_diff=%.3e", name, c, d))
			if d > bar {
				return logs, fmt.Errorf("%s max_abs_diff = %.3e > %.1e (cos=%.12f)", name, d, bar, c)
			}
			if c < minCos {
				return logs, fmt.Errorf("%s cosine = %.12f < %.5f", name, c, minCos)
			}
		default:
			return logs, fmt.Errorf("unhandled computed zip quantity %q for %s", qty, name)
		}
	}
	return logs, nil
}

func compareAudioJSONGoldens(gotTop, wantTop orderedObject, computedQty map[string]audioQuantity, fieldMaxDiff map[string]float64) ([]string, error) {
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
		logs = append(logs, fmt.Sprintf("%s cos=%.12f max_abs_diff=%.3e", label, c, d))
		if d > bar {
			return fmt.Errorf("%s max_abs_diff = %.3e > %.1e (cos=%.12f)", label, d, bar, c)
		}
		if c < minCos {
			return fmt.Errorf("%s cosine = %.12f < %.5f", label, c, minCos)
		}
		return nil
	}

	for _, wf := range wantTop {
		gr, _ := gotTop.get(wf.Key)
		qty, isComp := computedQty[wf.Key]
		if !isComp {
			if !jsonRawDeepEqual(gr, wf.Raw) {
				return logs, fmt.Errorf("passthrough %q mismatch", wf.Key)
			}
			continue
		}
		bar := maxDiffFor(wf.Key)
		switch qty {
		case aqtyNSoft:
			var g, w int
			if err := json.Unmarshal(gr, &g); err != nil {
				return logs, fmt.Errorf("%s got: %w", wf.Key, err)
			}
			if err := json.Unmarshal(wf.Raw, &w); err != nil {
				return logs, fmt.Errorf("%s want: %w", wf.Key, err)
			}
			if g != w {
				return logs, fmt.Errorf("%s = %d, want %d", wf.Key, g, w)
			}
		case aqtySub, aqtyTower, aqtyEmbed:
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
		case aqtyBlocks:
			var g, w [][]float64
			if err := json.Unmarshal(gr, &g); err != nil {
				return logs, fmt.Errorf("%s got: %w", wf.Key, err)
			}
			if err := json.Unmarshal(wf.Raw, &w); err != nil {
				return logs, fmt.Errorf("%s want: %w", wf.Key, err)
			}
			if len(g) != len(w) {
				return logs, fmt.Errorf("%s len = %d, want %d", wf.Key, len(g), len(w))
			}
			for i := range w {
				if err := checkVec(fmt.Sprintf("%s[%d]", wf.Key, i), g[i], w[i], bar); err != nil {
					return logs, err
				}
			}
		default:
			return logs, fmt.Errorf("unhandled computed JSON quantity %q for %s", qty, wf.Key)
		}
	}
	return logs, nil
}
