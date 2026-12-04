package main

import (
	"archive/zip"
	"bytes"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestAudioRequiresFlags(t *testing.T) {
	t.Parallel()
	var stderr bytes.Buffer
	if err := runAudio([]string{"-ckpt", "x"}, &stderr); err == nil || !strings.Contains(err.Error(), "required") {
		t.Fatalf("runAudio without -inputs/-out: err = %v, want required-flags error", err)
	}
	if err := runAudio([]string{"-inputs", "i", "-out", "o"}, &stderr); err == nil || !strings.Contains(err.Error(), "required") {
		t.Fatalf("runAudio without -ckpt: err = %v, want required-flags error", err)
	}
	if err := runAudio([]string{"-ckpt", "x", "-kind", "bogus", "-inputs", "i", "-out", "o"}, &stderr); err == nil || !strings.Contains(err.Error(), "unknown -kind") {
		t.Fatalf("runAudio with unknown -kind: err = %v, want unknown -kind error", err)
	}
	if err := runAudio([]string{"-ckpt", "x", "-kind", "whisper", "-inputs", "i", "-out", "o", "-emit", ""}, &stderr); err == nil || !strings.Contains(err.Error(), "at least one") {
		t.Fatalf("runAudio with empty -emit: err = %v, want empty -emit error", err)
	}
}

func TestParseAudioEmitSpec(t *testing.T) {
	t.Parallel()

	t.Run("valid", func(t *testing.T) {
		got, err := parseAudioEmitSpec(" tower.f32 = tower , out.f32 = out , text.logits.f32 = text_logits ")
		if err != nil {
			t.Fatalf("parseAudioEmitSpec: %v", err)
		}
		want := []audioEmitSpec{
			{Name: "tower.f32", Quantity: aqtyTower},
			{Name: "out.f32", Quantity: aqtyOut},
			{Name: "text.logits.f32", Quantity: aqtyTextLogits},
		}
		if !slices.Equal(got, want) {
			t.Fatalf("got %+v, want %+v", got, want)
		}
	})

	t.Run("invalid", func(t *testing.T) {
		bad := []struct {
			in      string
			wantSub string
		}{
			{"", "at least one"},
			{"   ", "at least one"},
			{"enc.f32=enc,", "empty entry"},
			{"enc.f32", "expected name=quantity"},
			{"=enc", "empty field name"},
			{"enc.f32=", "empty quantity"},
			{"enc.f32=bogus", "unknown -emit quantity"},
			{"enc.f32=enc,enc.f32=tower", "duplicate field name"},
		}
		for _, tc := range bad {
			if _, err := parseAudioEmitSpec(tc.in); err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Errorf("parseAudioEmitSpec(%q): err = %v, want substring %q", tc.in, err, tc.wantSub)
			}
		}
	})
}

func TestDetectAudioKind(t *testing.T) {
	t.Parallel()
	cases := []struct {
		dir  string
		want audioKind
	}{
		{"whisper-tiny-rand", akindWhisper},
		{"qwen3asr-tiny", akindQwen3ASR},
		{"voxtral-tiny", akindVoxtral},
		{"gemma4-audio-tiny", akindGemma4Audio},
	}
	for _, tc := range cases {
		t.Run(tc.dir, func(t *testing.T) {
			t.Parallel()
			got, err := detectAudioKind(filepath.Join("..", "..", "testdata", tc.dir))
			if err != nil {
				t.Fatalf("detectAudioKind(%s): %v", tc.dir, err)
			}
			if got != tc.want {
				t.Fatalf("detectAudioKind(%s) = %q, want %q", tc.dir, got, tc.want)
			}
		})
	}
}

func TestAudioMetaValidationAndDeterminism(t *testing.T) {
	t.Parallel()

	t.Run("gemma4_audio_json", func(t *testing.T) {
		t.Parallel()
		goldenPath := filepath.Join("..", "..", "testdata", "gemma4-audio-tiny", "golden.json.gz")
		wantTop := readOrderedGolden(t, goldenPath)
		specs, err := parseAudioEmitSpec(defaultAudioEmit(akindGemma4Audio))
		if err != nil {
			t.Fatal(err)
		}
		inBytes := buildGemma4AudioInputsFromGolden(t, wantTop, specs)

		dir := t.TempDir()
		ckpt := filepath.Join("..", "..", "testdata", "gemma4-audio-tiny")
		inPath := filepath.Join(dir, "inputs.json")
		if err := os.WriteFile(inPath, inBytes, 0o644); err != nil {
			t.Fatal(err)
		}

		// Two runs must produce byte-identical output.
		out1 := filepath.Join(dir, "out1.json")
		out2 := filepath.Join(dir, "out2.json")
		var stderr bytes.Buffer
		if err := runAudio([]string{"-ckpt", ckpt, "-inputs", inPath, "-out", out1}, &stderr); err != nil {
			t.Fatalf("runAudio(1): %v", err)
		}
		if err := runAudio([]string{"-ckpt", ckpt, "-inputs", inPath, "-out", out2}, &stderr); err != nil {
			t.Fatalf("runAudio(2): %v", err)
		}
		b1, err := os.ReadFile(out1)
		if err != nil {
			t.Fatal(err)
		}
		b2, err := os.ReadFile(out2)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(b1, b2) {
			t.Fatal("two identical runAudio invocations produced different bytes")
		}

		// Stale meta.audio_hidden must fail validation loudly.
		var inObj orderedObject
		if err := json.Unmarshal(inBytes, &inObj); err != nil {
			t.Fatal(err)
		}
		metaRaw, _ := inObj.get("meta")
		var badMeta orderedObject
		if err := json.Unmarshal(metaRaw, &badMeta); err != nil {
			t.Fatal(err)
		}
		badMeta.set("audio_hidden", json.RawMessage("999"))
		badMetaRaw, _ := json.Marshal(badMeta)
		badInBytes, _ := json.Marshal(orderedObject{{Key: "meta", Raw: badMetaRaw}})
		badInPath := filepath.Join(dir, "bad.json")
		if err := os.WriteFile(badInPath, badInBytes, 0o644); err != nil {
			t.Fatal(err)
		}
		if err := runAudio([]string{"-ckpt", ckpt, "-inputs", badInPath, "-out", filepath.Join(dir, "bad_out.json")}, &stderr); err == nil || !strings.Contains(err.Error(), "meta.audio_hidden") {
			t.Fatalf("stale audio_hidden: err = %v, want meta.audio_hidden validation error", err)
		}

		// Unsupported quantity must fail cleanly.
		if err := runAudio([]string{"-ckpt", ckpt, "-inputs", inPath, "-out", filepath.Join(dir, "badq.json"), "-emit", "e=enc"}, &stderr); err == nil || !strings.Contains(err.Error(), "not supported for gemma4_audio") {
			t.Fatalf("unsupported quantity: err = %v, want not supported error", err)
		}
	})

	t.Run("whisper_decoder_enc_zip_and_determinism", func(t *testing.T) {
		t.Parallel()
		ckpt := filepath.Join("..", "..", "testdata", "whisper-tiny-rand")
		encZip := filepath.Join(ckpt, "golden.zip")
		decGolden := filepath.Join(ckpt, "dec_golden.zip")
		wantOrder, wantMembers := readOrderedZip(t, decGolden)

		// Build a JSON-only inputs file paired with -enc-zip golden.zip.
		var meta orderedObject
		if err := json.Unmarshal(wantMembers["meta.json"], &meta); err != nil {
			t.Fatal(err)
		}
		meta.set("cases", json.RawMessage(`[{"name":"clip6s5"},{"name":"clip25s"}]`))
		metaRaw, _ := json.Marshal(meta)
		orderRaw, _ := json.Marshal(wantOrder)
		inBytes, _ := json.Marshal(orderedObject{
			{Key: "meta", Raw: metaRaw},
			{Key: "n_new", Raw: json.RawMessage("12")},
			{Key: "member_order", Raw: orderRaw},
		})

		dir := t.TempDir()
		inPath := filepath.Join(dir, "dec_inputs.json")
		if err := os.WriteFile(inPath, inBytes, 0o644); err != nil {
			t.Fatal(err)
		}
		out1 := filepath.Join(dir, "dec1.zip")
		out2 := filepath.Join(dir, "dec2.zip")
		var stderr bytes.Buffer
		args1 := []string{"-ckpt", ckpt, "-kind", "whisper_decoder", "-inputs", inPath, "-enc-zip", encZip, "-out", out1}
		args2 := []string{"-ckpt", ckpt, "-kind", "whisper_decoder", "-inputs", inPath, "-enc-zip", encZip, "-out", out2}
		if err := runAudio(args1, &stderr); err != nil {
			t.Fatalf("runAudio(1): %v", err)
		}
		if err := runAudio(args2, &stderr); err != nil {
			t.Fatalf("runAudio(2): %v", err)
		}
		b1, err := os.ReadFile(out1)
		if err != nil {
			t.Fatal(err)
		}
		b2, err := os.ReadFile(out2)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(b1, b2) {
			t.Fatal("two identical zip runAudio invocations produced different bytes")
		}

		// Stale meta.start must fail validation loudly.
		badMeta := append(orderedObject(nil), meta...)
		badMeta.set("start", json.RawMessage("99"))
		badMetaRaw, _ := json.Marshal(badMeta)
		badInBytes, _ := json.Marshal(orderedObject{
			{Key: "meta", Raw: badMetaRaw},
			{Key: "n_new", Raw: json.RawMessage("12")},
		})
		badInPath := filepath.Join(dir, "bad_dec.json")
		if err := os.WriteFile(badInPath, badInBytes, 0o644); err != nil {
			t.Fatal(err)
		}
		if err := runAudio([]string{"-ckpt", ckpt, "-kind", "whisper_decoder", "-inputs", badInPath, "-enc-zip", encZip, "-out", filepath.Join(dir, "bad.zip")}, &stderr); err == nil || !strings.Contains(err.Error(), "meta.start") {
			t.Fatalf("stale start: err = %v, want meta.start validation error", err)
		}
	})
}

// TestAudioVoxtralCLI verifies `refforward audio` on `testdata/voxtral-tiny`
// with synthetic pre-extracted log-mel windows, covering embeds, embed_rms,
// text logits/continuation, audio-spliced clip logits/continuation,
// passthrough_members filtering, deterministic zip output, and failure on diff.
func TestAudioVoxtralCLI(t *testing.T) {
	t.Parallel()
	ckpt := filepath.Join("..", "..", "testdata", "voxtral-tiny")

	const (
		melBins = 128
		frames  = 3000
		nAudio  = 375
		audioID = 24
	)
	feats := make([]float64, melBins*frames)
	for i := range feats {
		feats[i] = 0.01 * math.Sin(float64(i)*0.013)
	}
	_, goldenMembers := readOrderedZip(t, filepath.Join(ckpt, "golden.zip"))
	textIDsRaw := goldenMembers["text.ids.json"]
	promptIDs := make([]int, 0, nAudio+8)
	promptIDs = append(promptIDs, 1, 3, 25)
	for range nAudio {
		promptIDs = append(promptIDs, audioID)
	}
	promptIDs = append(promptIDs, 4, 100, 101, 102, 34)
	promptRaw, _ := json.Marshal(promptIDs)

	manifest := `{
		"meta": {
			"audio_token": 24,
			"cases": [{"name": "clip0", "windows": 1, "audio_tokens": 375}]
		},
		"n_new": 8,
		"passthrough_members": ["text.ids.json", "clip0.prompt.json"],
		"member_order": [
			"text.ids.json", "text.logits.f32", "text.cont.json",
			"clip0.prompt.json", "clip0.embeds.f32", "clip0.logits.f32", "clip0.cont.json",
			"meta.json"
		]
	}`

	dir := t.TempDir()
	inPath := filepath.Join(dir, "voxtral_in.zip")
	if err := writeDeterministicZip(inPath, []zipMember{
		{Name: "inputs.json", Data: []byte(manifest)},
		{Name: "text.ids.json", Data: textIDsRaw},
		{Name: "clip0.prompt.json", Data: promptRaw},
		{Name: "clip0.feats.f32", Data: encodeF32LE(feats)},
	}); err != nil {
		t.Fatal(err)
	}

	emit := "embeds.f32=embeds,embed_rms=embed_rms,text.logits.f32=text_logits,text.cont.json=text_cont,logits.f32=clip_logits,cont.json=clip_cont"
	out1 := filepath.Join(dir, "out1.zip")
	out2 := filepath.Join(dir, "out2.zip")
	var stderr bytes.Buffer
	if err := runAudio([]string{"-ckpt", ckpt, "-inputs", inPath, "-out", out1, "-emit", emit}, &stderr); err != nil {
		t.Fatalf("runAudio(1): %v", err)
	}
	if err := runAudio([]string{"-ckpt", ckpt, "-inputs", inPath, "-out", out2, "-emit", emit}, &stderr); err != nil {
		t.Fatalf("runAudio(2): %v", err)
	}
	b1, _ := os.ReadFile(out1)
	b2, _ := os.ReadFile(out2)
	if !bytes.Equal(b1, b2) {
		t.Fatal("two identical voxtral runAudio invocations produced different bytes")
	}

	gotOrder, gotMembers := readOrderedZip(t, out1)
	wantOrder := []string{
		"text.ids.json", "text.logits.f32", "text.cont.json",
		"clip0.prompt.json", "clip0.embeds.f32", "clip0.logits.f32", "clip0.cont.json",
		"meta.json",
	}
	if !slices.Equal(gotOrder, wantOrder) {
		t.Fatalf("member order = %v, want %v", gotOrder, wantOrder)
	}
	embeds, err := decodeF32LE(gotMembers["clip0.embeds.f32"])
	if err != nil {
		t.Fatal(err)
	}
	if len(embeds) != nAudio*48 {
		t.Fatalf("clip0.embeds.f32 len = %d, want %d", len(embeds), nAudio*48)
	}

	// Verify the text-only path matches committed voxtral-tiny/golden.zip.
	gotTextLogits, err := decodeF32LE(gotMembers["text.logits.f32"])
	if err != nil {
		t.Fatal(err)
	}
	wantTextLogits, err := decodeF32LE(goldenMembers["text.logits.f32"])
	if err != nil {
		t.Fatal(err)
	}
	if d, c := maxAbs(gotTextLogits, wantTextLogits), cosineSim(gotTextLogits, wantTextLogits); d > 1e-5 || c < 0.99999 {
		t.Fatalf("voxtral text.logits.f32: cos=%.12f max_abs_diff=%.3e", c, d)
	}
	var gotTextCont, wantTextCont, clipCont []int
	if err := json.Unmarshal(gotMembers["text.cont.json"], &gotTextCont); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(goldenMembers["text.cont.json"], &wantTextCont); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(gotTextCont, wantTextCont) {
		t.Fatalf("voxtral text.cont.json = %v, want %v", gotTextCont, wantTextCont)
	}
	if err := json.Unmarshal(gotMembers["clip0.cont.json"], &clipCont); err != nil || len(clipCont) != 8 {
		t.Fatalf("clip0.cont.json = %v (err=%v), want 8 tokens", clipCont, err)
	}

	// Comparator must catch a perturbation to clip0.embeds.f32.
	computed := map[string]audioQuantity{
		"text.logits.f32":  aqtyTextLogits,
		"text.cont.json":   aqtyTextCont,
		"clip0.embeds.f32": aqtyEmbeds,
		"clip0.logits.f32": aqtyClipLogits,
		"clip0.cont.json":  aqtyClipCont,
	}
	computedCase := map[string]audioQuantity{"embed_rms": aqtyEmbedRMS}
	if _, err := compareAudioZipGoldens(gotOrder, gotMembers, gotOrder, gotMembers, computed, computedCase, nil); err != nil {
		t.Fatalf("self-comparison failed: %v", err)
	}
	badMembers := copyMemberMap(gotMembers)
	embeds[0] += 1e-2
	badMembers["clip0.embeds.f32"] = encodeF32LE(embeds)
	if _, err := compareAudioZipGoldens(gotOrder, badMembers, gotOrder, gotMembers, computed, computedCase, nil); err == nil || !strings.Contains(err.Error(), "max_abs_diff") {
		t.Fatalf("perturbed voxtral embeds: err = %v, want max_abs_diff failure", err)
	}
}

func TestAudioInputsRejections(t *testing.T) {
	t.Parallel()

	t.Run("parseAudioInputsJSON_errors", func(t *testing.T) {
		bad := []struct {
			raw     string
			wantSub string
		}{
			{`{}`, `missing required top-level key "meta"`},
			{`{"meta":null}`, "must be a JSON object"},
			{`{"meta":{},"bogus":1}`, `unknown top-level key "bogus"`},
			{`{"meta":{},"n_new":null}`, "n_new must be an integer"},
			{`{"meta":{},"n_new":-1}`, "n_new must be non-negative"},
			{`{"meta":{},"key_order":null}`, "key_order must be"},
			{`{"meta":{},"member_order":null}`, "member_order must be"},
			{`{"meta":{},"passthrough_members":null}`, "passthrough_members must be"},
		}
		for _, tc := range bad {
			if _, err := parseAudioInputsJSON([]byte(tc.raw)); err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Errorf("parseAudioInputsJSON(%s): err = %v, want substring %q", tc.raw, err, tc.wantSub)
			}
		}
	})

	t.Run("missing_inputs_json_in_zip", func(t *testing.T) {
		dir := t.TempDir()
		zpath := filepath.Join(dir, "empty.zip")
		f, err := os.Create(zpath)
		if err != nil {
			t.Fatal(err)
		}
		zw := zip.NewWriter(f)
		_ = zw.Close()
		_ = f.Close()
		if _, err := readAudioInputsZip(zpath); err == nil || !strings.Contains(err.Error(), `missing required "inputs.json"`) {
			t.Fatalf("empty zip: err = %v, want missing inputs.json error", err)
		}
	})

	t.Run("buildPlaceholderPatches_errors", func(t *testing.T) {
		if _, err := buildPlaceholderPatches([]int{1, 150, 150, 2}, 150, [][]float64{{1}}); err == nil || !strings.Contains(err.Error(), "more placeholder tokens") {
			t.Fatalf("too many placeholders: err = %v", err)
		}
		if _, err := buildPlaceholderPatches([]int{1, 150, 2}, 150, [][]float64{{1}, {2}}); err == nil || !strings.Contains(err.Error(), "prompt has 1 placeholder") {
			t.Fatalf("too few placeholders: err = %v", err)
		}
	})
}

func TestAudioOutputRowCountMetaValidation(t *testing.T) {
	t.Parallel()

	t.Run("voxtral_stale_frames_rejected", func(t *testing.T) {
		t.Parallel()
		ckpt := filepath.Join("..", "..", "testdata", "voxtral-tiny")
		feats := make([]float64, 128*3000)
		manifest := `{
			"meta": {
				"cases": [{"name": "clip0", "windows": 1, "frames": 999, "audio_tokens": 375}]
			},
			"passthrough_members": []
		}`
		dir := t.TempDir()
		inPath := filepath.Join(dir, "voxtral_bad_frames.zip")
		if err := writeDeterministicZip(inPath, []zipMember{
			{Name: "inputs.json", Data: []byte(manifest)},
			{Name: "clip0.feats.f32", Data: encodeF32LE(feats)},
		}); err != nil {
			t.Fatal(err)
		}
		var stderr bytes.Buffer
		err := runAudio([]string{"-ckpt", ckpt, "-inputs", inPath, "-out", filepath.Join(dir, "out.zip"), "-emit", "enc.f32=enc"}, &stderr)
		if err == nil || !strings.Contains(err.Error(), "frames") {
			t.Fatalf("voxtral stale frames: err = %v, want frames mismatch error", err)
		}
	})

	t.Run("whisper_decoder_stale_n_tokens_rejected", func(t *testing.T) {
		t.Parallel()
		ckpt := filepath.Join("..", "..", "testdata", "whisper-tiny-rand")
		encZip := filepath.Join(ckpt, "golden.zip")
		inBytes := []byte(`{
			"meta": {
				"ids": [3, 17, 99],
				"start": 3,
				"cases": [{"name": "clip6s5", "n_tokens": 999}]
			}
		}`)
		dir := t.TempDir()
		inPath := filepath.Join(dir, "dec_bad_ntokens.json")
		if err := os.WriteFile(inPath, inBytes, 0o644); err != nil {
			t.Fatal(err)
		}
		var stderr bytes.Buffer
		err := runAudio([]string{
			"-ckpt", ckpt, "-kind", "whisper_decoder",
			"-inputs", inPath, "-enc-zip", encZip,
			"-out", filepath.Join(dir, "out.zip"),
			"-emit", "logits.f32=logits",
		}, &stderr)
		if err == nil || !strings.Contains(err.Error(), "n_tokens") {
			t.Fatalf("whisper_decoder stale n_tokens: err = %v, want n_tokens mismatch error", err)
		}
	})
}
