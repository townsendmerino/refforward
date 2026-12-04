package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestVisionRequiresFlags(t *testing.T) {
	t.Parallel()
	var stderr bytes.Buffer
	if err := runVision([]string{"-ckpt", "x"}, &stderr); err == nil || !strings.Contains(err.Error(), "required") {
		t.Fatalf("runVision without -inputs/-out: err = %v, want required-flags error", err)
	}
	if err := runVision([]string{"-inputs", "i", "-out", "o"}, &stderr); err == nil || !strings.Contains(err.Error(), "-ckpt is required") {
		t.Fatalf("runVision without -ckpt/-kind: err = %v, want -ckpt required error", err)
	}
	if err := runVision([]string{"-kind", "bogus", "-inputs", "i", "-out", "o"}, &stderr); err == nil || !strings.Contains(err.Error(), "unknown -kind") {
		t.Fatalf("runVision with unknown -kind: err = %v, want unknown -kind error", err)
	}
	if err := runVision([]string{"-kind", "siglip", "-inputs", "i", "-out", "o", "-emit", ""}, &stderr); err == nil || !strings.Contains(err.Error(), "at least one") {
		t.Fatalf("runVision with empty -emit: err = %v, want empty -emit error", err)
	}
}

func TestParseVisionEmitSpec(t *testing.T) {
	t.Parallel()

	t.Run("valid", func(t *testing.T) {
		got, err := parseVisionEmitSpec(" s1 = embeddings , s2 = last_hidden_state , s3 = pooler_output , pos = pos_ids ")
		if err != nil {
			t.Fatalf("parseVisionEmitSpec: %v", err)
		}
		want := []visionEmitSpec{
			{Name: "s1", Quantity: vqtyEmbeddings},
			{Name: "s2", Quantity: vqtyLastHiddenState},
			{Name: "s3", Quantity: vqtyPoolerOutput},
			{Name: "pos", Quantity: vqtyPosIDs},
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
			{"s1=embeddings,", "empty entry"},
			{"s1", "expected name=quantity"},
			{"=embeddings", "empty field name"},
			{"s1=", "empty quantity"},
			{"s1=bogus", "unknown -emit quantity"},
			{"s1=embeddings,s1=pos_ids", "duplicate field name"},
		}
		for _, tc := range bad {
			if _, err := parseVisionEmitSpec(tc.in); err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Errorf("parseVisionEmitSpec(%q): err = %v, want substring %q", tc.in, err, tc.wantSub)
			}
		}
	})
}

func TestDetectVisionKind(t *testing.T) {
	t.Parallel()
	cases := []struct {
		dir  string
		want visionKind
	}{
		{"siglip-tiny", vkindSiglip},
		{"siglip2-naflex-tiny", vkindSiglip2},
		{"pixtral-vision-tiny", vkindPixtral},
		{"pixtral-projector-tiny", vkindPixtralProjector},
		{"qwen25vl-vision-tiny", vkindQwen25VL},
		{"qwen35vl-vision-tiny", vkindQwen3VL},
		{"qwen3vl-vision-tiny", vkindQwen3VL},
		{"glm-ocr-vision-tiny", vkindGlmOcr},
		{"gemma4-vision-tiny", vkindGemma4},
	}
	for _, tc := range cases {
		t.Run(tc.dir, func(t *testing.T) {
			t.Parallel()
			got, err := detectVisionKind(filepath.Join("..", "..", "testdata", tc.dir))
			if err != nil {
				t.Fatalf("detectVisionKind(%s): %v", tc.dir, err)
			}
			if got != tc.want {
				t.Fatalf("detectVisionKind(%s) = %q, want %q", tc.dir, got, tc.want)
			}
		})
	}
}

func TestVisionMetaValidationAndDeterminism(t *testing.T) {
	t.Parallel()

	// Build a valid SigLIP inputs file from the committed anchor golden.
	goldenPath := filepath.Join("..", "..", "testdata", "siglip_vision_golden.json")
	raw, err := os.ReadFile(goldenPath)
	if err != nil {
		t.Fatalf("read %s: %v", goldenPath, err)
	}
	var golden orderedObject
	if err := json.Unmarshal(raw, &golden); err != nil {
		t.Fatalf("parse %s: %v", goldenPath, err)
	}
	var meta orderedObject
	for _, f := range golden {
		if f.Key != "last_hidden_state_shape" && f.Key != "last_hidden_state" {
			meta = append(meta, f)
		}
	}
	metaRaw, _ := json.Marshal(meta)
	inBytes, _ := json.Marshal(orderedObject{{Key: "meta", Raw: metaRaw}})

	dir := t.TempDir()
	ckpt := filepath.Join("..", "..", "testdata", "siglip-tiny")
	inPath := filepath.Join(dir, "inputs.json")
	if err := os.WriteFile(inPath, inBytes, 0o644); err != nil {
		t.Fatal(err)
	}

	// Two runs must produce byte-identical output.
	out1 := filepath.Join(dir, "out1.json")
	out2 := filepath.Join(dir, "out2.json")
	var stderr bytes.Buffer
	if err := runVision([]string{"-ckpt", ckpt, "-inputs", inPath, "-out", out1}, &stderr); err != nil {
		t.Fatalf("runVision(1): %v\n%s", err, stderr.String())
	}
	if err := runVision([]string{"-ckpt", ckpt, "-inputs", inPath, "-out", out2}, &stderr); err != nil {
		t.Fatalf("runVision(2): %v\n%s", err, stderr.String())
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
		t.Fatal("two identical runVision invocations produced different bytes")
	}

	// Note override updates meta.note in place without changing key order.
	outNote := filepath.Join(dir, "note.json")
	if err := runVision([]string{"-ckpt", ckpt, "-inputs", inPath, "-out", outNote, "-note", "custom note"}, &stderr); err != nil {
		t.Fatalf("runVision(-note): %v", err)
	}
	nb, err := os.ReadFile(outNote)
	if err != nil {
		t.Fatal(err)
	}
	var gotNote orderedObject
	if err := json.Unmarshal(nb, &gotNote); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(gotNote.keys(), golden.keys()) {
		t.Fatalf("note override altered key order: got %v, want %v", gotNote.keys(), golden.keys())
	}
	noteRaw, _ := gotNote.get("note")
	if string(noteRaw) != `"custom note"` {
		t.Fatalf("note = %s, want %q", string(noteRaw), "custom note")
	}

	// Stale meta.num_patches must fail validation loudly.
	badMeta := append(orderedObject(nil), meta...)
	badMeta.set("num_patches", json.RawMessage("999"))
	badMetaRaw, _ := json.Marshal(badMeta)
	badInBytes, _ := json.Marshal(orderedObject{{Key: "meta", Raw: badMetaRaw}})
	badInPath := filepath.Join(dir, "bad_inputs.json")
	if err := os.WriteFile(badInPath, badInBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := runVision([]string{"-ckpt", ckpt, "-inputs", badInPath, "-out", filepath.Join(dir, "bad.json")}, &stderr); err == nil || !strings.Contains(err.Error(), "meta.num_patches") {
		t.Fatalf("stale num_patches: err = %v, want meta.num_patches validation error", err)
	}

	// Unsupported quantity for siglip must fail cleanly.
	if err := runVision([]string{"-ckpt", ckpt, "-inputs", inPath, "-out", filepath.Join(dir, "badq.json"), "-emit", "ds=deepstack"}, &stderr); err == nil || !strings.Contains(err.Error(), "not supported for siglip") {
		t.Fatalf("unsupported quantity: err = %v, want not supported error", err)
	}
}

func TestVisionInputsAndEmbeddedWeightsRejections(t *testing.T) {
	t.Parallel()

	t.Run("parseVisionInputs_errors", func(t *testing.T) {
		bad := []struct {
			raw     string
			wantSub string
		}{
			{`{}`, `missing required top-level key "meta"`},
			{`{"meta":null}`, "must be a JSON object"},
			{`{"meta":{},"bogus":1}`, `unknown top-level key "bogus"`},
			{`{"meta":{},"grid_field":""}`, "grid_field must be non-empty"},
			{`{"meta":{},"tiles":null}`, "tiles must be"},
			{`{"meta":{},"floats":null}`, "floats must be"},
			{`{"meta":{},"key_order":null}`, "key_order must be"},
		}
		for _, tc := range bad {
			if _, err := parseVisionInputs([]byte(tc.raw)); err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Errorf("parseVisionInputs(%s): err = %v, want substring %q", tc.raw, err, tc.wantSub)
			}
		}
	})

	t.Run("unknown_projector_weight_key", func(t *testing.T) {
		dir := t.TempDir()
		inPath := filepath.Join(dir, "in.json")
		inJSON := `{"meta":{"vision_hidden":4,"text_hidden":4,"mid":4,"factor":2,"weights":{"bogus.weight":[1,2]}},"tiles":[{"grid":[2,2],"input":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]}]}`
		if err := os.WriteFile(inPath, []byte(inJSON), 0o644); err != nil {
			t.Fatal(err)
		}
		var stderr bytes.Buffer
		err := runVision([]string{"-kind", "lfm2vl_projector", "-inputs", inPath, "-out", filepath.Join(dir, "out.json")}, &stderr)
		if err == nil || !strings.Contains(err.Error(), "unknown lfm2vl projector tensor") {
			t.Fatalf("unknown weight key: err = %v, want unknown tensor error", err)
		}
	})

	t.Run("grid_field_conflict", func(t *testing.T) {
		dir := t.TempDir()
		inPath := filepath.Join(dir, "in.json")
		if err := os.WriteFile(inPath, []byte(`{"meta":{},"grid_field":"grids"}`), 0o644); err != nil {
			t.Fatal(err)
		}
		var stderr bytes.Buffer
		ckpt := filepath.Join("..", "..", "testdata", "qwen3vl-vision-tiny")
		err := runVision([]string{"-ckpt", ckpt, "-inputs", inPath, "-out", filepath.Join(dir, "out.json"), "-grid-field", "grid_thw"}, &stderr)
		if err == nil || !strings.Contains(err.Error(), "disagrees") {
			t.Fatalf("grid_field conflict: err = %v, want disagrees error", err)
		}
	})

	t.Run("pixtral_nested_config_meta_rejected", func(t *testing.T) {
		t.Parallel()
		ckpt := filepath.Join("..", "..", "testdata", "pixtral-vision-tiny")
		goldenPath := filepath.Join("..", "..", "testdata", "pixtral_vision_golden.json")
		raw, err := os.ReadFile(goldenPath)
		if err != nil {
			t.Fatal(err)
		}
		var golden orderedObject
		if err := json.Unmarshal(raw, &golden); err != nil {
			t.Fatal(err)
		}
		var baseMeta orderedObject
		for _, f := range golden {
			if f.Key != "stages" && f.Key != "alone" {
				baseMeta = append(baseMeta, f)
			}
		}

		for _, tc := range []struct {
			name    string
			key     string
			val     string
			wantSub string
		}{
			{"config_hidden_size", "config", `{"hidden_size":999}`, "meta.config.hidden_size"},
			{"vision_config_patch_size", "vision_config", `{"patch_size":99}`, "meta.vision_config.patch_size"},
			{"config_rope_theta", "config", `{"rope_theta":1234}`, "meta.config.rope_theta"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				meta := append(orderedObject(nil), baseMeta...)
				meta.set(tc.key, json.RawMessage(tc.val))
				metaRaw, _ := json.Marshal(meta)
				inBytes, _ := json.Marshal(orderedObject{{Key: "meta", Raw: metaRaw}})
				dir := t.TempDir()
				inPath := filepath.Join(dir, "in.json")
				if err := os.WriteFile(inPath, inBytes, 0o644); err != nil {
					t.Fatal(err)
				}
				var stderr bytes.Buffer
				err := runVision([]string{"-ckpt", ckpt, "-inputs", inPath, "-out", filepath.Join(dir, "out.json")}, &stderr)
				if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
					t.Fatalf("pixtral %s: err = %v, want substring %q", tc.name, err, tc.wantSub)
				}
			})
		}
	})
}
