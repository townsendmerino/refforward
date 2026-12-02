package main

import (
	"bytes"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestEncodeRequiresFlags(t *testing.T) {
	t.Parallel()
	var stderr bytes.Buffer
	err := runEncode([]string{"-ckpt", "x"}, &stderr)
	if err == nil || !strings.Contains(err.Error(), "required") {
		t.Fatalf("runEncode without -inputs/-out: err = %v, want a required-flags error", err)
	}
}

func TestEncodeRejectsEmptyInputs(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	in := filepath.Join(dir, "in.json")
	if err := os.WriteFile(in, []byte(`{"model":"m","cases":[]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	var stderr bytes.Buffer
	err := runEncode([]string{"-ckpt", dir, "-inputs", in, "-out", filepath.Join(dir, "out.json")}, &stderr)
	if err == nil || !strings.Contains(err.Error(), "no cases") {
		t.Fatalf("runEncode with no cases: err = %v, want a no-cases error", err)
	}
}

// TestEncodeMiniLMAgainstAikitGolden runs the command end to end on the released
// all-MiniLM-L6-v2 checkpoint, with inputs taken from aikit's committed golden, and checks
// every case's hidden states and embedding against that golden. It runs only when
// REFFORWARD_MODELS_DIR holds all-minilm-l6-v2.
func TestEncodeMiniLMAgainstAikitGolden(t *testing.T) {
	models := os.Getenv("REFFORWARD_MODELS_DIR")
	ckpt := filepath.Join(models, "all-minilm-l6-v2")
	if _, err := os.Stat(filepath.Join(ckpt, "model.safetensors")); models == "" || err != nil {
		t.Skipf("REFFORWARD_MODELS_DIR does not hold all-minilm-l6-v2 (%q)", ckpt)
	}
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

func maxAbs(a, b []float64) float64 {
	var m float64
	for i := range a {
		m = max(m, math.Abs(a[i]-b[i]))
	}
	return m
}
