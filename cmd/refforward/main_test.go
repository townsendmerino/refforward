package main

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestCLIWritesJSONAndGzip(t *testing.T) {
	t.Parallel()

	goldenRaw, err := os.ReadFile(filepath.Join("..", "..", "testdata", "llama_tiny_text_golden.json"))
	if err != nil {
		t.Fatalf("read anchor golden: %v", err)
	}
	var want Golden
	if err := json.Unmarshal(goldenRaw, &want); err != nil {
		t.Fatalf("parse anchor golden: %v", err)
	}

	dir := t.TempDir()
	ckpt := filepath.Join("..", "..", "testdata", "llama-tiny")

	// Plain JSON output (default progress: per step, no per-layer lines).
	outJSON := filepath.Join(dir, "golden.json")
	var stderrPlain bytes.Buffer
	if err := run([]string{
		"-ckpt", ckpt,
		"-prompt-ids", "2,7,42,100,5,200,13,88",
		"-n-new", "6",
		"-out", outJSON,
	}, &stderrPlain); err != nil {
		t.Fatalf("run(plain): %v", err)
	}
	if !strings.Contains(stderrPlain.String(), "step 1 of 6") || !strings.Contains(stderrPlain.String(), "step 6 of 6") {
		t.Fatalf("expected step progress on stderr, got:\n%s", stderrPlain.String())
	}
	if strings.Contains(stderrPlain.String(), "layer ") {
		t.Fatalf("did not expect per-layer progress without -v, got:\n%s", stderrPlain.String())
	}
	gotRaw, err := os.ReadFile(outJSON)
	if err != nil {
		t.Fatalf("read %s: %v", outJSON, err)
	}
	var got Golden
	if err := json.Unmarshal(gotRaw, &got); err != nil {
		t.Fatalf("unmarshal %s: %v", outJSON, err)
	}
	if got.Argmax != want.Argmax || !slices.Equal(got.ContinuationIDs, want.ContinuationIDs) ||
		!slices.Equal(got.PromptIDs, want.PromptIDs) || got.NNew != want.NNew || len(got.LastLogits) != len(want.LastLogits) {
		t.Fatalf("plain golden mismatch: argmax=%d (want %d), cont=%v (want %v)", got.Argmax, want.Argmax, got.ContinuationIDs, want.ContinuationIDs)
	}

	// Gzipped output with -v (-gz appends .gz when absent; -v prints per-layer progress).
	outBase := filepath.Join(dir, "compressed.json")
	var stderrVerbose bytes.Buffer
	if err := run([]string{
		"-ckpt", ckpt,
		"-prompt-ids", "2,7,42,100,5,200,13,88",
		"-n-new", "6",
		"-out", outBase,
		"-gz",
		"-v",
	}, &stderrVerbose); err != nil {
		t.Fatalf("run(gz): %v", err)
	}
	if !strings.Contains(stderrVerbose.String(), "layer 1/4") || !strings.Contains(stderrVerbose.String(), "layer 4/4") {
		t.Fatalf("expected per-layer progress with -v, got:\n%s", stderrVerbose.String())
	}
	f, err := os.Open(outBase + ".gz")
	if err != nil {
		t.Fatalf("open %s.gz: %v", outBase, err)
	}
	defer f.Close()
	gzr, err := gzip.NewReader(f)
	if err != nil {
		t.Fatalf("gzip.NewReader: %v", err)
	}
	defer gzr.Close()
	unz, err := io.ReadAll(gzr)
	if err != nil {
		t.Fatalf("read gzip: %v", err)
	}
	var gotGZ Golden
	if err := json.Unmarshal(unz, &gotGZ); err != nil {
		t.Fatalf("unmarshal gzipped golden: %v", err)
	}
	if gotGZ.Argmax != want.Argmax || !slices.Equal(gotGZ.ContinuationIDs, want.ContinuationIDs) {
		t.Fatalf("gzipped golden mismatch: argmax=%d cont=%v", gotGZ.Argmax, gotGZ.ContinuationIDs)
	}
}
