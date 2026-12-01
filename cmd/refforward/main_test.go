package main

import (
	"compress/gzip"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"slices"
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

	// Plain JSON output.
	outJSON := filepath.Join(dir, "golden.json")
	if err := run([]string{
		"-ckpt", ckpt,
		"-prompt-ids", "2,7,42,100,5,200,13,88",
		"-n-new", "6",
		"-out", outJSON,
	}); err != nil {
		t.Fatalf("run(plain): %v", err)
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

	// Gzipped output (-gz appends .gz when absent).
	outBase := filepath.Join(dir, "compressed.json")
	if err := run([]string{
		"-ckpt", ckpt,
		"-prompt-ids", "2,7,42,100,5,200,13,88",
		"-n-new", "6",
		"-out", outBase,
		"-gz",
	}); err != nil {
		t.Fatalf("run(gz): %v", err)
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
