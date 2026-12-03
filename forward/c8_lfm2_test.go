package forward

import (
	"compress/gzip"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestAnchorLFM2Tiny(t *testing.T) {
	t.Parallel()
	runTextAnchor(
		t,
		"lfm2-tiny",
		filepath.Join("..", "testdata", "lfm2-tiny"),
		filepath.Join("..", "testdata", "lfm2_tiny_text_golden.json"),
	)
}

type lfm2RealGolden struct {
	Prompt          string    `json:"prompt"`
	PromptIDs       []int     `json:"prompt_ids"`
	Argmax          int       `json:"argmax"`
	VocabSize       int       `json:"vocab_size"`
	LayerTypes      []string  `json:"layer_types"`
	LastLogits      []float64 `json:"last_logits"`
	NNew            int       `json:"n_new"`
	ContinuationIDs []int     `json:"continuation_ids"`
}

// TestAnchorLFM2RealOptIn anchors the released LiquidAI/LFM2.5-2.6B (30 layers:
// 22 short-conv + 8 full-attention) against HF's float32 golden when
// REFFORWARD_MODELS_DIR points at a directory containing lfm25-2.6b/.
func TestAnchorLFM2RealOptIn(t *testing.T) {
	t.Parallel()
	ckptDir := requireEncoderModelDir(t, "lfm25-2.6b")

	f, err := os.Open(filepath.Join("..", "testdata", "lfm2_real_golden.json.gz"))
	if err != nil {
		t.Fatalf("open lfm2_real_golden.json.gz: %v", err)
	}
	defer f.Close()
	gzr, err := gzip.NewReader(f)
	if err != nil {
		t.Fatalf("gzip reader: %v", err)
	}
	defer gzr.Close()
	var want lfm2RealGolden
	if err := json.NewDecoder(gzr).Decode(&want); err != nil {
		t.Fatalf("decode lfm2_real_golden.json.gz: %v", err)
	}

	model, err := Load(ckptDir)
	if err != nil {
		t.Fatalf("Load(%s): %v", ckptDir, err)
	}
	defer model.Close()

	cfg := model.Config()
	if cfg.VocabSize != want.VocabSize {
		t.Fatalf("vocab_size = %d, want %d", cfg.VocabSize, want.VocabSize)
	}
	if len(cfg.Layers) != len(want.LayerTypes) {
		t.Fatalf("num_hidden_layers = %d, want %d", len(cfg.Layers), len(want.LayerTypes))
	}
	for i, lt := range want.LayerTypes {
		wantConv := lt == "conv"
		if cfg.Layers[i].IsShortConv != wantConv {
			t.Fatalf("layer %d: IsShortConv = %v, want %v (layer_types[%d]=%q)", i, cfg.Layers[i].IsShortConv, wantConv, i, lt)
		}
	}

	gotLogits, gotCont, err := model.GreedyContinueWithProgress(want.PromptIDs, want.NNew, func(p Progress) {
		if p.Kind == ProgressStep {
			fmt.Fprintf(os.Stderr, "lfm25-2.6b-real: step %d/%d seq=%d %.2fs\n",
				p.Step, p.TotalSteps, p.SeqLen, p.Elapsed.Seconds())
		}
	})
	if err != nil {
		t.Fatalf("GreedyContinueWithProgress: %v", err)
	}
	if len(gotLogits) != len(want.LastLogits) {
		t.Fatalf("len(logits) = %d, want %d", len(gotLogits), len(want.LastLogits))
	}

	gotArgmax := Argmax(gotLogits)
	cos := cosine(gotLogits, want.LastLogits)
	diff := maxAbsDiff(gotLogits, want.LastLogits)
	t.Logf("lfm25-2.6b-real anchor: argmax=%d cont=%v cosine=%.10f max_abs_diff=%.3e", gotArgmax, gotCont, cos, diff)

	if gotArgmax != want.Argmax {
		t.Errorf("argmax = %d, want %d (cosine=%.10f, max_abs_diff=%.3e)", gotArgmax, want.Argmax, cos, diff)
	}
	if !slices.Equal(gotCont, want.ContinuationIDs) {
		t.Errorf("continuation_ids = %v, want %v (cosine=%.10f, max_abs_diff=%.3e)", gotCont, want.ContinuationIDs, cos, diff)
	}
	const minCos = 0.99999
	if cos < minCos {
		t.Errorf("cosine(last_logits) = %.10f < %.5f (max_abs_diff=%.3e)", cos, minCos, diff)
	}
	// The float32 golden is itself 3.7e-5 from HF run in float64, the distance refforward is
	// (docs/anchors.md, "LFM2.5-2.6B bar").
	const maxDiff = 5e-5
	if diff > maxDiff {
		t.Errorf("max_abs_diff(last_logits) = %.3e > %.0e (cosine=%.10f)", diff, maxDiff, cos)
	}
}
