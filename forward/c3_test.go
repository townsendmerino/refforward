package forward

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

type moeSummaryGolden struct {
	IDs       []int `json:"ids"`
	Argmax    int   `json:"argmax"`
	VocabSize int   `json:"vocab_size"`
	Stats     struct {
		N     int     `json:"n"`
		Sum   float64 `json:"sum"`
		SumSq float64 `json:"sum_sq"`
		Min   float64 `json:"min"`
		Max   float64 `json:"max"`
	} `json:"stats"`
	TopK   [][]float64 `json:"top_k"`
	Sample [][]float64 `json:"sample"`
}

func runSummaryAnchor(t *testing.T, label, ckptDir, goldenPath string) []float64 {
	t.Helper()

	raw, err := os.ReadFile(goldenPath)
	if err != nil {
		t.Fatalf("read %s golden: %v", label, err)
	}
	var want moeSummaryGolden
	if err := json.Unmarshal(raw, &want); err != nil {
		t.Fatalf("parse %s golden: %v", label, err)
	}

	model, err := Load(ckptDir)
	if err != nil {
		t.Fatalf("Load(%s): %v", label, err)
	}
	defer model.Close()

	got, err := model.LastLogits(want.IDs)
	if err != nil {
		t.Fatalf("LastLogits(%s): %v", label, err)
	}
	if len(got) != want.VocabSize {
		t.Fatalf("len(logits) = %d, want %d", len(got), want.VocabSize)
	}

	const maxDiff = 1e-5
	gotArgmax := Argmax(got)
	if gotArgmax != want.Argmax {
		t.Errorf("%s argmax = %d, want %d", label, gotArgmax, want.Argmax)
	}

	order := make([]int, len(got))
	for i := range order {
		order[i] = i
	}
	slices.SortFunc(order, func(a, b int) int {
		if got[a] > got[b] {
			return -1
		}
		if got[a] < got[b] {
			return 1
		}
		return a - b
	})

	var maxTopKDiff float64
	for rank, entry := range want.TopK {
		wantID := int(entry[0])
		wantVal := entry[1]
		if order[rank] != wantID {
			t.Errorf("%s top_k[%d] id = %d (val=%g), want %d (val=%g)", label, rank, order[rank], got[order[rank]], wantID, wantVal)
		}
		d := math.Abs(got[wantID] - wantVal)
		maxTopKDiff = max(maxTopKDiff, d)
		if d > maxDiff {
			t.Errorf("%s top_k[%d] id=%d diff = %.3e > %.0e", label, rank, wantID, d, maxDiff)
		}
	}

	var maxSampleDiff float64
	for _, entry := range want.Sample {
		id := int(entry[0])
		wantVal := entry[1]
		d := math.Abs(got[id] - wantVal)
		maxSampleDiff = max(maxSampleDiff, d)
		if d > maxDiff {
			t.Errorf("%s sample id=%d diff = %.3e > %.0e", label, id, d, maxDiff)
		}
	}

	gotMin, gotMax := got[0], got[0]
	var gotSum, gotSumSq float64
	for _, v := range got {
		gotMin = min(gotMin, v)
		gotMax = max(gotMax, v)
		gotSum += v
		gotSumSq += v * v
	}
	if len(got) != want.Stats.N {
		t.Errorf("%s stats.n = %d, want %d", label, len(got), want.Stats.N)
	}
	if d := math.Abs(gotMin - want.Stats.Min); d > maxDiff {
		t.Errorf("%s stats.min = %g, want %g (diff %.3e)", label, gotMin, want.Stats.Min, d)
	}
	if d := math.Abs(gotMax - want.Stats.Max); d > maxDiff {
		t.Errorf("%s stats.max = %g, want %g (diff %.3e)", label, gotMax, want.Stats.Max, d)
	}
	if d := math.Abs(gotSum - want.Stats.Sum); d > 1e-3 {
		t.Errorf("%s stats.sum = %g, want %g (diff %.3e)", label, gotSum, want.Stats.Sum, d)
	}
	if d := math.Abs(gotSumSq - want.Stats.SumSq); d > 1e-3 {
		t.Errorf("%s stats.sum_sq = %g, want %g (diff %.3e)", label, gotSumSq, want.Stats.SumSq, d)
	}

	t.Logf("%s summary anchor: argmax=%d max_topk_diff=%.3e max_sample_diff=%.3e sum_diff=%.3e sum_sq_diff=%.3e",
		label, gotArgmax, maxTopKDiff, maxSampleDiff,
		math.Abs(gotSum-want.Stats.Sum), math.Abs(gotSumSq-want.Stats.SumSq))
	return got
}

func TestAnchorMixtralTiny(t *testing.T) {
	t.Parallel()
	runSummaryAnchor(
		t,
		"mixtral-tiny",
		filepath.Join("..", "testdata", "mixtral-tiny"),
		filepath.Join("..", "testdata", "mixtral_forward_golden.json"),
	)
}

func TestAnchorQwen3MoeTiny(t *testing.T) {
	t.Parallel()
	ckptDir := filepath.Join("..", "testdata", "qwen3moe-tiny")
	goldenPath := filepath.Join("..", "testdata", "qwen3moe_forward_golden.json")
	fullPath := filepath.Join("..", "testdata", "qwen3moe_forward_full.json")
	runForwardFullAnchor(t, "qwen3moe-tiny", ckptDir, goldenPath, fullPath)
	runSummaryAnchor(t, "qwen3moe-tiny", ckptDir, goldenPath)
}

func TestAnchorQwen3MoeTinyK3(t *testing.T) {
	t.Parallel()
	runSummaryAnchor(
		t,
		"qwen3moe-tiny-k3",
		filepath.Join("..", "testdata", "qwen3moe-tiny-k3"),
		filepath.Join("..", "testdata", "qwen3moe_k3_forward_golden.json"),
	)
}

func TestAnchorGLM4MoeTiny(t *testing.T) {
	t.Parallel()
	runTextAnchor(
		t,
		"glm-tiny",
		filepath.Join("..", "testdata", "glm-tiny"),
		filepath.Join("..", "testdata", "glm_tiny_text_golden.json"),
	)
}

func TestAnchorGLM4MoeTinyBias(t *testing.T) {
	t.Parallel()
	runTextAnchor(
		t,
		"glm-tiny-bias",
		filepath.Join("..", "testdata", "glm-tiny-bias"),
		filepath.Join("..", "testdata", "glm_tiny_bias_text_golden.json"),
	)
}

func TestAnchorFlintTiny(t *testing.T) {
	t.Parallel()
	ckptDir := filepath.Join("..", "testdata", "flint-tiny")
	goldenPath := filepath.Join("..", "testdata", "flint_tiny_golden.json")
	runTextAnchor(t, "flint-tiny", ckptDir, goldenPath)

	// Also verify the window_513 boundary checkpoints (lengths 512, 513, 514)
	// on the exact same weights with sliding_window=513.
	t.Run("Window513Boundary", func(t *testing.T) {
		raw, err := os.ReadFile(goldenPath)
		if err != nil {
			t.Fatalf("read flint golden: %v", err)
		}
		var g struct {
			Config struct {
				VocabSize int `json:"vocab_size"`
			} `json:"config"`
			Window513 struct {
				SlidingWindow int `json:"sliding_window"`
				PromptLen     int `json:"prompt_len"`
				Checkpoints   []struct {
					Len    int       `json:"len"`
					Pos    int       `json:"pos"`
					Argmax int       `json:"argmax"`
					Logits []float64 `json:"logits"`
				} `json:"checkpoints"`
			} `json:"window_513"`
		}
		if err := json.Unmarshal(raw, &g); err != nil {
			t.Fatalf("parse flint golden: %v", err)
		}

		cfgRaw, err := os.ReadFile(filepath.Join(ckptDir, "config.json"))
		if err != nil {
			t.Fatalf("read flint config: %v", err)
		}
		var cfgMap map[string]any
		if err := json.Unmarshal(cfgRaw, &cfgMap); err != nil {
			t.Fatalf("parse flint config: %v", err)
		}
		cfgMap["sliding_window"] = g.Window513.SlidingWindow
		patchedCfg, err := json.Marshal(cfgMap)
		if err != nil {
			t.Fatalf("marshal patched config: %v", err)
		}

		tmpDir := t.TempDir()
		if err := os.WriteFile(filepath.Join(tmpDir, "config.json"), patchedCfg, 0o644); err != nil {
			t.Fatal(err)
		}
		weightsBytes, err := os.ReadFile(filepath.Join(ckptDir, "model.safetensors"))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(tmpDir, "model.safetensors"), weightsBytes, 0o644); err != nil {
			t.Fatal(err)
		}

		model, err := Load(tmpDir)
		if err != nil {
			t.Fatalf("Load(flint window_513): %v", err)
		}
		defer model.Close()

		winIDs := make([]int, g.Window513.PromptLen)
		for i := range winIDs {
			winIDs[i] = (i*31 + 7) % g.Config.VocabSize
		}
		for _, cp := range g.Window513.Checkpoints {
			if cp.Len != 512 && cp.Len != 513 && cp.Len != 514 {
				continue
			}
			got, err := model.LastLogits(winIDs[:cp.Len])
			if err != nil {
				t.Fatalf("LastLogits(len=%d): %v", cp.Len, err)
			}
			gotArgmax := Argmax(got)
			cos := cosine(got, cp.Logits)
			diff := maxAbsDiff(got, cp.Logits)
			t.Logf("flint-tiny window_513 len=%d: argmax=%d cosine=%.10f max_abs_diff=%.3e", cp.Len, gotArgmax, cos, diff)
			if gotArgmax != cp.Argmax {
				t.Errorf("len=%d argmax = %d, want %d", cp.Len, gotArgmax, cp.Argmax)
			}
			if cos < 0.99999 {
				t.Errorf("len=%d cosine = %.10f < 0.99999", cp.Len, cos)
			}
			if diff > 1e-5 {
				t.Errorf("len=%d max_abs_diff = %.3e > 1e-5", cp.Len, diff)
			}
		}
	})
}

func TestAnchorLlama4Tiny(t *testing.T) {
	t.Parallel()
	runTextAnchor(
		t,
		"llama4-tiny",
		filepath.Join("..", "testdata", "llama4-tiny"),
		filepath.Join("..", "testdata", "llama4_tiny_text_golden.json"),
	)
}

func TestAnchorLagunaM1Tiny(t *testing.T) {
	t.Parallel()
	runTextAnchor(
		t,
		"laguna-m1-tiny",
		filepath.Join("..", "testdata", "laguna-m1-tiny"),
		filepath.Join("..", "testdata", "laguna_m1_tiny_text_golden.json"),
	)
}

func TestAnchorLagunaXS2Tiny(t *testing.T) {
	t.Parallel()
	runTextAnchor(
		t,
		"laguna-xs2-tiny",
		filepath.Join("..", "testdata", "laguna-xs2-tiny"),
		filepath.Join("..", "testdata", "laguna_xs2_tiny_text_golden.json"),
	)
}

func TestAnchorLagunaXS21Tiny(t *testing.T) {
	t.Parallel()
	runTextAnchor(
		t,
		"laguna-xs21-tiny",
		filepath.Join("..", "testdata", "laguna-xs21-tiny"),
		filepath.Join("..", "testdata", "laguna_xs21_tiny_text_golden.json"),
	)
}
