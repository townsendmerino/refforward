package heads

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/refforward/safetensors"
)

type jevTinyCase struct {
	Kind     string    `json:"kind"`
	State    string    `json:"state"`
	Question string    `json:"question"`
	Options  []string  `json:"options"`
	Prompt   string    `json:"prompt"`
	IDs      []int     `json:"ids"`
	Logits   []float64 `json:"logits"`
	T        float64   `json:"T"`
	P        []float64 `json:"p"`
}

type jevTinyGolden struct {
	Judge     string        `json:"judge"`
	Base      string        `json:"base"`
	Reference string        `json:"reference"`
	Cases     []jevTinyCase `json:"cases"`
}

// TestAnchorJEVTinyCalibration loads the committed judge-tiny head and LoRA
// adapter and anchors JEVHead.Calibrate (temperature scaling + softmax) against
// every case in testdata/jev_head_tiny_golden.json.
func TestAnchorJEVTinyCalibration(t *testing.T) {
	t.Parallel()
	judgeDir := filepath.Join("..", "testdata", "jev-tiny")
	head, err := LoadJEVHead(judgeDir)
	if err != nil {
		t.Fatalf("LoadJEVHead(%s): %v", judgeDir, err)
	}
	defer head.Close()

	adapter, err := LoadLoRAAdapter(filepath.Join(judgeDir, head.Config().AdapterSubfolder))
	if err != nil {
		t.Fatalf("LoadLoRAAdapter: %v", err)
	}
	defer adapter.Close()
	if got := len(adapter.ModuleNames()); got != 25 {
		t.Fatalf("judge-tiny adapter modules = %d, want 25", got)
	}

	raw, err := os.ReadFile(filepath.Join("..", "testdata", "jev_head_tiny_golden.json"))
	if err != nil {
		t.Fatalf("read jev_head_tiny_golden.json: %v", err)
	}
	var g jevTinyGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse jev_head_tiny_golden.json: %v", err)
	}
	if len(g.Cases) != 5 {
		t.Fatalf("got %d cases, want 5", len(g.Cases))
	}

	const (
		minCos  = 0.99999
		maxDiff = 1e-5
	)
	for i, tc := range g.Cases {
		gotP, gotT, err := head.Calibrate(tc.Logits, tc.Kind)
		if err != nil {
			t.Fatalf("case %d (%s): Calibrate: %v", i, tc.Kind, err)
		}
		if math.Abs(gotT-tc.T) > 1e-12 {
			t.Errorf("case %d (%s): T = %g, want %g", i, tc.Kind, gotT, tc.T)
		}
		cos := cosine(gotP, tc.P)
		diff := maxAbsDiff(gotP, tc.P)
		t.Logf("case %d (%s n=%d): probs cosine=%.10f max_abs_diff=%.3e", i, tc.Kind, len(tc.Options), cos, diff)
		if cos < minCos || diff > maxDiff {
			t.Errorf("case %d (%s): cosine=%.10f max_abs_diff=%.3e (want >= %.5f, <= %.0e)",
				i, tc.Kind, cos, diff, minCos, maxDiff)
		}
	}
}

// TestAnchorJEVTinyWithHiddenOptIn anchors JEVHead.Forward (W @ h + b, slot
// slicing, and temperature-scaled softmax) against testdata/jev_head_tiny_golden.json
// when REFFORWARD_JEV_TINY_HIDDEN provides the last-token post-final-norm hidden
// states of qwen3_5-tiny + unmerged LoRA adapter.
func TestAnchorJEVTinyWithHiddenOptIn(t *testing.T) {
	t.Parallel()
	hiddenPath := os.Getenv("REFFORWARD_JEV_TINY_HIDDEN")
	if hiddenPath == "" {
		t.Skip("REFFORWARD_JEV_TINY_HIDDEN not set (set to isolate JEVHead from precomputed hidden states)")
	}

	head, err := LoadJEVHead(filepath.Join("..", "testdata", "jev-tiny"))
	if err != nil {
		t.Fatalf("LoadJEVHead: %v", err)
	}
	defer head.Close()

	raw, err := os.ReadFile(filepath.Join("..", "testdata", "jev_head_tiny_golden.json"))
	if err != nil {
		t.Fatalf("read jev_head_tiny_golden.json: %v", err)
	}
	var g jevTinyGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse jev_head_tiny_golden.json: %v", err)
	}

	hStore, err := safetensors.OpenFile(hiddenPath)
	if err != nil {
		t.Fatalf("open %s: %v", hiddenPath, err)
	}
	defer hStore.Close()

	const (
		minCos  = 0.99999
		maxDiff = 1e-5
	)
	for i, tc := range g.Cases {
		ts, err := hStore.Read(fmt.Sprintf("case_%d", i))
		if err != nil {
			t.Fatalf("read case_%d: %v", i, err)
		}
		gotL, gotP, gotT, err := head.Forward(ts.Data, tc.Kind, len(tc.Options))
		if err != nil {
			t.Fatalf("case %d Forward: %v", i, err)
		}
		cosL, diffL := cosine(gotL, tc.Logits), maxAbsDiff(gotL, tc.Logits)
		cosP, diffP := cosine(gotP, tc.P), maxAbsDiff(gotP, tc.P)
		t.Logf("case %d (%s n=%d T=%g): logits cos=%.10f diff=%.3e | probs cos=%.10f diff=%.3e",
			i, tc.Kind, len(tc.Options), gotT, cosL, diffL, cosP, diffP)
		if cosL < minCos || diffL > maxDiff {
			t.Errorf("case %d logits: cos=%.10f diff=%.3e", i, cosL, diffL)
		}
		if cosP < minCos || diffP > maxDiff {
			t.Errorf("case %d probs: cos=%.10f diff=%.3e", i, cosP, diffP)
		}
	}
}

// TestSyntheticJEVHeadAndLoRA verifies JEVHead (slot slicing for noul/score/choice,
// bias, temperature division, softmax) and LoRAAdapter (standard alpha/r and
// rsLoRA alpha/sqrt(r) scaling, rank/alpha patterns, and option rejections)
// against an independent reference.
func TestSyntheticJEVHeadAndLoRA(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(1401, 1402))

	const (
		hidden   = 16
		numSlots = 24
	)
	w := randF32(rng, numSlots*hidden, 0, 0.4)
	b := randF32(rng, numSlots, 0, 0.5)

	dir := t.TempDir()
	judgeJSON := `{
		"hidden_size": 16,
		"slots": {"num_slots": 24, "ranges": {"noul": [0, 2], "score": [2, 8], "choice": [8, 24]}, "template_version": "bare-v1"},
		"kinds": ["noul", "choice", "score"],
		"weights_mode": "unmerged",
		"adapter_subfolder": "adapter",
		"softcap": null
	}`
	calJSON := `{"version": 1, "per_kind": {"noul": 1.35, "score": 0.85, "choice": 1.7}, "per_kind_family": {}}`
	if err := os.WriteFile(filepath.Join(dir, "judge_config.json"), []byte(judgeJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "calibration.json"), []byte(calJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	writeSafetensorsFile(t, filepath.Join(dir, "head.safetensors"), []synthTensor{
		{"proj.weight", []int{numSlots, hidden}, w},
		{"proj.bias", []int{numSlots}, b},
	})

	head, err := LoadJEVHead(dir)
	if err != nil {
		t.Fatalf("LoadJEVHead: %v", err)
	}
	defer head.Close()

	h := f32To64(randF32(rng, hidden, 0, 1.2))
	fullZ := refMatVec(w, b, numSlots, hidden, h)

	cases := []struct {
		kind string
		lo   int
		n    int
		T    float64
	}{
		{"noul", 0, 2, 1.35},
		{"score", 2, 6, 0.85},
		{"choice", 8, 5, 1.7},
		{"choice", 8, 16, 1.7},
	}
	for _, tc := range cases {
		gotL, gotP, gotT, err := head.Forward(h, tc.kind, tc.n)
		if err != nil {
			t.Fatalf("Forward(%s, %d): %v", tc.kind, tc.n, err)
		}
		if gotT != tc.T {
			t.Fatalf("%s T = %g, want %g", tc.kind, gotT, tc.T)
		}
		wantL := fullZ[tc.lo : tc.lo+tc.n]
		if d := maxAbsDiff(gotL, wantL); d > 1e-12 {
			t.Fatalf("%s logits diff = %.3e", tc.kind, d)
		}
		wantP := make([]float64, tc.n)
		for i := range tc.n {
			wantP[i] = wantL[i] / tc.T
		}
		softmaxInPlace(wantP)
		if d := maxAbsDiff(gotP, wantP); d > 1e-12 {
			t.Fatalf("%s probs diff = %.3e", tc.kind, d)
		}
	}

	// Verify LoRAAdapter Delta for standard LoRA and rsLoRA.
	for _, useRS := range []bool{false, true} {
		adDir := t.TempDir()
		const (
			r      = 4
			alpha  = 12.0
			inDim  = 8
			outDim = 10
			seqLen = 3
		)
		aW := randF32(rng, r*inDim, 0, 0.5)
		bW := randF32(rng, outDim*r, 0, 0.5)
		adCfg := fmt.Sprintf(`{"peft_type":"LORA","r":%d,"lora_alpha":%g,"use_rslora":%v,"bias":"none"}`, r, alpha, useRS)
		if err := os.WriteFile(filepath.Join(adDir, "adapter_config.json"), []byte(adCfg), 0o644); err != nil {
			t.Fatal(err)
		}
		writeSafetensorsFile(t, filepath.Join(adDir, "adapter_model.safetensors"), []synthTensor{
			{"base_model.model.layers.0.q_proj.lora_A.weight", []int{r, inDim}, aW},
			{"base_model.model.layers.0.q_proj.lora_B.weight", []int{outDim, r}, bW},
		})

		ad, err := LoadLoRAAdapter(adDir)
		if err != nil {
			t.Fatalf("LoadLoRAAdapter(rs=%v): %v", useRS, err)
		}
		defer ad.Close()

		xs := make([][]float64, seqLen)
		for p := range seqLen {
			xs[p] = f32To64(randF32(rng, inDim, 0, 1.0))
		}
		got, err := ad.Delta("base_model.model.layers.0.q_proj", xs)
		if err != nil {
			t.Fatalf("Delta(rs=%v): %v", useRS, err)
		}
		scale := alpha / float64(r)
		if useRS {
			scale = alpha / math.Sqrt(float64(r))
		}
		for p := range seqLen {
			mid := refMatVec(aW, nil, r, inDim, xs[p])
			want := refMatVec(bW, nil, outDim, r, mid)
			for d := range outDim {
				want[d] *= scale
			}
			if diff := maxAbsDiff(got[p], want); diff > 1e-12 {
				t.Fatalf("LoRA(rs=%v) pos %d diff = %.3e", useRS, p, diff)
			}
		}
	}

	// Reject unsupported softcap.
	badDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(badDir, "judge_config.json"),
		[]byte(`{"hidden_size":16,"slots":{"num_slots":24,"ranges":{"noul":[0,2]}},"softcap":30.0}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadJEVHead(badDir); err == nil {
		t.Error("LoadJEVHead with softcap!=null: expected error, got nil")
	}
}

// TestLoRAAdapterPatternOrderAndRegex verifies that rank_pattern and
// alpha_pattern follow PEFT's file-order regex matching rather than Go map
// iteration order.
func TestLoRAAdapterPatternOrderAndRegex(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(1501, 1502))

	// First pattern matches via regex ("layers\\.[01]\\.q_proj"), second is a
	// broader suffix ("q_proj"). In file order, the first match must win
	// deterministically (rank 2, alpha 10 -> scale 5.0), and reversing the two
	// entries must pick rank 4, alpha 12 -> scale 3.0.
	runCase := func(t *testing.T, rankPat, alphaPat string, wantRank int, wantScale float64) {
		t.Helper()
		dir := t.TempDir()
		cfg := fmt.Sprintf(`{
			"peft_type":"LORA","r":8,"lora_alpha":16,"bias":"none",
			"rank_pattern":%s,
			"alpha_pattern":%s
		}`, rankPat, alphaPat)
		if err := os.WriteFile(filepath.Join(dir, "adapter_config.json"), []byte(cfg), 0o644); err != nil {
			t.Fatal(err)
		}
		writeSafetensorsFile(t, filepath.Join(dir, "adapter_model.safetensors"), []synthTensor{
			{"base_model.model.layers.0.q_proj.lora_A.weight", []int{wantRank, 6}, randF32(rng, wantRank*6, 0, 0.2)},
			{"base_model.model.layers.0.q_proj.lora_B.weight", []int{6, wantRank}, randF32(rng, 6*wantRank, 0, 0.2)},
		})
		ad, err := LoadLoRAAdapter(dir)
		if err != nil {
			t.Fatalf("LoadLoRAAdapter: %v", err)
		}
		defer ad.Close()
		mods := ad.Modules()
		if len(mods) != 1 || mods[0].Rank != wantRank || math.Abs(mods[0].Scale-wantScale) > 1e-12 {
			t.Fatalf("got rank=%d scale=%g, want rank=%d scale=%g", mods[0].Rank, mods[0].Scale, wantRank, wantScale)
		}
	}

	t.Run("regex_first_wins", func(t *testing.T) {
		runCase(t,
			`{"layers\\.[01]\\.q_proj": 2, "q_proj": 4}`,
			`{"layers\\.[01]\\.q_proj": 10, "q_proj": 12}`,
			2, 5.0)
	})
	t.Run("broad_first_wins", func(t *testing.T) {
		runCase(t,
			`{"q_proj": 4, "layers\\.0\\.q_proj": 2}`,
			`{"q_proj": 12, "layers\\.0\\.q_proj": 10}`,
			4, 3.0)
	})
}
