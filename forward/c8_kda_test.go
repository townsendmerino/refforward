package forward

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

type kdaRehearsalGolden struct {
	Shape struct {
		B int `json:"B"`
		T int `json:"T"`
		H int `json:"H"`
		K int `json:"K"`
		V int `json:"V"`
	} `json:"shape"`
	LowerBound float64         `json:"lower_bound"`
	Q          [][][][]float64 `json:"q"`
	K          [][][][]float64 `json:"k"`
	V          [][][][]float64 `json:"v"`
	RawGateIn  [][][][]float64 `json:"raw_gate_in"`
	BetaLogits [][][]float64   `json:"beta_logits"`
	ALog       []float64       `json:"A_log"`
	DTBias     [][]float64     `json:"dt_bias"`
	Gate       [][][][]float64 `json:"gate"`
	Output     [][][][]float64 `json:"output"`
}

// TestAnchorKDARehearsal anchors kdaL2NormHeads, kdaLowerboundGate, and
// kdaRecurrent against fla-org/flash-linear-attention's verbatim PyTorch
// reference (naive_kda_lowerbound_gate + naive_recurrent_kda, produced by
// goinfer scripts/pin_kda_rehearsal.py).
func TestAnchorKDARehearsal(t *testing.T) {
	t.Parallel()

	raw, err := os.ReadFile(filepath.Join("..", "testdata", "kda_rehearsal_golden.json"))
	if err != nil {
		t.Fatalf("read kda_rehearsal_golden.json: %v", err)
	}
	var want kdaRehearsalGolden
	if err := json.Unmarshal(raw, &want); err != nil {
		t.Fatalf("parse kda_rehearsal_golden.json: %v", err)
	}
	T, H, K, V := want.Shape.T, want.Shape.H, want.Shape.K, want.Shape.V
	if want.Shape.B != 1 || T == 0 || H == 0 || K == 0 || V == 0 {
		t.Fatalf("unexpected rehearsal shape: %+v", want.Shape)
	}

	flatten4D := func(src [][][]float64, heads, dim int) [][]float64 {
		out := make([][]float64, len(src))
		for pos := range src {
			row := make([]float64, heads*dim)
			for hd := range heads {
				copy(row[hd*dim:(hd+1)*dim], src[pos][hd])
			}
			out[pos] = row
		}
		return out
	}

	q := flatten4D(want.Q[0], H, K)
	k := flatten4D(want.K[0], H, K)
	v := flatten4D(want.V[0], H, V)
	rawGate := flatten4D(want.RawGateIn[0], H, K)

	dtBias := make([]float64, H*K)
	for hd := range H {
		copy(dtBias[hd*K:(hd+1)*K], want.DTBias[hd])
	}

	kdaL2NormHeads(q, H, K, kdaL2NormEps)
	kdaL2NormHeads(k, H, K, kdaL2NormEps)

	gotGate := kdaLowerboundGate(rawGate, want.ALog, dtBias, H, K, want.LowerBound)
	beta := make([][]float64, T)
	for pos := range T {
		bRow := make([]float64, H)
		for hd := range H {
			bRow[hd] = sigmoid(want.BetaLogits[0][pos][hd])
		}
		beta[pos] = bRow
	}

	gotOut, _ := kdaRecurrent(q, k, v, gotGate, beta, H, H, K, V, nil)

	var gotGateFlat, wantGateFlat []float64
	var gotOutFlat, wantOutFlat []float64
	for pos := range T {
		gotGateFlat = append(gotGateFlat, gotGate[pos]...)
		gotOutFlat = append(gotOutFlat, gotOut[pos]...)
		for hd := range H {
			wantGateFlat = append(wantGateFlat, want.Gate[0][pos][hd]...)
			wantOutFlat = append(wantOutFlat, want.Output[0][pos][hd]...)
		}
	}

	const (
		minCos  = 0.99999
		maxDiff = 1e-5
	)

	gateCos := cosine(gotGateFlat, wantGateFlat)
	gateDiff := maxAbsDiff(gotGateFlat, wantGateFlat)
	t.Logf("kda-rehearsal gate: cosine=%.10f max_abs_diff=%.3e", gateCos, gateDiff)
	if gateCos < minCos {
		t.Errorf("gate cosine = %.10f < %.5f", gateCos, minCos)
	}
	if gateDiff > maxDiff {
		t.Errorf("gate max_abs_diff = %.3e > %.0e", gateDiff, maxDiff)
	}

	outCos := cosine(gotOutFlat, wantOutFlat)
	outDiff := maxAbsDiff(gotOutFlat, wantOutFlat)
	t.Logf("kda-rehearsal output: cosine=%.10f max_abs_diff=%.3e", outCos, outDiff)
	if outCos < minCos {
		t.Errorf("output cosine = %.10f < %.5f", outCos, minCos)
	}
	if outDiff > maxDiff {
		t.Errorf("output max_abs_diff = %.3e > %.0e", outDiff, maxDiff)
	}
}

// TestAnchorBailingHybridTiny anchors bailing_hybrid (3 KDA + 1 MLA layers,
// dense layer 0 + DeepSeek-style MoE layers 1..3) against the hand-assembled
// float32 oracle golden (goinfer scripts/pin_bailing_hybrid_tiny.py).
func TestAnchorBailingHybridTiny(t *testing.T) {
	t.Parallel()
	ckptDir := filepath.Join("..", "testdata", "bailing_hybrid-tiny")
	goldenPath := filepath.Join("..", "testdata", "bailing_hybrid_forward_golden.json")
	runSummaryAnchor(t, "bailing_hybrid-tiny", ckptDir, goldenPath)

	t.Run("FullLogits", func(t *testing.T) {
		t.Parallel()
		root := os.Getenv("REFFORWARD_GOINFER_DIR")
		if root == "" {
			root = filepath.Join("..", "..", "goinfer")
		}
		fullPath := filepath.Join(root, "testdata", "bailing_hybrid_forward_full.json")
		if _, err := os.Stat(fullPath); err != nil {
			t.Skipf("gitignored bailing_hybrid_forward_full.json not found at %s (set REFFORWARD_GOINFER_DIR): %v", fullPath, err)
		}
		runForwardFullAnchor(t, "bailing_hybrid-tiny", ckptDir, goldenPath, fullPath)
	})
}
