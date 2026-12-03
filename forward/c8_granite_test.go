package forward

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

type graniteMambaOpGolden struct {
	Dims struct {
		Hidden  int     `json:"hidden"`
		NHeads  int     `json:"n_heads"`
		HeadDim int     `json:"head_dim"`
		DState  int     `json:"d_state"`
		NGroups int     `json:"n_groups"`
		DConv   int     `json:"d_conv"`
		DInner  int     `json:"d_inner"`
		Seq     int     `json:"seq"`
		RMSEps  float64 `json:"rms_eps"`
	} `json:"dims"`
	Weights struct {
		InProj  []float64 `json:"in_proj"`
		Conv1dW []float64 `json:"conv1d_w"`
		Conv1dB []float64 `json:"conv1d_b"`
		ALog    []float64 `json:"A_log"`
		D       []float64 `json:"D"`
		DtBias  []float64 `json:"dt_bias"`
		Norm    []float64 `json:"norm"`
		OutProj []float64 `json:"out_proj"`
	} `json:"weights"`
	Input  []float64 `json:"input"`
	Output []float64 `json:"output"`
}

// TestAnchorGraniteMambaOp anchors the isolated GraniteMoeHybridMambaLayer
// forward pass (n_groups=2, non-trivial D/dt_bias/norm/conv1d.bias) against
// testdata/granite_mamba_golden.json (scripts/pin_granite_mamba.py).
func TestAnchorGraniteMambaOp(t *testing.T) {
	t.Parallel()

	raw, err := os.ReadFile(filepath.Join("..", "testdata", "granite_mamba_golden.json"))
	if err != nil {
		t.Fatalf("read granite_mamba_golden.json: %v", err)
	}
	var g graniteMambaOpGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse granite_mamba_golden.json: %v", err)
	}

	d := g.Dims
	convDim := d.DInner + 2*d.NGroups*d.DState
	projDim := d.DInner + convDim + d.NHeads
	f32 := func(xs []float64) []float32 {
		out := make([]float32, len(xs))
		for i, v := range xs {
			out[i] = float32(v)
		}
		return out
	}

	dir := t.TempDir()
	writeC6SynthCheckpoint(t, dir, `{}`, []c6SynthTensor{
		{"mamba.in_proj.weight", []int{projDim, d.Hidden}, f32(g.Weights.InProj)},
		{"mamba.conv1d.weight", []int{convDim, 1, d.DConv}, f32(g.Weights.Conv1dW)},
		{"mamba.conv1d.bias", []int{convDim}, f32(g.Weights.Conv1dB)},
		{"mamba.A_log", []int{d.NHeads}, f32(g.Weights.ALog)},
		{"mamba.D", []int{d.NHeads}, f32(g.Weights.D)},
		{"mamba.dt_bias", []int{d.NHeads}, f32(g.Weights.DtBias)},
		{"mamba.norm.weight", []int{d.DInner}, f32(g.Weights.Norm)},
		{"mamba.out_proj.weight", []int{d.Hidden, d.DInner}, f32(g.Weights.OutProj)},
	})

	store, err := safetensors.OpenDir(dir)
	if err != nil {
		t.Fatalf("OpenDir: %v", err)
	}
	defer store.Close()

	cfg := config.Llama{
		HiddenSize: d.Hidden,
		Mamba2: config.Mamba2Config{
			NumHeads:       d.NHeads,
			HeadDim:        d.HeadDim,
			StateSize:      d.DState,
			NumGroups:      d.NGroups,
			ConvKernelSize: d.DConv,
			ConvBias:       true,
			ProjBias:       false,
			TimeStepLimit:  [2]float64{0.0, math.Inf(1)},
			RMSNormEps:     d.RMSEps,
			NormBeforeGate: false,
			NormGroups:     1,
		},
	}
	ml, err := loadMamba2Layer(cfg, store, "mamba.")
	if err != nil {
		t.Fatalf("loadMamba2Layer: %v", err)
	}

	in := make([][]float64, d.Seq)
	for pos := range d.Seq {
		in[pos] = g.Input[pos*d.Hidden : (pos+1)*d.Hidden]
	}
	got2D := evalMamba2(ml, in, d.Hidden)
	got := make([]float64, 0, d.Seq*d.Hidden)
	for _, row := range got2D {
		got = append(got, row...)
	}

	cos := cosine(got, g.Output)
	diff := maxAbsDiff(got, g.Output)
	t.Logf("granite_mamba_op anchor: seq=%d hidden=%d cosine=%.10f max_abs_diff=%.3e", d.Seq, d.Hidden, cos, diff)
	if cos < 0.99999 {
		t.Errorf("cosine = %.10f < 0.99999 (max_abs_diff=%.3e)", cos, diff)
	}
	if diff > 1e-5 {
		t.Errorf("max_abs_diff = %.3e > 1e-5 (cosine=%.10f)", diff, cos)
	}
}

// TestAnchorGraniteTiny anchors the full 4-layer GraniteMoeHybrid checkpoint
// (mamba + attention + MoE + shared_mlp + Granite multipliers) against
// testdata/granite_tiny_text_golden.json. The checkpoint is gitignored in
// goinfer, so it is read via REFFORWARD_GOINFER_DIR and skipped when absent.
func TestAnchorGraniteTiny(t *testing.T) {
	t.Parallel()
	ckptDir := requireGoinferFixtureDir(t, "granite-tiny")
	runTextAnchor(
		t,
		"granite-tiny",
		ckptDir,
		filepath.Join("..", "testdata", "granite_tiny_text_golden.json"),
	)
}
