package forward

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

func TestAnchorQwen3NextTiny(t *testing.T) {
	t.Parallel()
	runTextAnchor(
		t,
		"qwen3next-tiny",
		filepath.Join("..", "testdata", "qwen3next-tiny"),
		filepath.Join("..", "testdata", "qwen3next_tiny_text_golden.json"),
	)
}

func TestAnchorQwen35Tiny(t *testing.T) {
	t.Parallel()
	runTextAnchor(
		t,
		"qwen35-tiny",
		filepath.Join("..", "testdata", "qwen35-tiny"),
		filepath.Join("..", "testdata", "qwen35_forward_golden.json"),
	)
}

func TestAnchorQwen3_5Tiny(t *testing.T) {
	t.Parallel()
	runTextAnchor(
		t,
		"qwen3_5-tiny",
		filepath.Join("..", "testdata", "qwen3_5-tiny"),
		filepath.Join("..", "testdata", "qwen3_5_tiny_text_golden.json"),
	)
}

func TestAnchorQwen3_5MoeTiny(t *testing.T) {
	t.Parallel()
	runTextAnchor(
		t,
		"qwen3_5_moe-tiny",
		filepath.Join("..", "testdata", "qwen3_5_moe-tiny"),
		filepath.Join("..", "testdata", "qwen3_5_moe_tiny_text_golden.json"),
	)
}

func TestAnchorOlmoHybridTiny(t *testing.T) {
	t.Parallel()
	got := runSummaryAnchor(
		t,
		"olmo_hybrid-tiny",
		filepath.Join("..", "testdata", "olmo_hybrid-tiny"),
		filepath.Join("..", "testdata", "olmo_hybrid_forward_golden.json"),
	)
	// Also compare full-vocab logits when goinfer's gitignored companion
	// olmo_hybrid_forward_full.json is present on disk.
	root := os.Getenv("REFFORWARD_GOINFER_DIR")
	if root == "" {
		root = filepath.Join("..", "..", "goinfer")
	}
	fullPath := filepath.Join(root, "testdata", "olmo_hybrid_forward_full.json")
	raw, err := os.ReadFile(fullPath)
	if err != nil {
		return
	}
	var full struct {
		Argmax int       `json:"argmax"`
		Logits []float64 `json:"logits"`
	}
	if err := json.Unmarshal(raw, &full); err != nil {
		t.Fatalf("parse %s: %v", fullPath, err)
	}
	cos := cosine(got, full.Logits)
	diff := maxAbsDiff(got, full.Logits)
	t.Logf("olmo_hybrid-tiny full logits: argmax=%d cosine=%.10f max_abs_diff=%.3e", Argmax(got), cos, diff)
	if Argmax(got) != full.Argmax {
		t.Errorf("full argmax = %d, want %d", Argmax(got), full.Argmax)
	}
	if cos < 0.99999 {
		t.Errorf("full cosine = %.10f < 0.99999 (max_abs_diff=%.3e)", cos, diff)
	}
	if diff > 1e-5 {
		t.Errorf("full max_abs_diff = %.3e > 1e-5 (cosine=%.10f)", diff, cos)
	}
}

type deltaNetOpGolden struct {
	Dims struct {
		Hidden     int     `json:"hidden"`
		NumKHeads  int     `json:"num_k_heads"`
		NumVHeads  int     `json:"num_v_heads"`
		HeadKDim   int     `json:"head_k_dim"`
		HeadVDim   int     `json:"head_v_dim"`
		ConvKernel int     `json:"conv_kernel"`
		KeyDim     int     `json:"key_dim"`
		ValueDim   int     `json:"value_dim"`
		ConvDim    int     `json:"conv_dim"`
		Seq        int     `json:"seq"`
		RMSEps     float64 `json:"rms_eps"`
	} `json:"dims"`
	Weights struct {
		InProjQKV    []float64 `json:"in_proj_qkv"`
		InProjZ      []float64 `json:"in_proj_z"`
		InProjB      []float64 `json:"in_proj_b"`
		InProjA      []float64 `json:"in_proj_a"`
		Conv1dWeight []float64 `json:"conv1d_weight"`
		DtBias       []float64 `json:"dt_bias"`
		ALog         []float64 `json:"A_log"`
		NormWeight   []float64 `json:"norm_weight"`
		OutProj      []float64 `json:"out_proj"`
	} `json:"weights"`
	Input  []float64 `json:"input"`
	Output []float64 `json:"output"`
}

// TestAnchorQwen35DeltaNetOp anchors the standalone single-layer Gated DeltaNet
// primitive (conv1d + SiLU + GVA + L2 QK norm + sequential gated delta rule +
// gated RMSNorm + out_proj) against HF's torch_recurrent_gated_delta_rule golden
// (scripts/pin_qwen35_deltanet.py).
func TestAnchorQwen35DeltaNetOp(t *testing.T) {
	t.Parallel()
	raw, err := os.ReadFile(filepath.Join("..", "testdata", "qwen35_deltanet_golden.json"))
	if err != nil {
		t.Fatalf("read qwen35_deltanet_golden.json: %v", err)
	}
	var g deltaNetOpGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse qwen35_deltanet_golden.json: %v", err)
	}
	d := g.Dims

	makeMatrix := func(vals []float64, rows, cols int) weightMatrix {
		buf := make([]byte, len(vals)*4)
		for i, v := range vals {
			binary.LittleEndian.PutUint32(buf[4*i:], math.Float32bits(float32(v)))
		}
		return contigMatrix(safetensors.View{
			DType: "F32",
			Shape: []int{rows, cols},
			Raw:   buf,
		})
	}

	qkvMat := makeMatrix(g.Weights.InProjQKV, d.ConvDim, d.Hidden)
	qView, err := qkvMat.view.SliceRows(0, d.KeyDim)
	if err != nil {
		t.Fatal(err)
	}
	kView, err := qkvMat.view.SliceRows(d.KeyDim, 2*d.KeyDim)
	if err != nil {
		t.Fatal(err)
	}
	vView, err := qkvMat.view.SliceRows(2*d.KeyDim, 2*d.KeyDim+d.ValueDim)
	if err != nil {
		t.Fatal(err)
	}

	dn := &gatedDeltaNetLayer{
		qProj:      contigMatrix(qView),
		kProj:      contigMatrix(kView),
		vProj:      contigMatrix(vView),
		zProj:      makeMatrix(g.Weights.InProjZ, d.ValueDim, d.Hidden),
		bProj:      makeMatrix(g.Weights.InProjB, d.NumVHeads, d.Hidden),
		aProj:      makeMatrix(g.Weights.InProjA, d.NumVHeads, d.Hidden),
		convWeight: g.Weights.Conv1dWeight,
		dtBias:     g.Weights.DtBias,
		aLog:       g.Weights.ALog,
		normWeight: g.Weights.NormWeight,
		outProj:    makeMatrix(g.Weights.OutProj, d.Hidden, d.ValueDim),
		numKHeads:  d.NumKHeads,
		numVHeads:  d.NumVHeads,
		headKDim:   d.HeadKDim,
		headVDim:   d.HeadVDim,
		convKernel: d.ConvKernel,
		normEps:    d.RMSEps,
	}

	h := make([][]float64, d.Seq)
	for pos := range d.Seq {
		h[pos] = g.Input[pos*d.Hidden : (pos+1)*d.Hidden]
	}

	gotRows := evalGatedDeltaNet(dn, h, d.Hidden, config.ActSiLU)
	got := make([]float64, 0, d.Seq*d.Hidden)
	for _, row := range gotRows {
		got = append(got, row...)
	}

	cos := cosine(got, g.Output)
	diff := maxAbsDiff(got, g.Output)
	t.Logf("qwen35-deltanet-op anchor: cosine=%.10f max_abs_diff=%.3e", cos, diff)
	if cos < 0.99999 {
		t.Errorf("cosine = %.10f < 0.99999 (max_abs_diff=%.3e)", cos, diff)
	}
	if diff > 1e-5 {
		t.Errorf("max_abs_diff = %.3e > 1e-5 (cosine=%.10f)", diff, cos)
	}
}
