package forward

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

func requireGoinferFixtureDir(t *testing.T, sub string) string {
	t.Helper()
	root := os.Getenv("REFFORWARD_GOINFER_DIR")
	if root == "" {
		root = filepath.Join("..", "..", "goinfer")
	}
	dir := filepath.Join(root, "testdata", sub)
	if _, err := os.Stat(filepath.Join(dir, "model.safetensors")); err != nil {
		t.Skipf("goinfer fixture %s not found at %s (set REFFORWARD_GOINFER_DIR): %v", sub, dir, err)
	}
	return dir
}

func TestAnchorGemma1Tiny(t *testing.T) {
	t.Parallel()
	runForwardFullAnchor(
		t,
		"gemma1-tiny",
		filepath.Join("..", "testdata", "gemma1-tiny"),
		filepath.Join("..", "testdata", "gemma1_forward_golden.json"),
		filepath.Join("..", "testdata", "gemma1_forward_full.json"),
	)
}

func TestAnchorGemma2Tiny(t *testing.T) {
	t.Parallel()
	runForwardFullAnchor(
		t,
		"gemma2-tiny",
		filepath.Join("..", "testdata", "gemma2-tiny"),
		filepath.Join("..", "testdata", "gemma2_forward_golden.json"),
		filepath.Join("..", "testdata", "gemma2_forward_full.json"),
	)
}

func TestAnchorGemma2HDTiny(t *testing.T) {
	t.Parallel()
	runForwardFullAnchor(
		t,
		"gemma2-hd-tiny",
		filepath.Join("..", "testdata", "gemma2-hd-tiny"),
		filepath.Join("..", "testdata", "gemma2-hd_forward_golden.json"),
		filepath.Join("..", "testdata", "gemma2-hd_forward_full.json"),
	)
}

func TestAnchorGemma3VLTiny(t *testing.T) {
	t.Parallel()
	runTextAnchor(
		t,
		"gemma3-vl-tiny",
		filepath.Join("..", "testdata", "gemma3-vl-tiny"),
		filepath.Join("..", "testdata", "gemma3_vl_tiny_text_golden.json"),
	)
}

// TestAnchorGemma3RealOptIn anchors the released google/gemma-3-270m against HF's
// float32 next-token logits (top 32 and 256 sampled ids) when REFFORWARD_MODELS_DIR
// points at a directory containing gemma-3-270m/.
func TestAnchorGemma3RealOptIn(t *testing.T) {
	t.Parallel()
	ckptDir := requireEncoderModelDir(t, "gemma-3-270m")
	raw, err := os.ReadFile(filepath.Join("..", "testdata", "gemma_forward_golden.json"))
	if err != nil {
		t.Fatalf("read gemma_forward_golden.json: %v", err)
	}
	var g gpt2SummaryGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse gemma_forward_golden.json: %v", err)
	}
	m, err := Load(ckptDir)
	if err != nil {
		t.Fatalf("Load(gemma-3-270m): %v", err)
	}
	defer m.Close()
	logits, err := m.LastLogits(g.IDs)
	if err != nil {
		t.Fatalf("LastLogits: %v", err)
	}
	if len(logits) != g.VocabSize || Argmax(logits) != g.Argmax {
		t.Fatalf("vocab=%d argmax=%d, want %d and %d", len(logits), Argmax(logits), g.VocabSize, g.Argmax)
	}
	pairs := slices.Concat(g.TopK, g.Sample)
	if len(pairs) == 0 {
		t.Fatal("golden has no top_k or sample logits")
	}
	var got, want []float64
	for _, kv := range pairs {
		got = append(got, logits[int(kv[0])])
		want = append(want, kv[1])
	}
	cos, diff := cosine(got, want), maxAbsDiff(got, want)
	t.Logf("gemma-3-270m anchor: argmax=%d, %d logits, cosine=%.10f max_abs_diff=%.3e", g.Argmax, len(pairs), cos, diff)
	// HF in full float64 is 1.08e-5 from this float32 golden, the same distance as
	// refforward (docs/anchors.md, "Gemma 3 270M bar").
	if cos < 0.99999 || diff > 2e-5 {
		t.Errorf("cosine=%.10f max_abs_diff=%.3e, want >= 0.99999 and <= 2e-5", cos, diff)
	}
}

func TestAnchorGemma4MoEKVTiny(t *testing.T) {
	t.Parallel()
	runTextAnchor(
		t,
		"gemma4-moe-kv-tiny",
		filepath.Join("..", "testdata", "gemma4-moe-kv-tiny"),
		filepath.Join("..", "testdata", "gemma4_moe_kv_forward_golden.json"),
	)
}

// TestGemma4MoEKVTiny32Smoke verifies the width-32 sibling checkpoint loads and
// runs cleanly (pin_gemma4_moe_kv_forward.py does not keep a golden for tiny32).
func TestGemma4MoEKVTiny32Smoke(t *testing.T) {
	t.Parallel()
	m, err := Load(filepath.Join("..", "testdata", "gemma4-moe-kv-tiny32"))
	if err != nil {
		t.Fatalf("Load(gemma4-moe-kv-tiny32): %v", err)
	}
	defer m.Close()
	cfg := m.Config()
	if cfg.IntermediateSize != 64 || cfg.MoE.IntermediateSize != 32 || !cfg.Layers[1].VFromK {
		t.Fatalf("unexpected tiny32 config: %+v", cfg)
	}
	logits, err := m.LastLogits([]int{1, 7, 42, 100, 5, 200, 13, 88})
	if err != nil {
		t.Fatalf("LastLogits: %v", err)
	}
	if len(logits) != cfg.VocabSize {
		t.Fatalf("len(logits) = %d, want %d", len(logits), cfg.VocabSize)
	}
	for i, v := range logits {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("logits[%d] = %g (non-finite)", i, v)
		}
	}
}

func TestAnchorGemma4DenseTwoGeomTiny(t *testing.T) {
	t.Parallel()
	ckptDir := requireGoinferFixtureDir(t, "gemma4-dense-twogeom-tiny")
	runTextAnchor(
		t,
		"gemma4-dense-twogeom-tiny",
		ckptDir,
		filepath.Join("..", "testdata", "gemma4_dense_twogeom_golden.json"),
	)
}

func TestAnchorGemma4MoETiny(t *testing.T) {
	t.Parallel()
	ckptDir := requireGoinferFixtureDir(t, "gemma4-moe-tiny")
	runTextAnchor(
		t,
		"gemma4-moe-tiny",
		ckptDir,
		filepath.Join("..", "testdata", "gemma4_moe_forward_golden.json"),
	)
}

func TestAnchorGemma4VLBidirTiny(t *testing.T) {
	t.Parallel()
	ckptDir := requireGoinferFixtureDir(t, "gemma4-vl-bidir-tiny")
	runTextAnchor(
		t,
		"gemma4-vl-bidir-tiny",
		ckptDir,
		filepath.Join("..", "testdata", "gemma4_vl_bidir_tiny_text_golden.json"),
	)
}

type gemma4EModelGolden struct {
	FFNWidths       []int       `json:"ffn_widths"`
	PromptIDs       []int       `json:"prompt_ids"`
	Argmax          []int       `json:"argmax"`
	Logits          [][]float64 `json:"logits"`
	PLEInputs       [][]float64 `json:"ple_inputs"`
	NNew            int         `json:"n_new"`
	ContinuationIDs []int       `json:"continuation_ids"`
}

func TestAnchorGemma4EModelTiny(t *testing.T) {
	t.Parallel()
	ckptDir := requireGoinferFixtureDir(t, "gemma4-emodel-tiny")

	raw, err := os.ReadFile(filepath.Join("..", "testdata", "gemma4_emodel_tiny_golden.json"))
	if err != nil {
		t.Fatalf("read gemma4_emodel_tiny_golden.json: %v", err)
	}
	var g gemma4EModelGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse gemma4_emodel_tiny_golden.json: %v", err)
	}

	m, err := Load(ckptDir)
	if err != nil {
		t.Fatalf("Load(gemma4-emodel-tiny): %v", err)
	}
	defer m.Close()

	// Verify FFN widths match double-wide MLP expectation.
	gotWidths := make([]int, len(m.Config().Layers))
	for i, lc := range m.Config().Layers {
		gotWidths[i] = lc.IntermediateSize
	}
	if !slices.Equal(gotWidths, g.FFNWidths) {
		t.Fatalf("ffn_widths = %v, want %v", gotWidths, g.FFNWidths)
	}

	// Verify PLE inputs per position.
	gotPLE, err := m.PLEInputs(g.PromptIDs)
	if err != nil {
		t.Fatalf("PLEInputs: %v", err)
	}
	var worstPLE float64
	minPLECos := 1.0
	for pos := range g.PLEInputs {
		d := maxAbsDiff(gotPLE[pos], g.PLEInputs[pos])
		c := cosine(gotPLE[pos], g.PLEInputs[pos])
		worstPLE = max(worstPLE, d)
		minPLECos = min(minPLECos, c)
	}
	t.Logf("gemma4-emodel-tiny PLE: min_cos=%.10f max_abs_diff=%.3e", minPLECos, worstPLE)
	if minPLECos < 0.99999 || worstPLE > 1e-5 {
		t.Errorf("PLE mismatch: min_cos=%.10f max_abs_diff=%.3e", minPLECos, worstPLE)
	}

	// Verify logits and argmax at every prompt position.
	allLogits, err := m.AllLogits(g.PromptIDs)
	if err != nil {
		t.Fatalf("AllLogits: %v", err)
	}
	if len(allLogits) != len(g.Logits) {
		t.Fatalf("len(allLogits) = %d, want %d", len(allLogits), len(g.Logits))
	}
	var worstLogit float64
	minLogitCos := 1.0
	for pos := range g.Logits {
		if Argmax(allLogits[pos]) != g.Argmax[pos] {
			t.Errorf("pos %d argmax = %d, want %d", pos, Argmax(allLogits[pos]), g.Argmax[pos])
		}
		d := maxAbsDiff(allLogits[pos], g.Logits[pos])
		c := cosine(allLogits[pos], g.Logits[pos])
		worstLogit = max(worstLogit, d)
		minLogitCos = min(minLogitCos, c)
	}
	t.Logf("gemma4-emodel-tiny all-pos logits (%d pos): min_cos=%.10f max_abs_diff=%.3e", len(g.Logits), minLogitCos, worstLogit)
	if minLogitCos < 0.99999 || worstLogit > 1e-5 {
		t.Errorf("all-pos logits mismatch: min_cos=%.10f max_abs_diff=%.3e", minLogitCos, worstLogit)
	}

	// Verify greedy continuation.
	_, cont, err := m.GreedyContinue(g.PromptIDs, g.NNew)
	if err != nil {
		t.Fatalf("GreedyContinue: %v", err)
	}
	if !slices.Equal(cont, g.ContinuationIDs) {
		t.Errorf("continuation_ids = %v, want %v", cont, g.ContinuationIDs)
	}
}

type gemma4MoEFFNGolden struct {
	Dims struct {
		Hidden     int     `json:"hidden"`
		DenseInter int     `json:"dense_inter"`
		MoEInter   int     `json:"moe_inter"`
		NumExperts int     `json:"num_experts"`
		TopK       int     `json:"top_k"`
		Seq        int     `json:"seq"`
		RMSEps     float64 `json:"rms_eps"`
	} `json:"dims"`
	Weights map[string][]float64 `json:"weights"`
	Input   []float64            `json:"input"`
	Output  []float64            `json:"output"`
}

func makeF32View(vals []float64, shape ...int) safetensors.View {
	buf := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(float32(v)))
	}
	return safetensors.View{
		DType: "F32",
		Shape: shape,
		Raw:   buf,
	}
}

// TestAnchorGemma4MoEFFN anchors evalGemma4ParallelFFN + layer_scalar directly
// against the isolated op golden testdata/gemma4_moe_ffn_golden.json.
func TestAnchorGemma4MoEFFN(t *testing.T) {
	t.Parallel()
	raw, err := os.ReadFile(filepath.Join("..", "testdata", "gemma4_moe_ffn_golden.json"))
	if err != nil {
		t.Fatalf("read gemma4_moe_ffn_golden.json: %v", err)
	}
	var g gemma4MoEFFNGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse gemma4_moe_ffn_golden.json: %v", err)
	}
	d := g.Dims
	w := g.Weights

	experts := make([]decoderExpert, d.NumExperts)
	guAll := makeF32View(w["experts_gate_up"], d.NumExperts, 2*d.MoEInter, d.Hidden)
	dAll := makeF32View(w["experts_down"], d.NumExperts, d.Hidden, d.MoEInter)
	for e := range d.NumExperts {
		guExp, err := guAll.SliceRows(e, e+1)
		if err != nil {
			t.Fatal(err)
		}
		guExp.Shape = guExp.Shape[1:]
		gV, _ := guExp.SliceRows(0, d.MoEInter)
		uV, _ := guExp.SliceRows(d.MoEInter, 2*d.MoEInter)
		dExp, err := dAll.SliceRows(e, e+1)
		if err != nil {
			t.Fatal(err)
		}
		dExp.Shape = dExp.Shape[1:]
		experts[e] = decoderExpert{
			gateWeight: contigMatrix(gV),
			upWeight:   contigMatrix(uV),
			downWeight: contigMatrix(dExp),
		}
	}

	layer := &llamaLayer{
		mlpPreNorm:       w["pre_ffn_norm"],
		mlpPostNorm:      w["post_ffn_norm"],
		gateWeight:       contigMatrix(makeF32View(w["mlp_gate"], d.DenseInter, d.Hidden)),
		upWeight:         contigMatrix(makeF32View(w["mlp_up"], d.DenseInter, d.Hidden)),
		downWeight:       contigMatrix(makeF32View(w["mlp_down"], d.Hidden, d.DenseInter)),
		intermediateSize: d.DenseInter,
		layerScalar:      w["layer_scalar"][0],
		gemma4MoE: &gemma4MoEBlock{
			postFFNNorm1:   w["post_ffn_norm_1"],
			routerScale:    w["router_scale"],
			routerProj:     contigMatrix(makeF32View(w["router_proj"], d.NumExperts, d.Hidden)),
			perExpertScale: w["per_expert_scale"],
			preFFNNorm2:    w["pre_ffn_norm_2"],
			experts:        experts,
			postFFNNorm2:   w["post_ffn_norm_2"],
		},
	}
	cfg := config.Llama{
		HiddenSize:       d.Hidden,
		IntermediateSize: d.DenseInter,
		RMSNormEps:       d.RMSEps,
		HiddenAct:        config.ActGELUNew,
		MoE: config.MoEConfig{
			NumExperts:       d.NumExperts,
			NumExpertsPerTok: d.TopK,
			IntermediateSize: d.MoEInter,
		},
	}

	inRows := make([][]float64, d.Seq)
	for pos := range d.Seq {
		inRows[pos] = append([]float64(nil), g.Input[pos*d.Hidden:(pos+1)*d.Hidden]...)
	}
	delta := evalGemma4ParallelFFN(inRows, layer, cfg)
	gotFlat := make([]float64, 0, d.Seq*d.Hidden)
	for pos := range d.Seq {
		for j := range d.Hidden {
			gotFlat = append(gotFlat, (inRows[pos][j]+delta[pos][j])*layer.layerScalar)
		}
	}

	cos := cosine(gotFlat, g.Output)
	diff := maxAbsDiff(gotFlat, g.Output)
	t.Logf("gemma4-moe-ffn anchor: cosine=%.10f max_abs_diff=%.3e", cos, diff)
	if cos < 0.99999 {
		t.Errorf("cosine = %.10f < 0.99999 (max_abs_diff=%.3e)", cos, diff)
	}
	if diff > 1e-5 {
		t.Errorf("max_abs_diff = %.3e > 1e-5 (cosine=%.10f)", diff, cos)
	}
}

type embeddingGemma2Golden struct {
	SlidingMask [][]bool `json:"sliding_mask"`
	Cases       []struct {
		IDs             []int         `json:"ids"`
		Layers          [][][]float64 `json:"layers"`
		LastHiddenState [][]float64   `json:"last_hidden_state"`
		Pooled          []float64     `json:"pooled"`
		Normalized      []float64     `json:"normalized"`
		NormalizedF64   []float64     `json:"normalized_f64"`
	} `json:"cases"`
}

func TestAnchorEmbeddingGemma2Tiny(t *testing.T) {
	t.Parallel()
	dir := filepath.Join("..", "testdata", "embeddinggemma2-tiny")
	raw, err := os.ReadFile(filepath.Join(dir, "golden.json"))
	if err != nil {
		t.Fatalf("read embeddinggemma2-tiny/golden.json: %v", err)
	}
	var g embeddingGemma2Golden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse embeddinggemma2-tiny/golden.json: %v", err)
	}

	enc, err := LoadEncoder(dir)
	if err != nil {
		t.Fatalf("LoadEncoder(embeddinggemma2-tiny): %v", err)
	}
	defer enc.Close()

	// Verify bidirectional sliding window mask cell for cell.
	sw := enc.Config().Layers[0].SlidingWindow
	seqT := len(g.SlidingMask)
	for q := range seqT {
		lo, hi := bidirWindowRange(q, seqT, sw)
		for k := range seqT {
			got := k >= lo && k < hi
			if got != g.SlidingMask[q][k] {
				t.Fatalf("sliding_mask[%d][%d] = %v, want %v (range=[%d,%d), sw=%d)", q, k, got, g.SlidingMask[q][k], lo, hi, sw)
			}
		}
	}

	for ci, tc := range g.Cases {
		lastHidden, layerStates, err := enc.HiddenStatesWithLayers(tc.IDs)
		if err != nil {
			t.Fatalf("case %d: HiddenStatesWithLayers: %v", ci, err)
		}
		if len(layerStates) != len(tc.Layers) {
			t.Fatalf("case %d: len(layers) = %d, want %d", ci, len(layerStates), len(tc.Layers))
		}
		for li := range tc.Layers {
			var gotFlat, wantFlat []float64
			for pos := range tc.Layers[li] {
				gotFlat = append(gotFlat, layerStates[li][pos]...)
				wantFlat = append(wantFlat, tc.Layers[li][pos]...)
			}
			c := cosine(gotFlat, wantFlat)
			d := maxAbsDiff(gotFlat, wantFlat)
			// The golden is float32. HF's own code run entirely in float64 differs
			// from it by up to 7.82e-5 here, and from refforward by at most 1.4e-13
			// (docs/anchors.md, "EmbeddingGemma 2 bars").
			if c < 0.99999 || d > 1e-4 {
				t.Errorf("case %d layer %d: cos=%.10f max_abs_diff=%.3e", ci, li, c, d)
			}
		}

		var gotLast, wantLast []float64
		for pos := range tc.LastHiddenState {
			gotLast = append(gotLast, lastHidden[pos]...)
			wantLast = append(wantLast, tc.LastHiddenState[pos]...)
		}
		lastCos := cosine(gotLast, wantLast)
		lastDiff := maxAbsDiff(gotLast, wantLast)

		pooled, err := PoolHiddenStates(lastHidden, config.PoolMean, false)
		if err != nil {
			t.Fatalf("case %d: PoolHiddenStates(mean, false): %v", ci, err)
		}
		normed, err := PoolHiddenStates(lastHidden, config.PoolMean, true)
		if err != nil {
			t.Fatalf("case %d: PoolHiddenStates(mean, true): %v", ci, err)
		}
		poolCos := cosine(pooled, tc.Pooled)
		poolDiff := maxAbsDiff(pooled, tc.Pooled)
		normCos := cosine(normed, tc.Normalized)
		normDiff := maxAbsDiff(normed, tc.Normalized)
		f64Cos := cosine(normed, tc.NormalizedF64)
		f64Diff := maxAbsDiff(normed, tc.NormalizedF64)
		t.Logf("embeddinggemma2-tiny case %d (L=%d): last(cos=%.10f diff=%.3e) pooled(cos=%.10f diff=%.3e) norm_f32(cos=%.10f diff=%.3e) norm_f64(cos=%.10f diff=%.3e)",
			ci, len(tc.IDs), lastCos, lastDiff, poolCos, poolDiff, normCos, normDiff, f64Cos, f64Diff)

		// Float32 golden again: HF in full float64 is 3.092e-5 from it, the same
		// distance as refforward (docs/anchors.md, "EmbeddingGemma 2 bars").
		if lastCos < 0.99999 || lastDiff > 4e-5 {
			t.Errorf("case %d last_hidden_state: cos=%.10f diff=%.3e", ci, lastCos, lastDiff)
		}
		if poolCos < 0.99999 || poolDiff > 1e-5 {
			t.Errorf("case %d pooled: cos=%.10f diff=%.3e", ci, poolCos, poolDiff)
		}
		if normCos < 0.99999 || normDiff > 1e-5 {
			t.Errorf("case %d normalized (vs f32): cos=%.10f diff=%.3e", ci, normCos, normDiff)
		}
		// HF's m64 = model.double() still casts RMSNorm, RoPE, and softmax through
		// torch.float32 (via .float() / dtype=torch.float32), leaving ~7.1e-7 floor.
		if f64Cos < 0.99999999 || f64Diff > 1e-6 {
			t.Errorf("case %d normalized (vs f64): cos=%.12f diff=%.3e", ci, f64Cos, f64Diff)
		}
	}
}
