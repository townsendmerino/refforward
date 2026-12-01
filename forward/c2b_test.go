package forward

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/townsendmerino/refforward/config"
)

func TestAnchorSpark25Tiny(t *testing.T) {
	t.Parallel()
	runTextAnchor(
		t,
		"spark2-5-tiny",
		filepath.Join("..", "testdata", "spark2-5-tiny"),
		filepath.Join("..", "testdata", "spark2_5_tiny_text_golden.json"),
	)
}

func TestAnchorGlmOcrTiny(t *testing.T) {
	t.Parallel()
	// glm-ocr-tiny sharpens linear weights to std 0.25 (logits max_abs=5.384, ~11x
	// larger than standard 0.02-init tiny fixtures) over a 48-token prompt, so f64
	// vs the f32 golden differs by ~1.6e-5 (HF's own float64 forward differs from
	// this f32 golden by 1.667e-5). Bound tightly at 2e-5.
	runTextAnchorWithMaxDiff(
		t,
		"glm-ocr-tiny",
		filepath.Join("..", "testdata", "glm-ocr-tiny"),
		filepath.Join("..", "testdata", "glm_ocr_tiny_golden.json"),
		2e-5,
	)
}

func TestAnchorQwen25VLTiny(t *testing.T) {
	t.Parallel()
	runTextAnchor(
		t,
		"qwen25vl-tiny",
		filepath.Join("..", "testdata", "qwen25vl-tiny"),
		filepath.Join("..", "testdata", "qwen25vl_tiny_text_golden.json"),
	)
}

func TestAnchorQwen3VLTiny(t *testing.T) {
	t.Parallel()
	runTextAnchor(
		t,
		"qwen3vl-tiny",
		filepath.Join("..", "testdata", "qwen3vl-tiny"),
		filepath.Join("..", "testdata", "qwen3vl_tiny_text_golden.json"),
	)
}

type ropeOpGolden struct {
	HeadDim      int           `json:"head_dim"`
	Heads        int           `json:"heads"`
	MRoPESection [3]int        `json:"mrope_section"`
	RopeTheta    float64       `json:"rope_theta"`
	Positions    [][3]int      `json:"positions"`
	QIn          [][][]float64 `json:"q_in"`
	QOut         [][][]float64 `json:"q_out"`
}

// TestAnchorGlmOcrRoPE anchors pairwise M-RoPE at real geometry (head_dim=128,
// mrope_section=[16,24,24], theta=10000) across 32 positions mixing equal text
// streams with unequal (t, h, w) image grids against HF's GlmOcrTextRotaryEmbedding.
func TestAnchorGlmOcrRoPE(t *testing.T) {
	t.Parallel()

	raw, err := os.ReadFile(filepath.Join("..", "testdata", "glm_ocr_rope_golden.json"))
	if err != nil {
		t.Fatalf("read glm_ocr_rope_golden.json: %v", err)
	}
	var want ropeOpGolden
	if err := json.Unmarshal(raw, &want); err != nil {
		t.Fatalf("parse glm_ocr_rope_golden.json: %v", err)
	}

	invFreq := ropeInvFreq(want.HeadDim, want.RopeTheta)
	streams := mropeStreamMap(config.MRoPEPairwise, want.MRoPESection, want.HeadDim/2)

	var gotFlat, wantFlat []float64
	for posIdx, pos := range want.Positions {
		vec := make([]float64, want.Heads*want.HeadDim)
		for h := range want.Heads {
			copy(vec[h*want.HeadDim:(h+1)*want.HeadDim], want.QIn[posIdx][h])
		}
		applyRoPE(vec, want.Heads, want.HeadDim, pos, invFreq, 1.0, config.MRoPEPairwise, streams)
		gotFlat = append(gotFlat, vec...)
		for h := range want.Heads {
			wantFlat = append(wantFlat, want.QOut[posIdx][h]...)
		}
	}

	cos := cosine(gotFlat, wantFlat)
	diff := maxAbsDiff(gotFlat, wantFlat)
	t.Logf("glm-ocr-rope anchor (%d positions, head_dim=%d): cosine=%.10f max_abs_diff=%.3e",
		len(want.Positions), want.HeadDim, cos, diff)

	const minCos = 0.99999
	if cos < minCos {
		t.Errorf("cosine = %.10f < %.5f (max_abs_diff=%.3e)", cos, minCos, diff)
	}
	// Positions reach 251, where 1 ULP of HF's float32 inv_freq*pos is ~6.4e-6 rad
	// (times |q| ~ 2.7 -> ~1.7e-5 in float64 vs the float32 golden). Bound at 2e-5.
	const maxDiff = 2e-5
	if diff > maxDiff {
		t.Errorf("max_abs_diff = %.3e > %.0e (cosine=%.10f)", diff, maxDiff, cos)
	}
}

func runTextAnchorWithMaxDiff(t *testing.T, label, ckptDir, goldenPath string, maxDiff float64) {
	t.Helper()

	goldenRaw, err := os.ReadFile(goldenPath)
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var want anchorGolden
	if err := json.Unmarshal(goldenRaw, &want); err != nil {
		t.Fatalf("parse golden: %v", err)
	}

	model, err := Load(ckptDir)
	if err != nil {
		t.Fatalf("Load(%s): %v", label, err)
	}
	defer model.Close()

	gotLogits, gotCont, err := model.GreedyContinue(want.PromptIDs, want.NNew)
	if err != nil {
		t.Fatalf("GreedyContinue: %v", err)
	}
	if len(gotLogits) != len(want.LastLogits) {
		t.Fatalf("len(logits) = %d, want %d", len(gotLogits), len(want.LastLogits))
	}

	gotArgmax := Argmax(gotLogits)
	cos := cosine(gotLogits, want.LastLogits)
	diff := maxAbsDiff(gotLogits, want.LastLogits)
	t.Logf("%s anchor: argmax=%d cont=%v cosine=%.10f max_abs_diff=%.3e", label, gotArgmax, gotCont, cos, diff)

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
	if diff > maxDiff {
		t.Errorf("max_abs_diff(last_logits) = %.3e > %.0e (cosine=%.10f)", diff, maxDiff, cos)
	}
}

type glmOcrMRoPEGolden struct {
	PromptIDs                  []int       `json:"prompt_ids"`
	ImageStart                 int         `json:"image_start"`
	NImageTokens               int         `json:"n_image_tokens"`
	Positions                  [][3]int    `json:"positions"`
	ImageFeatures              [][]float64 `json:"image_features"`
	Argmax                     int         `json:"argmax"`
	LastLogits                 []float64   `json:"last_logits"`
	ScalarPositionLogitsCosine float64     `json:"scalar_position_logits_cosine"`
	NNew                       int         `json:"n_new"`
	ContinuationIDs            []int       `json:"continuation_ids"`
}

// TestAnchorGlmOcrTinyMRoPE anchors the full glm_ocr text decoder under unequal
// 3-stream M-RoPE positions using the golden's pre-computed image_features
// (no vision tower) and verifies greedy continuation at shifted scalar positions.
func TestAnchorGlmOcrTinyMRoPE(t *testing.T) {
	t.Parallel()

	raw, err := os.ReadFile(filepath.Join("..", "testdata", "glm_ocr_tiny_mrope_golden.json"))
	if err != nil {
		t.Fatalf("read glm_ocr_tiny_mrope_golden.json: %v", err)
	}
	var want glmOcrMRoPEGolden
	if err := json.Unmarshal(raw, &want); err != nil {
		t.Fatalf("parse glm_ocr_tiny_mrope_golden.json: %v", err)
	}

	model, err := Load(filepath.Join("..", "testdata", "glm-ocr-tiny"))
	if err != nil {
		t.Fatalf("Load(glm-ocr-tiny): %v", err)
	}
	defer model.Close()

	buildEmbeds := func(extraIDs []int) [][]float64 {
		ids := append(slices.Clone(want.PromptIDs), extraIDs...)
		x, err := model.embed(ids)
		if err != nil {
			t.Fatalf("embed: %v", err)
		}
		for i := range want.NImageTokens {
			copy(x[want.ImageStart+i], want.ImageFeatures[i])
		}
		return x
	}

	gotLogits, err := model.forwardEmbeds(buildEmbeds(nil), want.Positions, 1, 1, time.Now(), nil)
	if err != nil {
		t.Fatalf("forwardEmbeds: %v", err)
	}

	// Greedy continuation resumes scalar positions one past the last prompt position.
	lastPos := want.Positions[len(want.Positions)-1][0]
	curPos := slices.Clone(want.Positions)
	var extra []int
	gotCont := make([]int, 0, want.NNew)
	next := Argmax(gotLogits)
	gotCont = append(gotCont, next)
	extra = append(extra, next)
	for step := 1; step < want.NNew; step++ {
		p := lastPos + step
		curPos = append(curPos, [3]int{p, p, p})
		lg, err := model.forwardEmbeds(buildEmbeds(extra), curPos, 1, 1, time.Now(), nil)
		if err != nil {
			t.Fatalf("forwardEmbeds step %d: %v", step, err)
		}
		next = Argmax(lg)
		gotCont = append(gotCont, next)
		extra = append(extra, next)
	}

	gotArgmax := Argmax(gotLogits)
	cos := cosine(gotLogits, want.LastLogits)
	diff := maxAbsDiff(gotLogits, want.LastLogits)
	t.Logf("glm-ocr-tiny-mrope anchor: argmax=%d cont=%v cosine=%.10f max_abs_diff=%.3e",
		gotArgmax, gotCont, cos, diff)

	if gotArgmax != want.Argmax {
		t.Errorf("argmax = %d, want %d (cosine=%.10f, max_abs_diff=%.3e)", gotArgmax, want.Argmax, cos, diff)
	}
	if !slices.Equal(gotCont, want.ContinuationIDs) {
		t.Errorf("continuation_ids = %v, want %v", gotCont, want.ContinuationIDs)
	}
	const minCos = 0.99999
	if cos < minCos {
		t.Errorf("cosine = %.10f < %.5f (max_abs_diff=%.3e)", cos, minCos, diff)
	}
	const maxDiff = 1e-5
	if diff > maxDiff {
		t.Errorf("max_abs_diff = %.3e > %.0e (cosine=%.10f)", diff, maxDiff, cos)
	}

	// Confirm the same embeddings with scalar positions diverge just as HF recorded.
	plainLogits, err := model.forwardEmbeds(buildEmbeds(nil), defaultPositions(len(want.PromptIDs)), 1, 1, time.Now(), nil)
	if err != nil {
		t.Fatalf("forwardEmbeds(plain): %v", err)
	}
	plainCos := cosine(gotLogits, plainLogits)
	if math.Abs(plainCos-want.ScalarPositionLogitsCosine) > 1e-5 {
		t.Errorf("scalar-position cosine = %.6f, want %.6f", plainCos, want.ScalarPositionLogitsCosine)
	}
}

// TestMRoPELayoutsDivergent tests chunked (Qwen2.5-VL), interleaved (Qwen3-VL),
// and pairwise (GLM-OCR) M-RoPE on unequal 3-stream positions — covering what
// text-only Qwen2.5-VL and Qwen3-VL fixtures cannot observe when T == H == W.
func TestMRoPELayoutsDivergent(t *testing.T) {
	t.Parallel()

	// Verify exact stream-assignment tables against HF's formulas.
	if got, want := mropeStreamMap(config.MRoPEChunked, [3]int{4, 2, 2}, 8), []int{0, 0, 0, 0, 1, 1, 2, 2}; !slices.Equal(got, want) {
		t.Fatalf("chunked [4,2,2] = %v, want %v", got, want)
	}
	if got, want := mropeStreamMap(config.MRoPEInterleaved, [3]int{4, 2, 2}, 8), []int{0, 1, 2, 0, 1, 2, 0, 0}; !slices.Equal(got, want) {
		t.Fatalf("interleaved [4,2,2] = %v, want %v", got, want)
	}
	if got, want := mropeStreamMap(config.MRoPEPairwise, [3]int{4, 2, 2}, 8), []int{0, 0, 0, 0, 1, 1, 2, 2}; !slices.Equal(got, want) {
		t.Fatalf("pairwise [4,2,2] = %v, want %v", got, want)
	}
	// Asymmetric H != W: H occupies 1,4,7; W occupies 2,5; index 8 stays T.
	if got, want := mropeStreamMap(config.MRoPEInterleaved, [3]int{5, 3, 2}, 10), []int{0, 1, 2, 0, 1, 2, 0, 1, 0, 0}; !slices.Equal(got, want) {
		t.Fatalf("interleaved [5,3,2] = %v, want %v", got, want)
	}
	// Real Qwen3-VL section [24, 20, 20] over 64 frequency pairs: [T,H,W]*20 + [T,T,T,T].
	q3Real := mropeStreamMap(config.MRoPEInterleaved, [3]int{24, 20, 20}, 64)
	for i := range 60 {
		if q3Real[i] != i%3 {
			t.Fatalf("qwen3-vl real interleaved[%d] = %d, want %d", i, q3Real[i], i%3)
		}
	}
	for i := 60; i < 64; i++ {
		if q3Real[i] != 0 {
			t.Fatalf("qwen3-vl real interleaved tail[%d] = %d, want 0", i, q3Real[i])
		}
	}

	// Verify applyRoPE element-by-element on unequal (T=10, H=37, W=83) for all three layouts.
	const headDim = 16
	const half = headDim / 2
	section := [3]int{4, 2, 2}
	invFreq := ropeInvFreq(headDim, 10000.0)
	pos := [3]int{10, 37, 83}
	base := make([]float64, headDim)
	for i := range base {
		base[i] = float64(i+1) * 0.13
	}

	checkLayout := func(name string, layout config.MRoPELayout, wantStreams []int, pairwise bool) []float64 {
		vec := slices.Clone(base)
		streams := mropeStreamMap(layout, section, half)
		applyRoPE(vec, 1, headDim, pos, invFreq, 1.0, layout, streams)
		for i := range half {
			angle := float64(pos[wantStreams[i]]) * invFreq[i]
			c, s := math.Cos(angle), math.Sin(angle)
			var i1, i2 int
			if pairwise {
				i1, i2 = 2*i, 2*i+1
			} else {
				i1, i2 = i, i+half
			}
			want1 := base[i1]*c - base[i2]*s
			want2 := base[i2]*c + base[i1]*s
			if math.Abs(vec[i1]-want1) > 1e-12 || math.Abs(vec[i2]-want2) > 1e-12 {
				t.Fatalf("%s pair %d: got (%g,%g), want (%g,%g)", name, i, vec[i1], vec[i2], want1, want2)
			}
		}
		return vec
	}

	outChunked := checkLayout("chunked", config.MRoPEChunked, []int{0, 0, 0, 0, 1, 1, 2, 2}, false)
	outInterleaved := checkLayout("interleaved", config.MRoPEInterleaved, []int{0, 1, 2, 0, 1, 2, 0, 0}, false)
	outPairwise := checkLayout("pairwise", config.MRoPEPairwise, []int{0, 0, 0, 0, 1, 1, 2, 2}, true)

	if d := maxAbsDiff(outChunked, outInterleaved); d < 0.1 {
		t.Fatalf("chunked vs interleaved diff = %.3e, want > 0.1", d)
	}
	if d := maxAbsDiff(outChunked, outPairwise); d < 0.1 {
		t.Fatalf("chunked vs pairwise diff = %.3e, want > 0.1", d)
	}

	// Verify both Qwen2.5-VL and Qwen3-VL models respond to unequal H and W streams
	// via LastLogitsWithPositions, and match LastLogits bit-for-bit on equal streams.
	ids := []int{2, 7, 42, 100, 5, 200, 13, 88}
	equalPos := defaultPositions(len(ids))
	diffH := slices.Clone(equalPos)
	diffW := slices.Clone(equalPos)
	for i := 2; i < 6; i++ {
		diffH[i] = [3]int{2, 2 + (i - 2), 2}
		diffW[i] = [3]int{2, 2, 2 + (i - 2)}
	}
	for _, tc := range []struct {
		name string
		dir  string
	}{
		{"qwen25vl-tiny", filepath.Join("..", "testdata", "qwen25vl-tiny")},
		{"qwen3vl-tiny", filepath.Join("..", "testdata", "qwen3vl-tiny")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m, err := Load(tc.dir)
			if err != nil {
				t.Fatalf("Load(%s): %v", tc.name, err)
			}
			defer m.Close()

			baseL, err := m.LastLogits(ids)
			if err != nil {
				t.Fatalf("LastLogits: %v", err)
			}
			eqL, err := m.LastLogitsWithPositions(ids, equalPos)
			if err != nil {
				t.Fatalf("LastLogitsWithPositions(equal): %v", err)
			}
			if hashFloat64s(baseL) != hashFloat64s(eqL) {
				t.Errorf("%s: LastLogitsWithPositions(equal) not bit-identical to LastLogits", tc.name)
			}
			hL, err := m.LastLogitsWithPositions(ids, diffH)
			if err != nil {
				t.Fatalf("LastLogitsWithPositions(diffH): %v", err)
			}
			wL, err := m.LastLogitsWithPositions(ids, diffW)
			if err != nil {
				t.Fatalf("LastLogitsWithPositions(diffW): %v", err)
			}
			if d := maxAbsDiff(baseL, hL); d < 1e-6 {
				t.Errorf("%s: unequal H stream had negligible effect (diff=%.3e)", tc.name, d)
			}
			if d := maxAbsDiff(baseL, wL); d < 1e-6 {
				t.Errorf("%s: unequal W stream had negligible effect (diff=%.3e)", tc.name, d)
			}
			if d := maxAbsDiff(hL, wL); d < 1e-6 {
				t.Errorf("%s: H vs W streams had negligible difference (diff=%.3e)", tc.name, d)
			}
		})
	}
}

// TestPartialRoPEAndGELU checks partial RoPE's untouched suffix and rotaryDim
// frequency denominator, exact-erf GELU vs tanh-GELU, and zero-copy fused views
// on spark2-5-tiny and glm-ocr-tiny.
func TestPartialRoPEAndGELU(t *testing.T) {
	t.Parallel()

	// Partial RoPE: headDim=32, rotaryDim=8 -> invFreq has length 4 with base^(2i/8),
	// channels [0:8] rotate, channels [8:32] are untouched bit-for-bit.
	inv := ropeInvFreq(8, 5000000.0)
	if len(inv) != 4 {
		t.Fatalf("len(ropeInvFreq(8)) = %d, want 4", len(inv))
	}
	wantInv1 := 1.0 / math.Pow(5000000.0, 2.0/8.0)
	if math.Abs(inv[1]-wantInv1) > 1e-15 {
		t.Fatalf("inv[1] = %.15e, want %.15e", inv[1], wantInv1)
	}
	vec := make([]float64, 32)
	for i := range vec {
		vec[i] = float64(i+1) * 0.25
	}
	orig := slices.Clone(vec)
	applyRoPE(vec, 1, 32, [3]int{7, 7, 7}, inv, 1.0, config.MRoPENone, nil)
	for i := 8; i < 32; i++ {
		if math.Float64bits(vec[i]) != math.Float64bits(orig[i]) {
			t.Fatalf("partial RoPE modified pass-through channel %d: got %g, want %g", i, vec[i], orig[i])
		}
	}
	if maxAbsDiff(vec[:8], orig[:8]) < 0.1 {
		t.Fatalf("partial RoPE failed to rotate prefix [0:8]")
	}

	// Exact-erf GELU vs tanh-approximate GELU.
	for _, x := range []float64{-2.0, -0.5, 0.0, 0.5, 1.0, 2.0} {
		wantExact := 0.5 * x * (1.0 + math.Erf(x/math.Sqrt2))
		if got := gelu(x); math.Abs(got-wantExact) > 1e-15 {
			t.Fatalf("gelu(%g) = %.15g, want %.15g", x, got, wantExact)
		}
	}
	tanhGelu1 := 0.5 * 1.0 * (1.0 + math.Tanh(math.Sqrt(2.0/math.Pi)*(1.0+0.044715)))
	if math.Abs(gelu(1.0)-tanhGelu1) < 1e-4 {
		t.Fatalf("gelu(1.0) unexpectedly close to tanh approximation")
	}

	// Zero-copy fused views on spark2-5-tiny (q_k_v_proj) and glm-ocr-tiny (gate_up_proj).
	spark, err := Load(filepath.Join("..", "testdata", "spark2-5-tiny"))
	if err != nil {
		t.Fatalf("Load(spark2-5-tiny): %v", err)
	}
	defer spark.Close()
	qkvRaw, err := spark.store.View("model.layers.0.self_attn.q_k_v_proj.weight")
	if err != nil {
		t.Fatalf("View(q_k_v_proj): %v", err)
	}
	if &spark.layers[0].qWeight.view.Raw[0] != &qkvRaw.Raw[0] {
		t.Fatal("spark2_5 qWeight copied q_k_v_proj bytes")
	}

	glm, err := Load(filepath.Join("..", "testdata", "glm-ocr-tiny"))
	if err != nil {
		t.Fatalf("Load(glm-ocr-tiny): %v", err)
	}
	defer glm.Close()
	guRaw, err := glm.store.View("model.language_model.layers.0.mlp.gate_up_proj.weight")
	if err != nil {
		t.Fatalf("View(gate_up_proj): %v", err)
	}
	if &glm.layers[0].gateWeight.view.Raw[0] != &guRaw.Raw[0] {
		t.Fatal("glm_ocr gateWeight copied gate_up_proj bytes")
	}
}
