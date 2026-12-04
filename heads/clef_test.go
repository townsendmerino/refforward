package heads

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/refforward/safetensors"
)

type clefGoldenQuestion struct {
	ID           string   `json:"id"`
	Type         int      `json:"type"`
	OptionIDs    []string `json:"option_ids"`
	QuestionSpan [2]int   `json:"question_span"`
	OptionSpans  [][2]int `json:"option_spans"`
}

type clefTinyItem struct {
	Name      string               `json:"name"`
	InputIDs  []int                `json:"input_ids"`
	NTokens   int                  `json:"n_tokens"`
	Logits    [][]float64          `json:"logits"`
	Probs     [][]float64          `json:"probs"`
	Questions []clefGoldenQuestion `json:"questions"`
}

type clefTinyGolden struct {
	ModuleSHA256 string         `json:"module_sha256"`
	Backbone     string         `json:"backbone"`
	Head         ClefConfig     `json:"head"`
	Items        []clefTinyItem `json:"items"`
}

// TestClefTinyHeadLoadAndGoldenReadable verifies that the committed Clef tiny
// head checkpoint loads cleanly with strict shape/key validation and that
// golden.json's probabilities match softmax(logits).
func TestClefTinyHeadLoadAndGoldenReadable(t *testing.T) {
	t.Parallel()
	dir := filepath.Join("..", "testdata", "clef-tiny")
	head, err := LoadClefHead(dir)
	if err != nil {
		t.Fatalf("LoadClefHead(%s): %v", dir, err)
	}
	defer head.Close()

	raw, err := os.ReadFile(filepath.Join(dir, "golden.json"))
	if err != nil {
		t.Fatalf("read golden.json: %v", err)
	}
	var g clefTinyGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse golden.json: %v", err)
	}
	if head.Config() != g.Head {
		t.Fatalf("head config = %+v, want %+v", head.Config(), g.Head)
	}
	if len(g.Items) != 4 {
		t.Fatalf("got %d items, want 4", len(g.Items))
	}
	for _, it := range g.Items {
		for q, logits := range it.Logits {
			p := append([]float64(nil), logits...)
			softmaxInPlace(p)
			if d := maxAbsDiff(p, it.Probs[q]); d > 1e-6 {
				t.Errorf("%s q=%d softmax(logits) diff = %.3e", it.Name, q, d)
			}
		}
	}
}

// TestAnchorClefTinyWithHiddenOptIn anchors ClefHead against Cloudflare's
// unmodified joint_schema_model.py output in testdata/clef-tiny/golden.json
// when REFFORWARD_CLEF_TINY_HIDDEN provides HF's qwen3_5-tiny-normw
// last_hidden_state tensors and REFFORWARD_GOINFER_DIR provides
// decoder/testdata/qwen3_5-tiny-normw/model.safetensors (for lm_head.weight).
func TestAnchorClefTinyWithHiddenOptIn(t *testing.T) {
	t.Parallel()
	hiddenPath := os.Getenv("REFFORWARD_CLEF_TINY_HIDDEN")
	if hiddenPath == "" {
		t.Skip("REFFORWARD_CLEF_TINY_HIDDEN not set (set to isolate ClefHead from precomputed hidden states)")
	}
	goinferRoot := os.Getenv("REFFORWARD_GOINFER_DIR")
	if goinferRoot == "" {
		goinferRoot = filepath.Join("..", "..", "goinfer")
	}
	backbonePath := filepath.Join(goinferRoot, "decoder", "testdata", "qwen3_5-tiny-normw", "model.safetensors")
	if _, err := os.Stat(backbonePath); err != nil {
		t.Skipf("qwen3_5-tiny-normw not found at %s: %v", backbonePath, err)
	}

	dir := filepath.Join("..", "testdata", "clef-tiny")
	head, err := LoadClefHead(dir)
	if err != nil {
		t.Fatalf("LoadClefHead: %v", err)
	}
	defer head.Close()

	raw, err := os.ReadFile(filepath.Join(dir, "golden.json"))
	if err != nil {
		t.Fatalf("read golden.json: %v", err)
	}
	var g clefTinyGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse golden.json: %v", err)
	}

	hStore, err := safetensors.OpenFile(hiddenPath)
	if err != nil {
		t.Fatalf("open %s: %v", hiddenPath, err)
	}
	defer hStore.Close()

	bStore, err := safetensors.OpenFile(backbonePath)
	if err != nil {
		t.Fatalf("open %s: %v", backbonePath, err)
	}
	defer bStore.Close()
	lmHead, err := bStore.View("lm_head.weight")
	if err != nil {
		t.Fatalf("view lm_head.weight: %v", err)
	}
	H := head.Config().HiddenSize
	lmRow := func(tok int) ([]float64, error) {
		row := make([]float64, H)
		if err := lmHead.DecodeFloat64(row, tok*H); err != nil {
			return nil, err
		}
		return row, nil
	}

	const (
		minCos  = 0.99999
		maxDiff = 1e-5
	)
	for _, it := range g.Items {
		t.Run(it.Name, func(t *testing.T) {
			h, err := readMatrix2D(hStore, it.Name)
			if err != nil {
				t.Fatalf("read hidden %s: %v", it.Name, err)
			}
			qs := make([]ClefQuestion, len(it.Questions))
			for i, q := range it.Questions {
				qs[i] = ClefQuestion{
					Type:         q.Type,
					QuestionSpan: q.QuestionSpan,
					OptionSpans:  q.OptionSpans,
				}
			}
			gotLogits, gotProbs, err := head.Forward(h, it.InputIDs, qs, lmRow)
			if err != nil {
				t.Fatalf("Forward(%s): %v", it.Name, err)
			}
			flatGotL, flatWantL := flatten2D(gotLogits), flatten2D(it.Logits)
			flatGotP, flatWantP := flatten2D(gotProbs), flatten2D(it.Probs)
			cosL, diffL := cosine(flatGotL, flatWantL), maxAbsDiff(flatGotL, flatWantL)
			cosP, diffP := cosine(flatGotP, flatWantP), maxAbsDiff(flatGotP, flatWantP)
			t.Logf("%s: logits cosine=%.10f max_abs_diff=%.3e | probs cosine=%.10f max_abs_diff=%.3e",
				it.Name, cosL, diffL, cosP, diffP)
			if cosL < minCos || diffL > maxDiff {
				t.Errorf("%s logits: cosine=%.10f max_abs_diff=%.3e (want >= %.5f, <= %.0e)",
					it.Name, cosL, diffL, minCos, maxDiff)
			}
			if cosP < minCos || diffP > maxDiff {
				t.Errorf("%s probs: cosine=%.10f max_abs_diff=%.3e (want >= %.5f, <= %.0e)",
					it.Name, cosP, diffP, minCos, maxDiff)
			}
		})
	}
}

type clefHeadGoldenItem struct {
	Tag       string               `json:"tag"`
	ID        string               `json:"id"`
	N         int                  `json:"n"`
	IDs       []int                `json:"ids"`
	RowTokens []int                `json:"row_tokens"`
	Logits    [][]float64          `json:"logits"`
	Probs     [][]float64          `json:"probs"`
	Questions []clefGoldenQuestion `json:"questions"`
}

// TestAnchorClefRealHeadOptIn anchors the released Cloudflare/clef-flash head
// against goldens built by scripts/build_clef_head_golden.py or
// scripts/pin_clef_head_synthetic.py when REFFORWARD_MODELS_DIR/clef-flash and
// REFFORWARD_CLEF_HEAD_GOLDEN are present.
func TestAnchorClefRealHeadOptIn(t *testing.T) {
	t.Parallel()
	modelDir := requireModelDir(t, "clef-flash")
	goldenDir := os.Getenv("REFFORWARD_CLEF_HEAD_GOLDEN")
	if goldenDir == "" {
		t.Skip("REFFORWARD_CLEF_HEAD_GOLDEN not set")
	}

	head, err := LoadClefHead(modelDir)
	if err != nil {
		t.Fatalf("LoadClefHead(%s): %v", modelDir, err)
	}
	defer head.Close()

	raw, err := os.ReadFile(filepath.Join(goldenDir, "golden.json"))
	if err != nil {
		t.Fatalf("read golden.json: %v", err)
	}
	var items []clefHeadGoldenItem
	if err := json.Unmarshal(raw, &items); err != nil {
		t.Fatalf("parse golden.json: %v", err)
	}

	H := head.Config().HiddenSize
	readF32Matrix := func(path string, rows, cols int) ([][]float64, error) {
		b, err := os.ReadFile(path)
		if err != nil {
			return nil, err
		}
		if len(b) != rows*cols*4 {
			return nil, fmt.Errorf("%s: %d bytes, want %d", path, len(b), rows*cols*4)
		}
		out := make([][]float64, rows)
		for r := range rows {
			row := make([]float64, cols)
			for c := range cols {
				bits := binary.LittleEndian.Uint32(b[(r*cols+c)*4:])
				row[c] = float64(math.Float32frombits(bits))
			}
			out[r] = row
		}
		return out, nil
	}

	const (
		minCos  = 0.99999
		maxDiff = 1e-5
	)
	for _, it := range items {
		t.Run(it.Tag, func(t *testing.T) {
			hidden, err := readF32Matrix(filepath.Join(goldenDir, it.Tag+".hidden.f32"), it.N, H)
			if err != nil {
				t.Fatalf("read hidden: %v", err)
			}
			rows, err := readF32Matrix(filepath.Join(goldenDir, it.Tag+".rows.f32"), len(it.RowTokens), H)
			if err != nil {
				t.Fatalf("read rows: %v", err)
			}
			rowMap := make(map[int][]float64, len(it.RowTokens))
			for i, tok := range it.RowTokens {
				rowMap[tok] = rows[i]
			}
			qs := make([]ClefQuestion, len(it.Questions))
			for i, q := range it.Questions {
				qs[i] = ClefQuestion{
					Type:         q.Type,
					QuestionSpan: q.QuestionSpan,
					OptionSpans:  q.OptionSpans,
				}
			}
			gotLogits, gotProbs, err := head.Forward(hidden, it.IDs, qs, func(tok int) ([]float64, error) {
				r, ok := rowMap[tok]
				if !ok {
					return nil, fmt.Errorf("token %d missing from row_tokens", tok)
				}
				return r, nil
			})
			if err != nil {
				t.Fatalf("Forward: %v", err)
			}
			cosL, diffL := cosine(flatten2D(gotLogits), flatten2D(it.Logits)), maxAbsDiff(flatten2D(gotLogits), flatten2D(it.Logits))
			cosP, diffP := cosine(flatten2D(gotProbs), flatten2D(it.Probs)), maxAbsDiff(flatten2D(gotProbs), flatten2D(it.Probs))
			t.Logf("%s: logits cos=%.10f diff=%.3e | probs cos=%.10f diff=%.3e", it.Tag, cosL, diffL, cosP, diffP)
			if cosL < minCos || diffL > maxDiff || cosP < minCos || diffP > maxDiff {
				t.Errorf("%s exceeded bar: logits (%.10f, %.3e) probs (%.10f, %.3e)", it.Tag, cosL, diffL, cosP, diffP)
			}
		})
	}
}

// TestSyntheticClefHead verifies JointSchemaHead against an independent
// reference covering multi-question self-attention, all three question types,
// memory normalization in routing layers vs un-normalized memory in decoder
// layers, scale clamping at ln(100), and strict config/tensor validation.
func TestSyntheticClefHead(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(1301, 1302))

	const (
		H     = 8
		W     = 6
		R     = 1
		D     = 1
		Heads = 2
		FF    = 10
		L     = 14
		Vocab = 16
	)

	refLN := func(x, w, b []float64) []float64 {
		n := float64(len(x))
		var mean float64
		for _, v := range x {
			mean += v
		}
		mean /= n
		var vsum float64
		for _, v := range x {
			d := v - mean
			vsum += d * d
		}
		inv := 1.0 / math.Sqrt(vsum/n+1e-5)
		out := make([]float64, len(x))
		for i, v := range x {
			out[i] = (v-mean)*inv*w[i] + b[i]
		}
		return out
	}
	refGELU := func(x float64) float64 {
		return 0.5 * x * (1.0 + math.Erf(x/math.Sqrt2))
	}
	refNorm := func(x []float64) []float64 {
		var sq float64
		for _, v := range x {
			sq += v * v
		}
		d := max(math.Sqrt(sq), 1e-12)
		out := make([]float64, len(x))
		for i, v := range x {
			out[i] = v / d
		}
		return out
	}
	refMHA := func(qIn, kIn, vIn [][]float64, inW, inB, outW, outB []float32) [][]float64 {
		hd := W / Heads
		scale := 1.0 / math.Sqrt(float64(hd))
		qs := make([][]float64, len(qIn))
		for i, q := range qIn {
			qs[i] = refMatVec(inW[:W*W], inB[:W], W, W, q)
		}
		ks := make([][]float64, len(kIn))
		for i, k := range kIn {
			ks[i] = refMatVec(inW[W*W:2*W*W], inB[W:2*W], W, W, k)
		}
		vs := make([][]float64, len(vIn))
		for i, v := range vIn {
			vs[i] = refMatVec(inW[2*W*W:3*W*W], inB[2*W:3*W], W, W, v)
		}
		out := make([][]float64, len(qIn))
		for p := range qIn {
			cat := make([]float64, W)
			for h := range Heads {
				scores := make([]float64, len(kIn))
				mVal := math.Inf(-1)
				for k := range kIn {
					var s float64
					for d := range hd {
						s += qs[p][h*hd+d] * ks[k][h*hd+d]
					}
					scores[k] = s * scale
					mVal = max(mVal, scores[k])
				}
				var sum float64
				for k := range scores {
					scores[k] = math.Exp(scores[k] - mVal)
					sum += scores[k]
				}
				for k := range scores {
					wt := scores[k] / sum
					for d := range hd {
						cat[h*hd+d] += wt * vs[k][h*hd+d]
					}
				}
			}
			out[p] = refMatVec(outW, outB, W, W, cat)
		}
		return out
	}

	// Build weights with intentionally large prior_logit_scale (> ln(100)) to
	// exercise the exp(min(scale, ln(100))) clamp.
	hidNW, hidNB := randF32(rng, H, 1.0, 0.2), randF32(rng, H, 0, 0.2)
	memP := randF32(rng, W*H, 0, 0.3)
	qP := randF32(rng, W*H, 0, 0.3)
	gP := randF32(rng, W*H, 0, 0.3)
	optCtxP := randF32(rng, W*H, 0, 0.3)
	optLexP := randF32(rng, W*H, 0, 0.3)
	optQP := randF32(rng, W*H, 0, 0.3)
	typeEmb := randF32(rng, 3*W, 0, 0.4)

	rQNW, rQNB := randF32(rng, W, 1.0, 0.2), randF32(rng, W, 0, 0.2)
	rMNW, rMNB := randF32(rng, W, 1.0, 0.2), randF32(rng, W, 0, 0.2)
	rInW, rInB := randF32(rng, 3*W*W, 0, 0.3), randF32(rng, 3*W, 0, 0.2)
	rOutW, rOutB := randF32(rng, W*W, 0, 0.3), randF32(rng, W, 0, 0.2)
	rFFNW, rFFNB := randF32(rng, W, 1.0, 0.2), randF32(rng, W, 0, 0.2)
	rFF1W, rFF1B := randF32(rng, FF*W, 0, 0.3), randF32(rng, FF, 0, 0.2)
	rFF2W, rFF2B := randF32(rng, W*FF, 0, 0.3), randF32(rng, W, 0, 0.2)

	dN1W, dN1B := randF32(rng, W, 1.0, 0.2), randF32(rng, W, 0, 0.2)
	dSInW, dSInB := randF32(rng, 3*W*W, 0, 0.3), randF32(rng, 3*W, 0, 0.2)
	dSOutW, dSOutB := randF32(rng, W*W, 0, 0.3), randF32(rng, W, 0, 0.2)
	dN2W, dN2B := randF32(rng, W, 1.0, 0.2), randF32(rng, W, 0, 0.2)
	dCInW, dCInB := randF32(rng, 3*W*W, 0, 0.3), randF32(rng, 3*W, 0, 0.2)
	dCOutW, dCOutB := randF32(rng, W*W, 0, 0.3), randF32(rng, W, 0, 0.2)
	dN3W, dN3B := randF32(rng, W, 1.0, 0.2), randF32(rng, W, 0, 0.2)
	dL1W, dL1B := randF32(rng, FF*W, 0, 0.3), randF32(rng, FF, 0, 0.2)
	dL2W, dL2B := randF32(rng, W*FF, 0, 0.3), randF32(rng, W, 0, 0.2)

	sumNW, sumNB := randF32(rng, W, 1.0, 0.2), randF32(rng, W, 0, 0.2)
	fldNW, fldNB := randF32(rng, W, 1.0, 0.2), randF32(rng, W, 0, 0.2)
	optNW, optNB := randF32(rng, W, 1.0, 0.2), randF32(rng, W, 0, 0.2)
	res0W, res0B := randF32(rng, W*4*W, 0, 0.3), randF32(rng, W, 0, 0.2)
	res3W, res3B := randF32(rng, W, 0, 0.3), randF32(rng, 1, 0, 0.2)

	priorScaleRaw := float32(7.5) // > ln(100) ≈ 4.605, must clamp to 100.0
	jointScaleRaw := float32(1.4)
	resGateRaw := float32(0.8)

	ts := []synthTensor{
		{"hidden_norm.weight", []int{H}, hidNW},
		{"hidden_norm.bias", []int{H}, hidNB},
		{"memory_projection.weight", []int{W, H}, memP},
		{"question_projection.weight", []int{W, H}, qP},
		{"global_projection.weight", []int{W, H}, gP},
		{"option_context_projection.weight", []int{W, H}, optCtxP},
		{"option_lexical_projection.weight", []int{W, H}, optLexP},
		{"option_question_projection.weight", []int{W, H}, optQP},
		{"type_embedding.weight", []int{3, W}, typeEmb},
		{"evidence_layers.0.query_norm.weight", []int{W}, rQNW},
		{"evidence_layers.0.query_norm.bias", []int{W}, rQNB},
		{"evidence_layers.0.memory_norm.weight", []int{W}, rMNW},
		{"evidence_layers.0.memory_norm.bias", []int{W}, rMNB},
		{"evidence_layers.0.attention.in_proj_weight", []int{3 * W, W}, rInW},
		{"evidence_layers.0.attention.in_proj_bias", []int{3 * W}, rInB},
		{"evidence_layers.0.attention.out_proj.weight", []int{W, W}, rOutW},
		{"evidence_layers.0.attention.out_proj.bias", []int{W}, rOutB},
		{"evidence_layers.0.feedforward_norm.weight", []int{W}, rFFNW},
		{"evidence_layers.0.feedforward_norm.bias", []int{W}, rFFNB},
		{"evidence_layers.0.feedforward.0.weight", []int{FF, W}, rFF1W},
		{"evidence_layers.0.feedforward.0.bias", []int{FF}, rFF1B},
		{"evidence_layers.0.feedforward.3.weight", []int{W, FF}, rFF2W},
		{"evidence_layers.0.feedforward.3.bias", []int{W}, rFF2B},
		{"layers.0.norm1.weight", []int{W}, dN1W},
		{"layers.0.norm1.bias", []int{W}, dN1B},
		{"layers.0.self_attn.in_proj_weight", []int{3 * W, W}, dSInW},
		{"layers.0.self_attn.in_proj_bias", []int{3 * W}, dSInB},
		{"layers.0.self_attn.out_proj.weight", []int{W, W}, dSOutW},
		{"layers.0.self_attn.out_proj.bias", []int{W}, dSOutB},
		{"layers.0.norm2.weight", []int{W}, dN2W},
		{"layers.0.norm2.bias", []int{W}, dN2B},
		{"layers.0.multihead_attn.in_proj_weight", []int{3 * W, W}, dCInW},
		{"layers.0.multihead_attn.in_proj_bias", []int{3 * W}, dCInB},
		{"layers.0.multihead_attn.out_proj.weight", []int{W, W}, dCOutW},
		{"layers.0.multihead_attn.out_proj.bias", []int{W}, dCOutB},
		{"layers.0.norm3.weight", []int{W}, dN3W},
		{"layers.0.norm3.bias", []int{W}, dN3B},
		{"layers.0.linear1.weight", []int{FF, W}, dL1W},
		{"layers.0.linear1.bias", []int{FF}, dL1B},
		{"layers.0.linear2.weight", []int{W, FF}, dL2W},
		{"layers.0.linear2.bias", []int{W}, dL2B},
		{"option_summary_norm.weight", []int{W}, sumNW},
		{"option_summary_norm.bias", []int{W}, sumNB},
		{"field_norm.weight", []int{W}, fldNW},
		{"field_norm.bias", []int{W}, fldNB},
		{"option_norm.weight", []int{W}, optNW},
		{"option_norm.bias", []int{W}, optNB},
		{"residual_scorer.0.weight", []int{W, 4 * W}, res0W},
		{"residual_scorer.0.bias", []int{W}, res0B},
		{"residual_scorer.3.weight", []int{1, W}, res3W},
		{"residual_scorer.3.bias", []int{1}, res3B},
		{"prior_logit_scale", []int{}, []float32{priorScaleRaw}},
		{"joint_logit_scale", []int{}, []float32{jointScaleRaw}},
		{"residual_gate", []int{}, []float32{resGateRaw}},
	}

	dir := t.TempDir()
	cfgJSON := fmt.Sprintf(`{"hidden_size":%d,"width":%d,"routing_layers":%d,"layers":%d,"heads":%d,"feedforward":%d}`, H, W, R, D, Heads, FF)
	if err := os.WriteFile(filepath.Join(dir, "joint_head_config.json"), []byte(cfgJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	writeSafetensorsFile(t, filepath.Join(dir, "joint_head.safetensors"), ts)

	head, err := LoadClefHead(dir)
	if err != nil {
		t.Fatalf("LoadClefHead: %v", err)
	}
	defer head.Close()

	lastHidden := make([][]float64, L)
	for p := range L {
		lastHidden[p] = f32To64(randF32(rng, H, 0, 1.5))
	}
	lmRows := make([][]float64, Vocab)
	for v := range Vocab {
		lmRows[v] = f32To64(randF32(rng, H, 0, 0.5))
	}
	ids := []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}
	qs := []ClefQuestion{
		{Type: 0, QuestionSpan: [2]int{1, 3}, OptionSpans: [][2]int{{3, 5}, {5, 6}}},
		{Type: 1, QuestionSpan: [2]int{6, 7}, OptionSpans: [][2]int{{7, 9}, {9, 10}, {10, 11}}},
		{Type: 2, QuestionSpan: [2]int{11, 12}, OptionSpans: [][2]int{{12, 13}, {13, 14}}},
	}

	gotLogits, gotProbs, err := head.Forward(lastHidden, ids, qs, func(tok int) ([]float64, error) {
		return lmRows[tok], nil
	})
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}

	// Independent reference calculation.
	h := make([][]float64, L)
	memory := make([][]float64, L)
	for p := range L {
		h[p] = refLN(lastHidden[p], f32To64(hidNW), f32To64(hidNB))
		memory[p] = refMatVec(memP, nil, W, H, h[p])
	}
	g := h[L-1]
	meanSpan := func(rows [][]float64) []float64 {
		out := make([]float64, H)
		for _, r := range rows {
			for d := range H {
				out[d] += r[d]
			}
		}
		for d := range H {
			out[d] /= float64(len(rows))
		}
		return out
	}

	qVecs := make([][]float64, len(qs))
	lexVecs := make([][][]float64, len(qs))
	var opt [][]float64
	for qi, q := range qs {
		qVecs[qi] = meanSpan(h[q.QuestionSpan[0]:q.QuestionSpan[1]])
		lexVecs[qi] = make([][]float64, len(q.OptionSpans))
		for oi, sp := range q.OptionSpans {
			ctx := meanSpan(h[sp[0]:sp[1]])
			var lr [][]float64
			for tIdx := sp[0]; tIdx < sp[1]; tIdx++ {
				lr = append(lr, lmRows[ids[tIdx]])
			}
			lex := meanSpan(lr)
			lexVecs[qi][oi] = lex
			pc := refMatVec(optCtxP, nil, W, H, ctx)
			pl := refMatVec(optLexP, nil, W, H, lex)
			pq := refMatVec(optQP, nil, W, H, qVecs[qi])
			row := make([]float64, W)
			for d := range W {
				row[d] = pc[d] + pl[d] + pq[d]
			}
			opt = append(opt, row)
		}
	}

	// Routing layer 0.
	qn := make([][]float64, len(opt))
	for i, r := range opt {
		qn[i] = refLN(r, f32To64(rQNW), f32To64(rQNB))
	}
	mn := make([][]float64, L)
	for i, r := range memory {
		mn[i] = refLN(r, f32To64(rMNW), f32To64(rMNB))
	}
	rAttn := refMHA(qn, mn, mn, rInW, rInB, rOutW, rOutB)
	for i := range opt {
		for d := range W {
			opt[i][d] += rAttn[i][d]
		}
		fn := refLN(opt[i], f32To64(rFFNW), f32To64(rFFNB))
		h1 := refMatVec(rFF1W, rFF1B, FF, W, fn)
		for j := range FF {
			h1[j] = refGELU(h1[j])
		}
		h2 := refMatVec(rFF2W, rFF2B, W, FF, h1)
		for d := range W {
			opt[i][d] += h2[d]
		}
	}

	routed := make([][][]float64, len(qs))
	fields := make([][]float64, len(qs))
	gProj := refMatVec(gP, nil, W, H, g)
	off := 0
	for qi, q := range qs {
		cnt := len(q.OptionSpans)
		routed[qi] = opt[off : off+cnt]
		off += cnt
		bf := refMatVec(qP, nil, W, H, qVecs[qi])
		wts := make([]float64, cnt)
		mVal := math.Inf(-1)
		for oi := range cnt {
			var s float64
			for d := range W {
				s += routed[qi][oi][d] * bf[d]
			}
			wts[oi] = s / math.Sqrt(float64(W))
			mVal = max(mVal, wts[oi])
		}
		var sum float64
		for oi := range cnt {
			wts[oi] = math.Exp(wts[oi] - mVal)
			sum += wts[oi]
		}
		summary := make([]float64, W)
		for oi := range cnt {
			w := wts[oi] / sum
			for d := range W {
				summary[d] += w * routed[qi][oi][d]
			}
		}
		sn := refLN(summary, f32To64(sumNW), f32To64(sumNB))
		te := f32To64(typeEmb[q.Type*W : (q.Type+1)*W])
		row := make([]float64, W)
		for d := range W {
			row[d] = bf[d] + sn[d] + gProj[d] + te[d]
		}
		fields[qi] = row
	}

	// Decoder layer 0 (un-normalized memory).
	x1 := make([][]float64, len(qs))
	for i, r := range fields {
		x1[i] = refLN(r, f32To64(dN1W), f32To64(dN1B))
	}
	sa := refMHA(x1, x1, x1, dSInW, dSInB, dSOutW, dSOutB)
	for i := range fields {
		for d := range W {
			fields[i][d] += sa[i][d]
		}
	}
	x2 := make([][]float64, len(qs))
	for i, r := range fields {
		x2[i] = refLN(r, f32To64(dN2W), f32To64(dN2B))
	}
	ca := refMHA(x2, memory, memory, dCInW, dCInB, dCOutW, dCOutB)
	for i := range fields {
		for d := range W {
			fields[i][d] += ca[i][d]
		}
		x3 := refLN(fields[i], f32To64(dN3W), f32To64(dN3B))
		h1 := refMatVec(dL1W, dL1B, FF, W, x3)
		for j := range FF {
			h1[j] = refGELU(h1[j])
		}
		h2 := refMatVec(dL2W, dL2B, W, FF, h1)
		for d := range W {
			fields[i][d] += h2[d]
		}
		fields[i] = refLN(fields[i], f32To64(fldNW), f32To64(fldNB))
	}

	priorScale := math.Exp(min(float64(priorScaleRaw), math.Log(100.0)))
	jointScale := math.Exp(min(float64(jointScaleRaw), math.Log(100.0)))
	gate := 1.0 / (1.0 + math.Exp(-float64(resGateRaw)))
	for qi, q := range qs {
		ancSum := make([]float64, H)
		for d := range H {
			ancSum[d] = qVecs[qi][d] + g[d]
		}
		anc := refNorm(ancSum)
		fu := refNorm(fields[qi])
		wantL := make([]float64, len(q.OptionSpans))
		for oi := range q.OptionSpans {
			lu := refNorm(lexVecs[qi][oi])
			var pDot float64
			for d := range H {
				pDot += lu[d] * anc[d]
			}
			prior := priorScale * pDot
			oVec := refLN(routed[qi][oi], f32To64(optNW), f32To64(optNB))
			ou := refNorm(oVec)
			var cosV float64
			for d := range W {
				cosV += fu[d] * ou[d]
			}
			feat := make([]float64, 4*W)
			copy(feat[:W], fields[qi])
			copy(feat[W:2*W], oVec)
			for d := range W {
				feat[2*W+d] = fields[qi][d] * oVec[d]
				feat[3*W+d] = math.Abs(fields[qi][d] - oVec[d])
			}
			rh := refMatVec(res0W, res0B, W, 4*W, feat)
			for d := range W {
				rh[d] = refGELU(rh[d])
			}
			res := refMatVec(res3W, res3B, 1, W, rh)[0]
			wantL[oi] = prior + gate*(jointScale*cosV+res)
		}
		if d := maxAbsDiff(gotLogits[qi], wantL); d > 1e-11 {
			t.Fatalf("q=%d logits max_abs_diff = %.3e > 1e-11", qi, d)
		}
		wantP := append([]float64(nil), wantL...)
		softmaxInPlace(wantP)
		if d := maxAbsDiff(gotProbs[qi], wantP); d > 1e-12 {
			t.Fatalf("q=%d probs max_abs_diff = %.3e > 1e-12", qi, d)
		}
	}

	// Strict config rejection: unknown field must fail.
	badDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(badDir, "joint_head_config.json"),
		[]byte(`{"hidden_size":8,"width":6,"routing_layers":1,"layers":1,"heads":2,"feedforward":10,"extra":1}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadClefHead(badDir); err == nil {
		t.Error("LoadClefHead with unknown config key: expected error, got nil")
	}
}
