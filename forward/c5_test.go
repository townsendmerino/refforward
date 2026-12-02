package forward

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestAnchorCohereTiny(t *testing.T) {
	t.Parallel()
	runTextAnchor(
		t,
		"cohere-tiny",
		filepath.Join("..", "testdata", "cohere-tiny"),
		filepath.Join("..", "testdata", "cohere_tiny_golden.json"),
	)
}

func TestAnchorCohere2Tiny(t *testing.T) {
	t.Parallel()
	runTextAnchor(
		t,
		"cohere2-tiny",
		filepath.Join("..", "testdata", "cohere2-tiny"),
		filepath.Join("..", "testdata", "cohere2_tiny_golden.json"),
	)
}

type gpt2SummaryGolden struct {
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

// TestAnchorGPT2RealOptIn anchors GPT-2 small against HF's float32 forward
// goldens (testdata/gpt2_forward_golden.json and testdata/gpt2_forward_full.json)
// when REFFORWARD_MODELS_DIR points at a directory containing gpt2/.
func TestAnchorGPT2RealOptIn(t *testing.T) {
	t.Parallel()
	ckptDir := requireEncoderModelDir(t, "gpt2")

	goldenRaw, err := os.ReadFile(filepath.Join("..", "testdata", "gpt2_forward_golden.json"))
	if err != nil {
		t.Fatalf("read gpt2_forward_golden.json: %v", err)
	}
	var golden gpt2SummaryGolden
	if err := json.Unmarshal(goldenRaw, &golden); err != nil {
		t.Fatalf("parse gpt2_forward_golden.json: %v", err)
	}

	fullRaw, err := os.ReadFile(filepath.Join("..", "testdata", "gpt2_forward_full.json"))
	if err != nil {
		t.Fatalf("read gpt2_forward_full.json: %v", err)
	}
	var full forwardFullGolden
	if err := json.Unmarshal(fullRaw, &full); err != nil {
		t.Fatalf("parse gpt2_forward_full.json: %v", err)
	}

	model, err := Load(ckptDir)
	if err != nil {
		t.Fatalf("Load(gpt2): %v", err)
	}
	defer model.Close()

	gotLogits, err := model.LastLogits(golden.IDs)
	if err != nil {
		t.Fatalf("LastLogits: %v", err)
	}
	if len(gotLogits) != len(full.Logits) || len(gotLogits) != golden.VocabSize {
		t.Fatalf("len(logits) = %d, want %d (vocab %d)", len(gotLogits), len(full.Logits), golden.VocabSize)
	}

	gotArgmax := Argmax(gotLogits)
	cos := cosine(gotLogits, full.Logits)
	diff := maxAbsDiff(gotLogits, full.Logits)
	t.Logf("gpt2-real anchor: argmax=%d cosine=%.10f max_abs_diff=%.3e", gotArgmax, cos, diff)

	if gotArgmax != golden.Argmax || gotArgmax != full.Argmax {
		t.Errorf("argmax = %d, want golden=%d full=%d (cosine=%.10f, max_abs_diff=%.3e)",
			gotArgmax, golden.Argmax, full.Argmax, cos, diff)
	}
	const minCos = 0.99999
	if cos < minCos {
		t.Errorf("cosine(logits) = %.10f < %.5f (max_abs_diff=%.3e)", cos, minCos, diff)
	}
	// GPT-2 small's logits sit in [-130, -100] across 12 layers of 768-dim matmuls;
	// HF's own torch.float64 forward differs from this torch.float32 golden by
	// max_abs_diff = 2.215e-4 (~1.7e-6 relative). Bound tightly at 3e-4.
	const maxDiff = 3e-4
	if diff > maxDiff {
		t.Errorf("max_abs_diff(logits) = %.3e > %.0e (cosine=%.10f)", diff, maxDiff, cos)
	}

	// Verify top_k ordering and values.
	order := make([]int, len(gotLogits))
	for i := range order {
		order[i] = i
	}
	slices.SortFunc(order, func(a, b int) int {
		if gotLogits[a] > gotLogits[b] {
			return -1
		}
		if gotLogits[a] < gotLogits[b] {
			return 1
		}
		return a - b
	})
	for rank, entry := range golden.TopK {
		wantID := int(entry[0])
		wantVal := entry[1]
		if order[rank] != wantID {
			t.Errorf("top_k[%d] id = %d (val=%g), want %d (val=%g)", rank, order[rank], gotLogits[order[rank]], wantID, wantVal)
		}
		if d := math.Abs(gotLogits[wantID] - wantVal); d > maxDiff {
			t.Errorf("top_k[%d] id=%d diff = %.3e > %.0e", rank, wantID, d, maxDiff)
		}
	}

	// Verify seeded 256-id sample values.
	for _, entry := range golden.Sample {
		id := int(entry[0])
		wantVal := entry[1]
		if d := math.Abs(gotLogits[id] - wantVal); d > maxDiff {
			t.Errorf("sample id=%d diff = %.3e > %.0e", id, d, maxDiff)
		}
	}

	// Verify summary stats (min/max within maxDiff, sum/sum_sq relative tolerance).
	gotMin, gotMax := gotLogits[0], gotLogits[0]
	var gotSum, gotSumSq float64
	for _, v := range gotLogits {
		gotMin = min(gotMin, v)
		gotMax = max(gotMax, v)
		gotSum += v
		gotSumSq += v * v
	}
	if d := math.Abs(gotMin - golden.Stats.Min); d > maxDiff {
		t.Errorf("stats.min = %g, want %g (diff %.3e)", gotMin, golden.Stats.Min, d)
	}
	if d := math.Abs(gotMax - golden.Stats.Max); d > maxDiff {
		t.Errorf("stats.max = %g, want %g (diff %.3e)", gotMax, golden.Stats.Max, d)
	}
	if rel := math.Abs(gotSum-golden.Stats.Sum) / math.Abs(golden.Stats.Sum); rel > 1e-6 {
		t.Errorf("stats.sum = %g, want %g (rel %.3e)", gotSum, golden.Stats.Sum, rel)
	}
	if rel := math.Abs(gotSumSq-golden.Stats.SumSq) / math.Abs(golden.Stats.SumSq); rel > 1e-6 {
		t.Errorf("stats.sum_sq = %g, want %g (rel %.3e)", gotSumSq, golden.Stats.SumSq, rel)
	}
}

// TestTransposedMatrixBitIdentical verifies that transposedMatrix (including
// column-range slices like GPT-2's fused c_attn) produces bit-identical results
// across worker counts and matches explicit column extraction via decodeRow.
func TestTransposedMatrixBitIdentical(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(77, 13))
	for _, dtype := range []string{"F32", "BF16", "F16"} {
		const (
			seqLen     = 5
			inDim      = 19
			storedCols = 39
			colOffset  = 11
			outDim     = 17
		)
		view := makeRandomView(rng, dtype, inDim, storedCols)
		wm := transposedMatrix(view, storedCols, colOffset)

		xs := make([][]float64, seqLen)
		for pos := range seqLen {
			xs[pos] = make([]float64, inDim)
			for c := range inDim {
				xs[pos][c] = rng.NormFloat64()
			}
		}
		bias := make([]float64, outDim)
		for r := range outDim {
			bias[r] = rng.NormFloat64()
		}

		// Reference via decodeRow (serial per-row dot product).
		want := make([][]float64, seqLen)
		for pos := range seqLen {
			want[pos] = make([]float64, outDim)
		}
		colBuf := make([]float64, inDim)
		for r := range outDim {
			if err := wm.decodeRow(colBuf, r, inDim); err != nil {
				t.Fatalf("%s decodeRow(%d): %v", dtype, r, err)
			}
			for pos := range seqLen {
				var sum float64
				for c := range inDim {
					sum += float64(colBuf[c] * xs[pos][c])
				}
				want[pos][r] = sum + bias[r]
			}
		}

		for _, workers := range []int{1, 4, 7} {
			got := linearBatchParallel(xs, wm, bias, outDim, inDim, workers)
			for pos := range seqLen {
				for r := range outDim {
					if math.Float64bits(got[pos][r]) != math.Float64bits(want[pos][r]) {
						t.Fatalf("%s workers=%d [%d][%d]: got %.17g (%x) != want %.17g (%x)",
							dtype, workers, pos, r,
							got[pos][r], math.Float64bits(got[pos][r]),
							want[pos][r], math.Float64bits(want[pos][r]))
					}
				}
			}
		}
	}
}

type c5SynthTensor struct {
	name  string
	shape []int
	vals  []float32
}

func writeC5SynthCheckpoint(t *testing.T, dir, cfgJSON string, tensors []c5SynthTensor) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfgJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	hdr := make(map[string]any, len(tensors))
	var payload []byte
	for _, sp := range tensors {
		start := len(payload)
		for _, f := range sp.vals {
			var b [4]byte
			binary.LittleEndian.PutUint32(b[:], math.Float32bits(f))
			payload = append(payload, b[:]...)
		}
		hdr[sp.name] = map[string]any{
			"dtype":        "F32",
			"shape":        sp.shape,
			"data_offsets": []int{start, len(payload)},
		}
	}
	hdrBytes, err := json.Marshal(hdr)
	if err != nil {
		t.Fatal(err)
	}
	buf := make([]byte, 8+len(hdrBytes)+len(payload))
	binary.LittleEndian.PutUint64(buf[:8], uint64(len(hdrBytes)))
	copy(buf[8:], hdrBytes)
	copy(buf[8+len(hdrBytes):], payload)
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), buf, 0o644); err != nil {
		t.Fatal(err)
	}
}

// TestSyntheticGPT2 exercises every GPT-2 piece without REFFORWARD_MODELS_DIR:
// learned absolute positions (wpe), pre-LayerNorm with bias, Conv1D [in,out]
// transposed views (non-symmetric matrices), fused c_attn + bias, non-gated
// gelu_new vs gelu MLP, both unprefixed/tied and transformer.-prefixed/untied
// layouts, and out-of-range position rejection.
func TestSyntheticGPT2(t *testing.T) {
	t.Parallel()

	const (
		vocab = 12
		hSize = 8
		nHead = 2
		inter = 16
		nPos  = 6
	)
	rng := rand.New(rand.NewPCG(2025, 5))
	randF32 := func(n int, scale float64) []float32 {
		v := make([]float32, n)
		for i := range n {
			v[i] = float32(rng.NormFloat64() * scale)
		}
		return v
	}

	wte := randF32(vocab*hSize, 0.3)
	wpe := randF32(nPos*hSize, 0.3)
	ln1W := randF32(hSize, 0.4)
	ln1B := randF32(hSize, 0.2)
	cAttnW := randF32(hSize*3*hSize, 0.25)
	cAttnB := randF32(3*hSize, 0.1)
	cProjW := randF32(hSize*hSize, 0.25)
	cProjB := randF32(hSize, 0.1)
	ln2W := randF32(hSize, 0.4)
	ln2B := randF32(hSize, 0.2)
	cFCW := randF32(hSize*inter, 0.25)
	cFCB := randF32(inter, 0.1)
	mlpProjW := randF32(inter*hSize, 0.25)
	mlpProjB := randF32(hSize, 0.1)
	lnFW := randF32(hSize, 0.4)
	lnFB := randF32(hSize, 0.2)
	lmHeadW := randF32(vocab*hSize, 0.3)

	build := func(dir, pfx, act string, tied bool) {
		cfg := `{
			"model_type": "gpt2",
			"vocab_size": 12,
			"n_embd": 8,
			"n_layer": 1,
			"n_head": 2,
			"n_inner": 16,
			"n_positions": 6,
			"layer_norm_epsilon": 1e-5,
			"activation_function": "` + act + `",
			"tie_word_embeddings": ` + map[bool]string{true: "true", false: "false"}[tied] + `
		}`
		ts := []c5SynthTensor{
			{pfx + "wte.weight", []int{vocab, hSize}, wte},
			{pfx + "wpe.weight", []int{nPos, hSize}, wpe},
			{pfx + "h.0.ln_1.weight", []int{hSize}, ln1W},
			{pfx + "h.0.ln_1.bias", []int{hSize}, ln1B},
			{pfx + "h.0.attn.c_attn.weight", []int{hSize, 3 * hSize}, cAttnW},
			{pfx + "h.0.attn.c_attn.bias", []int{3 * hSize}, cAttnB},
			{pfx + "h.0.attn.c_proj.weight", []int{hSize, hSize}, cProjW},
			{pfx + "h.0.attn.c_proj.bias", []int{hSize}, cProjB},
			{pfx + "h.0.ln_2.weight", []int{hSize}, ln2W},
			{pfx + "h.0.ln_2.bias", []int{hSize}, ln2B},
			{pfx + "h.0.mlp.c_fc.weight", []int{hSize, inter}, cFCW},
			{pfx + "h.0.mlp.c_fc.bias", []int{inter}, cFCB},
			{pfx + "h.0.mlp.c_proj.weight", []int{inter, hSize}, mlpProjW},
			{pfx + "h.0.mlp.c_proj.bias", []int{hSize}, mlpProjB},
			{pfx + "ln_f.weight", []int{hSize}, lnFW},
			{pfx + "ln_f.bias", []int{hSize}, lnFB},
		}
		if !tied {
			ts = append(ts, c5SynthTensor{"lm_head.weight", []int{vocab, hSize}, lmHeadW})
		}
		writeC5SynthCheckpoint(t, dir, cfg, ts)
	}

	// Independent textbook GPT-2 reference (explicit x @ W + b for Conv1D).
	conv1d := func(xs [][]float64, wF32, bF32 []float32, inDim, outDim int) [][]float64 {
		out := make([][]float64, len(xs))
		for pos, x := range xs {
			y := make([]float64, outDim)
			for o := range outDim {
				sum := float64(bF32[o])
				for i := range inDim {
					sum += x[i] * float64(wF32[i*outDim+o])
				}
				y[o] = sum
			}
			out[pos] = y
		}
		return out
	}
	f64Slice := func(s []float32) []float64 {
		out := make([]float64, len(s))
		for i, v := range s {
			out[i] = float64(v)
		}
		return out
	}
	refForward := func(ids []int, useGeluNew bool, headW []float32) []float64 {
		seqLen := len(ids)
		x := make([][]float64, seqLen)
		for pos, id := range ids {
			x[pos] = make([]float64, hSize)
			for d := range hSize {
				x[pos][d] = float64(wte[id*hSize+d]) + float64(wpe[pos*hSize+d])
			}
		}
		h1 := make([][]float64, seqLen)
		for pos := range seqLen {
			h1[pos] = layerNorm(x[pos], f64Slice(ln1W), f64Slice(ln1B), 1e-5)
		}
		qkv := conv1d(h1, cAttnW, cAttnB, hSize, 3*hSize)
		headDim := hSize / nHead
		scale := 1.0 / math.Sqrt(float64(headDim))
		attnCtx := make([][]float64, seqLen)
		for pos := range seqLen {
			attnCtx[pos] = make([]float64, hSize)
			for hd := range nHead {
				scores := make([]float64, pos+1)
				for k := range pos + 1 {
					var s float64
					for d := range headDim {
						s += qkv[pos][hd*headDim+d] * qkv[k][hSize+hd*headDim+d]
					}
					scores[k] = s * scale
				}
				softmaxInPlace(scores)
				for k := range pos + 1 {
					for d := range headDim {
						attnCtx[pos][hd*headDim+d] += scores[k] * qkv[k][2*hSize+hd*headDim+d]
					}
				}
			}
		}
		attnOut := conv1d(attnCtx, cProjW, cProjB, hSize, hSize)
		for pos := range seqLen {
			for d := range hSize {
				x[pos][d] += attnOut[pos][d]
			}
		}
		h2 := make([][]float64, seqLen)
		for pos := range seqLen {
			h2[pos] = layerNorm(x[pos], f64Slice(ln2W), f64Slice(ln2B), 1e-5)
		}
		fc := conv1d(h2, cFCW, cFCB, hSize, inter)
		for pos := range seqLen {
			for i := range inter {
				v := fc[pos][i]
				if useGeluNew {
					fc[pos][i] = 0.5 * v * (1.0 + math.Tanh(math.Sqrt(2.0/math.Pi)*(v+0.044715*v*v*v)))
				} else {
					fc[pos][i] = 0.5 * v * (1.0 + math.Erf(v/math.Sqrt2))
				}
			}
		}
		mlpOut := conv1d(fc, mlpProjW, mlpProjB, inter, hSize)
		for pos := range seqLen {
			for d := range hSize {
				x[pos][d] += mlpOut[pos][d]
			}
		}
		fin := layerNorm(x[seqLen-1], f64Slice(lnFW), f64Slice(lnFB), 1e-5)
		logits := make([]float64, vocab)
		for v := range vocab {
			var sum float64
			for d := range hSize {
				sum += fin[d] * float64(headW[v*hSize+d])
			}
			logits[v] = sum
		}
		return logits
	}

	ids := []int{2, 7, 4, 11}

	// 1. Unprefixed + tied + gelu_new (Hub gpt2 layout).
	dirTied := t.TempDir()
	build(dirTied, "", "gelu_new", true)
	mTied, err := Load(dirTied)
	if err != nil {
		t.Fatalf("Load(tied): %v", err)
	}
	defer mTied.Close()
	gotTied, err := mTied.LastLogits(ids)
	if err != nil {
		t.Fatalf("LastLogits(tied): %v", err)
	}
	wantTied := refForward(ids, true, wte)
	if d := maxAbsDiff(gotTied, wantTied); d > 1e-12 {
		t.Errorf("synthetic gpt2 tied/gelu_new max_abs_diff = %.3e > 1e-12", d)
	}

	// Out-of-range position length (> n_positions=6) must fail cleanly.
	if _, err := mTied.LastLogits([]int{0, 1, 2, 3, 4, 5, 6}); err == nil {
		t.Errorf("expected error for seqLen > n_positions, got nil")
	}

	// 2. transformer.-prefixed + untied + exact gelu.
	dirUntied := t.TempDir()
	build(dirUntied, "transformer.", "gelu", false)
	mUntied, err := Load(dirUntied)
	if err != nil {
		t.Fatalf("Load(untied): %v", err)
	}
	defer mUntied.Close()
	gotUntied, err := mUntied.LastLogits(ids)
	if err != nil {
		t.Fatalf("LastLogits(untied): %v", err)
	}
	wantUntied := refForward(ids, false, lmHeadW)
	if d := maxAbsDiff(gotUntied, wantUntied); d > 1e-12 {
		t.Errorf("synthetic gpt2 transformer./untied/gelu max_abs_diff = %.3e > 1e-12", d)
	}

	// 3. Same weights with exact gelu vs gelu_new must visibly differ.
	dirGelu := t.TempDir()
	build(dirGelu, "", "gelu", true)
	mGelu, err := Load(dirGelu)
	if err != nil {
		t.Fatalf("Load(gelu): %v", err)
	}
	defer mGelu.Close()
	gotGelu, err := mGelu.LastLogits(ids)
	if err != nil {
		t.Fatalf("LastLogits(gelu): %v", err)
	}
	if d := maxAbsDiff(gotTied, gotGelu); d < 1e-5 {
		t.Errorf("gelu_new vs gelu diff = %.3e too small to distinguish activations", d)
	}
}

// TestSyntheticCohereAttentionBias checks Cohere with attention_bias=true
// (not exercised by cohere-tiny, which has attention_bias=false).
func TestSyntheticCohereAttentionBias(t *testing.T) {
	t.Parallel()

	const (
		vocab = 8
		hSize = 8
		inter = 12
	)
	rng := rand.New(rand.NewPCG(909, 17))
	randF32 := func(n int, scale float64) []float32 {
		v := make([]float32, n)
		for i := range n {
			v[i] = float32(rng.NormFloat64() * scale)
		}
		return v
	}

	embedW := randF32(vocab*hSize, 0.3)
	inLN := randF32(hSize, 0.5)
	for i := range inLN {
		inLN[i] += 1.0
	}
	qW := randF32(hSize*hSize, 0.25)
	kW := randF32(hSize*hSize, 0.25)
	vW := randF32(hSize*hSize, 0.25)
	oW := randF32(hSize*hSize, 0.25)
	qB := randF32(hSize, 0.5)
	kB := randF32(hSize, 0.5)
	vB := randF32(hSize, 0.5)
	oB := randF32(hSize, 0.5)
	gateW := randF32(inter*hSize, 0.2)
	upW := randF32(inter*hSize, 0.2)
	downW := randF32(hSize*inter, 0.2)
	finalLN := randF32(hSize, 0.5)
	for i := range finalLN {
		finalLN[i] += 1.0
	}

	build := func(dir string, withBias bool) {
		cfg := `{
			"model_type": "cohere",
			"vocab_size": 8,
			"hidden_size": 8,
			"intermediate_size": 12,
			"num_hidden_layers": 1,
			"num_attention_heads": 2,
			"num_key_value_heads": 2,
			"layer_norm_eps": 1e-5,
			"logit_scale": 0.5,
			"attention_bias": ` + map[bool]string{true: "true", false: "false"}[withBias] + `
		}`
		ts := []c5SynthTensor{
			{"model.embed_tokens.weight", []int{vocab, hSize}, embedW},
			{"model.layers.0.input_layernorm.weight", []int{hSize}, inLN},
			{"model.layers.0.self_attn.q_proj.weight", []int{hSize, hSize}, qW},
			{"model.layers.0.self_attn.k_proj.weight", []int{hSize, hSize}, kW},
			{"model.layers.0.self_attn.v_proj.weight", []int{hSize, hSize}, vW},
			{"model.layers.0.self_attn.o_proj.weight", []int{hSize, hSize}, oW},
			{"model.layers.0.mlp.gate_proj.weight", []int{inter, hSize}, gateW},
			{"model.layers.0.mlp.up_proj.weight", []int{inter, hSize}, upW},
			{"model.layers.0.mlp.down_proj.weight", []int{hSize, inter}, downW},
			{"model.norm.weight", []int{hSize}, finalLN},
		}
		if withBias {
			ts = append(ts,
				c5SynthTensor{"model.layers.0.self_attn.q_proj.bias", []int{hSize}, qB},
				c5SynthTensor{"model.layers.0.self_attn.k_proj.bias", []int{hSize}, kB},
				c5SynthTensor{"model.layers.0.self_attn.v_proj.bias", []int{hSize}, vB},
				c5SynthTensor{"model.layers.0.self_attn.o_proj.bias", []int{hSize}, oB},
			)
		}
		writeC5SynthCheckpoint(t, dir, cfg, ts)
	}

	dirNoBias, dirBias := t.TempDir(), t.TempDir()
	build(dirNoBias, false)
	build(dirBias, true)

	m0, err := Load(dirNoBias)
	if err != nil {
		t.Fatalf("Load(no bias): %v", err)
	}
	defer m0.Close()
	m1, err := Load(dirBias)
	if err != nil {
		t.Fatalf("Load(bias): %v", err)
	}
	defer m1.Close()

	l0, err := m0.LastLogits([]int{1, 3, 5})
	if err != nil {
		t.Fatalf("LastLogits(no bias): %v", err)
	}
	l1, err := m1.LastLogits([]int{1, 3, 5})
	if err != nil {
		t.Fatalf("LastLogits(bias): %v", err)
	}
	if d := maxAbsDiff(l0, l1); d < 1e-2 {
		t.Errorf("cohere attention_bias=true diff = %.3e < 1e-2; biases may be ignored", d)
	}
}
