package forward

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

// TestSyntheticLFM2ConvBiasAutoAdjustFullAttnIdxsAndKernel5 exercises every
// LFM2 path that lfm2-tiny cannot see:
//   - full_attn_idxs (instead of layer_types) producing [conv, full_attention, conv]
//   - conv_L_cache = 5 with a 6-token prompt (covering both the first K-1=4
//     left-padded positions and full-window positions 4 and 5)
//   - conv_bias = true on all three Lfm2ShortConv submodules (in_proj, conv, out_proj)
//   - block_auto_adjust_ff_dim = true with block_ffn_dim_multiplier = 1.25 and
//     block_multiple_of = 8 (raw intermediate_size=20 -> adjusted 16)
//   - untied lm_head.weight (tie_word_embeddings = false) and custom norm_eps = 1e-4
//
// All 6 positions' logits are verified against an independent reference written
// directly from HF's modeling_lfm2.py, and zeroing each of the three conv biases
// individually is confirmed to change the output.
func TestSyntheticLFM2ConvBiasAutoAdjustFullAttnIdxsAndKernel5(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(801, 802))

	const (
		vocab      = 10
		hidden     = 8
		rawInter   = 20 // int(2*20/3)=13 -> int(1.25*13)=16 -> ceil_mult8(16)=16
		adjInter   = 16
		nLayers    = 3
		nHeads     = 2
		nKV        = 1
		headDim    = hidden / nHeads
		convKernel = 5
		normEps    = 1e-4
		ropeTheta  = 500000.0
		ffnMult    = 1.25
		ffnMultOf  = 8
	)

	f64 := func(s []float32) []float64 {
		out := make([]float64, len(s))
		for i, v := range s {
			out[i] = float64(v)
		}
		return out
	}
	matVec := func(w []float32, b []float32, rows, cols int, x []float64) []float64 {
		out := make([]float64, rows)
		for r := range rows {
			var s float64
			for c := range cols {
				s += float64(w[r*cols+c]) * x[c]
			}
			if b != nil {
				s += float64(b[r])
			}
			out[r] = s
		}
		return out
	}
	refRMS := func(x, w []float64, eps float64) []float64 {
		var sq float64
		for _, v := range x {
			sq += v * v
		}
		inv := 1.0 / math.Sqrt(sq/float64(len(x))+eps)
		y := make([]float64, len(x))
		for i := range x {
			y[i] = x[i] * inv * w[i]
		}
		return y
	}
	refMLP := func(x []float64, w1, w3, w2 []float32) []float64 {
		g := matVec(w1, nil, adjInter, hidden, x)
		u := matVec(w3, nil, adjInter, hidden, x)
		mid := make([]float64, adjInter)
		for i := range adjInter {
			mid[i] = (g[i] / (1.0 + math.Exp(-g[i]))) * u[i]
		}
		return matVec(w2, nil, hidden, adjInter, mid)
	}

	embedW := randF32(rng, vocab*hidden, 0, 0.5)
	embedNormW := randF32(rng, hidden, 1.0, 0.2)
	lmHeadW := randF32(rng, vocab*hidden, 0, 0.4)

	type layerW struct {
		isAttn             bool
		opNorm, ffnNorm    []float32
		inProjW, inProjB   []float32
		convW, convB       []float32
		outProjW, outProjB []float32
		qW, kW, vW, oW     []float32
		qNorm, kNorm       []float32
		w1, w3, w2         []float32
	}
	lw := make([]layerW, nLayers)
	for l := range nLayers {
		w := layerW{
			isAttn:  l == 1,
			opNorm:  randF32(rng, hidden, 1.0, 0.2),
			ffnNorm: randF32(rng, hidden, 1.0, 0.2),
			w1:      randF32(rng, adjInter*hidden, 0, 0.3),
			w3:      randF32(rng, adjInter*hidden, 0, 0.3),
			w2:      randF32(rng, hidden*adjInter, 0, 0.3),
		}
		if w.isAttn {
			w.qW = randF32(rng, nHeads*headDim*hidden, 0, 0.35)
			w.kW = randF32(rng, nKV*headDim*hidden, 0, 0.35)
			w.vW = randF32(rng, nKV*headDim*hidden, 0, 0.35)
			w.oW = randF32(rng, hidden*nHeads*headDim, 0, 0.35)
			w.qNorm = randF32(rng, headDim, 1.0, 0.2)
			w.kNorm = randF32(rng, headDim, 1.0, 0.2)
		} else {
			w.inProjW = randF32(rng, 3*hidden*hidden, 0, 0.35)
			w.inProjB = randF32(rng, 3*hidden, 0, 0.3)
			w.convW = randF32(rng, hidden*convKernel, 0, 0.4)
			w.convB = randF32(rng, hidden, 0, 0.3)
			w.outProjW = randF32(rng, hidden*hidden, 0, 0.35)
			w.outProjB = randF32(rng, hidden, 0, 0.3)
		}
		lw[l] = w
	}

	build := func(zeroBias string) string {
		dir := t.TempDir()
		cfgJSON := fmt.Sprintf(`{
			"model_type": "lfm2",
			"vocab_size": %d, "hidden_size": %d, "intermediate_size": %d,
			"num_hidden_layers": %d, "num_attention_heads": %d, "num_key_value_heads": %d,
			"max_position_embeddings": 64, "norm_eps": %g,
			"full_attn_idxs": [1],
			"conv_L_cache": %d, "conv_bias": true,
			"block_auto_adjust_ff_dim": true,
			"block_ffn_dim_multiplier": %g, "block_multiple_of": %d,
			"rope_parameters": {"rope_type": "default", "rope_theta": %g},
			"tie_word_embeddings": false
		}`, vocab, hidden, rawInter, nLayers, nHeads, nKV, normEps, convKernel, ffnMult, ffnMultOf, ropeTheta)

		ts := []c6SynthTensor{
			{"model.embed_tokens.weight", []int{vocab, hidden}, embedW},
			{"model.embedding_norm.weight", []int{hidden}, embedNormW},
			{"lm_head.weight", []int{vocab, hidden}, lmHeadW},
		}
		for l, w := range lw {
			pfx := fmt.Sprintf("model.layers.%d.", l)
			ts = append(ts,
				c6SynthTensor{pfx + "operator_norm.weight", []int{hidden}, w.opNorm},
				c6SynthTensor{pfx + "ffn_norm.weight", []int{hidden}, w.ffnNorm},
				c6SynthTensor{pfx + "feed_forward.w1.weight", []int{adjInter, hidden}, w.w1},
				c6SynthTensor{pfx + "feed_forward.w3.weight", []int{adjInter, hidden}, w.w3},
				c6SynthTensor{pfx + "feed_forward.w2.weight", []int{hidden, adjInter}, w.w2},
			)
			if w.isAttn {
				ts = append(ts,
					c6SynthTensor{pfx + "self_attn.q_proj.weight", []int{nHeads * headDim, hidden}, w.qW},
					c6SynthTensor{pfx + "self_attn.k_proj.weight", []int{nKV * headDim, hidden}, w.kW},
					c6SynthTensor{pfx + "self_attn.v_proj.weight", []int{nKV * headDim, hidden}, w.vW},
					c6SynthTensor{pfx + "self_attn.out_proj.weight", []int{hidden, nHeads * headDim}, w.oW},
					c6SynthTensor{pfx + "self_attn.q_layernorm.weight", []int{headDim}, w.qNorm},
					c6SynthTensor{pfx + "self_attn.k_layernorm.weight", []int{headDim}, w.kNorm},
				)
			} else {
				inB := w.inProjB
				cB := w.convB
				outB := w.outProjB
				if zeroBias == "in_proj" {
					inB = make([]float32, len(inB))
				}
				if zeroBias == "conv" {
					cB = make([]float32, len(cB))
				}
				if zeroBias == "out_proj" {
					outB = make([]float32, len(outB))
				}
				ts = append(ts,
					c6SynthTensor{pfx + "conv.in_proj.weight", []int{3 * hidden, hidden}, w.inProjW},
					c6SynthTensor{pfx + "conv.in_proj.bias", []int{3 * hidden}, inB},
					c6SynthTensor{pfx + "conv.conv.weight", []int{hidden, 1, convKernel}, w.convW},
					c6SynthTensor{pfx + "conv.conv.bias", []int{hidden}, cB},
					c6SynthTensor{pfx + "conv.out_proj.weight", []int{hidden, hidden}, w.outProjW},
					c6SynthTensor{pfx + "conv.out_proj.bias", []int{hidden}, outB},
				)
			}
		}
		writeC6SynthCheckpoint(t, dir, cfgJSON, ts)
		return dir
	}

	prompt := []int{0, 3, 7, 2, 9, 4}
	m, err := Load(build(""))
	if err != nil {
		t.Fatalf("Load(lfm2 synthetic): %v", err)
	}
	defer m.Close()

	if m.Config().IntermediateSize != adjInter {
		t.Fatalf("IntermediateSize = %d, want %d", m.Config().IntermediateSize, adjInter)
	}

	gotAll, err := m.AllLogits(prompt)
	if err != nil {
		t.Fatalf("AllLogits: %v", err)
	}

	// Independent reference calculation directly from HF modeling_lfm2.py.
	seqLen := len(prompt)
	x := make([][]float64, seqLen)
	for p, id := range prompt {
		x[p] = f64(embedW[id*hidden : (id+1)*hidden])
	}
	invFreq := make([]float64, headDim/2)
	for i := range headDim / 2 {
		invFreq[i] = 1.0 / math.Pow(ropeTheta, float64(2*i)/float64(headDim))
	}
	rotHalf := func(v []float64, pos int) []float64 {
		half := len(v) / 2
		out := make([]float64, len(v))
		for i := range half {
			ang := float64(pos) * invFreq[i]
			c, s := math.Cos(ang), math.Sin(ang)
			out[i] = v[i]*c - v[i+half]*s
			out[i+half] = v[i+half]*c + v[i]*s
		}
		return out
	}

	for _, w := range lw {
		h := make([][]float64, seqLen)
		for p := range seqLen {
			h[p] = refRMS(x[p], f64(w.opNorm), normEps)
		}

		opOut := make([][]float64, seqLen)
		if w.isAttn {
			qs := make([][][]float64, seqLen)
			ks := make([][][]float64, seqLen)
			vs := make([][][]float64, seqLen)
			for p := range seqLen {
				qFlat := matVec(w.qW, nil, nHeads*headDim, hidden, h[p])
				kFlat := matVec(w.kW, nil, nKV*headDim, hidden, h[p])
				vFlat := matVec(w.vW, nil, nKV*headDim, hidden, h[p])
				qs[p] = make([][]float64, nHeads)
				for hd := range nHeads {
					qn := refRMS(qFlat[hd*headDim:(hd+1)*headDim], f64(w.qNorm), normEps)
					qs[p][hd] = rotHalf(qn, p)
				}
				ks[p] = make([][]float64, nKV)
				vs[p] = make([][]float64, nKV)
				for hd := range nKV {
					kn := refRMS(kFlat[hd*headDim:(hd+1)*headDim], f64(w.kNorm), normEps)
					ks[p][hd] = rotHalf(kn, p)
					vs[p][hd] = vFlat[hd*headDim : (hd+1)*headDim]
				}
			}
			scale := 1.0 / math.Sqrt(float64(headDim))
			for p := range seqLen {
				cat := make([]float64, nHeads*headDim)
				for hd := range nHeads {
					kv := hd / (nHeads / nKV)
					scores := make([]float64, p+1)
					mVal := math.Inf(-1)
					for k := range p + 1 {
						var s float64
						for d := range headDim {
							s += qs[p][hd][d] * ks[k][kv][d]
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
						for d := range headDim {
							cat[hd*headDim+d] += wt * vs[k][kv][d]
						}
					}
				}
				opOut[p] = matVec(w.oW, nil, hidden, nHeads*headDim, cat)
			}
		} else {
			// Lfm2ShortConv: BCx = in_proj(h), bx = B*x, pad left by K-1 zeros,
			// depthwise conv1d + conv.bias, y = C*convOut, out_proj(y).
			B := make([][]float64, seqLen)
			C := make([][]float64, seqLen)
			bx := make([][]float64, seqLen)
			for p := range seqLen {
				bcx := matVec(w.inProjW, w.inProjB, 3*hidden, hidden, h[p])
				B[p] = bcx[:hidden]
				C[p] = bcx[hidden : 2*hidden]
				xPart := bcx[2*hidden:]
				bx[p] = make([]float64, hidden)
				for c := range hidden {
					bx[p][c] = B[p][c] * xPart[c]
				}
			}
			// Explicit zero-padded buffer [seqLen + 2*(K-1)][hidden], matching
			// F.conv1d(..., padding=K-1)[:, :, :seqLen].
			pad := convKernel - 1
			padded := make([][]float64, seqLen+2*pad)
			for i := range padded {
				padded[i] = make([]float64, hidden)
			}
			for p := range seqLen {
				copy(padded[pad+p], bx[p])
			}
			for p := range seqLen {
				y := make([]float64, hidden)
				for c := range hidden {
					acc := float64(w.convB[c])
					for k := range convKernel {
						acc += padded[p+k][c] * float64(w.convW[c*convKernel+k])
					}
					y[c] = C[p][c] * acc
				}
				opOut[p] = matVec(w.outProjW, w.outProjB, hidden, hidden, y)
			}
		}

		for p := range seqLen {
			for d := range hidden {
				x[p][d] += opOut[p][d]
			}
		}
		for p := range seqLen {
			mh := refRMS(x[p], f64(w.ffnNorm), normEps)
			delta := refMLP(mh, w.w1, w.w3, w.w2)
			for d := range hidden {
				x[p][d] += delta[d]
			}
		}
	}

	for p := range seqLen {
		want := matVec(lmHeadW, nil, vocab, hidden, refRMS(x[p], f64(embedNormW), normEps))
		if d := maxAbsDiff(gotAll[p], want); d > 1e-12 {
			t.Fatalf("pos %d logits max_abs_diff = %.3e > 1e-12\n got: %v\nwant: %v", p, d, gotAll[p], want)
		}
	}

	// Verify each of the three conv biases visibly contributes to the logits.
	lastGot := gotAll[seqLen-1]
	for _, which := range []string{"in_proj", "conv", "out_proj"} {
		mz, err := Load(build(which))
		if err != nil {
			t.Fatalf("Load(zero %s bias): %v", which, err)
		}
		lz, err := mz.LastLogits(prompt)
		mz.Close()
		if err != nil {
			t.Fatalf("LastLogits(zero %s bias): %v", which, err)
		}
		if d := maxAbsDiff(lastGot, lz); d < 1e-3 {
			t.Errorf("zeroing conv %s bias changed logits by only %.3e (< 1e-3)", which, d)
		}
	}
}

// TestSyntheticLFM2CausalConv1dPaddingAndKernels directly checks
// causalDepthwiseConv1d across kernel sizes 1, 3, and 5 (with and without bias),
// including the left-padded prefix positions 0..K-2.
func TestSyntheticLFM2CausalConv1dPaddingAndKernels(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(803, 804))

	const (
		seqLen     = 7
		hiddenSize = 4
	)
	u := make([][]float64, seqLen)
	for pos := range seqLen {
		u[pos] = make([]float64, hiddenSize)
		for c := range hiddenSize {
			u[pos][c] = rng.NormFloat64()
		}
	}

	for _, kSize := range []int{1, 3, 5} {
		w := make([]float64, hiddenSize*kSize)
		for i := range w {
			w[i] = rng.NormFloat64()
		}
		bias := make([]float64, hiddenSize)
		for c := range hiddenSize {
			bias[c] = rng.NormFloat64()
		}
		for _, withBias := range []bool{false, true} {
			var b []float64
			if withBias {
				b = bias
			}
			got := causalDepthwiseConv1d(u, w, b, hiddenSize, kSize)

			// Independent padded-sequence reference: pad K-1 zeros on the left.
			pad := kSize - 1
			for pos := range seqLen {
				for c := range hiddenSize {
					var want float64
					if b != nil {
						want = b[c]
					}
					for k := range kSize {
						idx := pos + k - pad
						if idx >= 0 {
							want += u[idx][c] * w[c*kSize+k]
						}
					}
					if diff := math.Abs(got[pos][c] - want); diff > 1e-14 {
						t.Fatalf("K=%d withBias=%v pos=%d ch=%d: got=%g want=%g diff=%.3e",
							kSize, withBias, pos, c, got[pos][c], want, diff)
					}
				}
			}
		}
	}
}

// TestSyntheticLFM2NullMultiplierAndAllConv verifies an all-conv checkpoint
// (full_attn_idxs: []) with conv_L_cache = 1 and block_ffn_dim_multiplier = null
// (which skips block_multiple_of rounding in HF Lfm2MLP.__init__).
func TestSyntheticLFM2NullMultiplierAndAllConv(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(805, 806))

	const (
		vocab      = 8
		hidden     = 4
		rawInter   = 20 // int(2*20/3) = 13; null multiplier skips multiple_of=16
		adjInter   = 13
		convKernel = 1
		normEps    = 1e-5
	)

	embedW := randF32(rng, vocab*hidden, 0, 0.5)
	embedNormW := randF32(rng, hidden, 1.0, 0.1)
	opNormW := randF32(rng, hidden, 1.0, 0.1)
	ffnNormW := randF32(rng, hidden, 1.0, 0.1)
	inProjW := randF32(rng, 3*hidden*hidden, 0, 0.3)
	convW := randF32(rng, hidden*convKernel, 0, 0.4)
	outProjW := randF32(rng, hidden*hidden, 0, 0.3)
	w1 := randF32(rng, adjInter*hidden, 0, 0.3)
	w3 := randF32(rng, adjInter*hidden, 0, 0.3)
	w2 := randF32(rng, hidden*adjInter, 0, 0.3)

	cfgJSON := fmt.Sprintf(`{
		"model_type": "lfm2",
		"vocab_size": %d, "hidden_size": %d, "intermediate_size": %d,
		"num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1,
		"full_attn_idxs": [],
		"conv_L_cache": %d, "conv_bias": false,
		"block_auto_adjust_ff_dim": true,
		"block_ffn_dim_multiplier": null, "block_multiple_of": 16
	}`, vocab, hidden, rawInter, convKernel)

	ts := []c6SynthTensor{
		{"model.embed_tokens.weight", []int{vocab, hidden}, embedW},
		{"model.embedding_norm.weight", []int{hidden}, embedNormW},
		{"model.layers.0.operator_norm.weight", []int{hidden}, opNormW},
		{"model.layers.0.ffn_norm.weight", []int{hidden}, ffnNormW},
		{"model.layers.0.conv.in_proj.weight", []int{3 * hidden, hidden}, inProjW},
		{"model.layers.0.conv.conv.weight", []int{hidden, 1, convKernel}, convW},
		{"model.layers.0.conv.out_proj.weight", []int{hidden, hidden}, outProjW},
		{"model.layers.0.feed_forward.w1.weight", []int{adjInter, hidden}, w1},
		{"model.layers.0.feed_forward.w3.weight", []int{adjInter, hidden}, w3},
		{"model.layers.0.feed_forward.w2.weight", []int{hidden, adjInter}, w2},
	}

	dir := t.TempDir()
	writeC6SynthCheckpoint(t, dir, cfgJSON, ts)
	m, err := Load(dir)
	if err != nil {
		t.Fatalf("Load(all-conv): %v", err)
	}
	defer m.Close()

	if m.Config().IntermediateSize != adjInter {
		t.Fatalf("IntermediateSize = %d, want %d", m.Config().IntermediateSize, adjInter)
	}
	if !m.Config().Layers[0].IsShortConv {
		t.Fatal("expected layer 0 to be conv")
	}

	prompt := []int{1, 5, 2}
	got, err := m.LastLogits(prompt)
	if err != nil {
		t.Fatalf("LastLogits: %v", err)
	}

	// Independent reference for K=1 (pointwise conv, no cross-position mixing, tied head):
	// only the last token id=2 determines the last logits.
	f64 := func(s []float32) []float64 {
		out := make([]float64, len(s))
		for i, v := range s {
			out[i] = float64(v)
		}
		return out
	}
	matVec := func(w []float32, rows, cols int, x []float64) []float64 {
		out := make([]float64, rows)
		for r := range rows {
			var s float64
			for c := range cols {
				s += float64(w[r*cols+c]) * x[c]
			}
			out[r] = s
		}
		return out
	}
	refRMS := func(x, w []float64) []float64 {
		var sq float64
		for _, v := range x {
			sq += v * v
		}
		inv := 1.0 / math.Sqrt(sq/float64(len(x))+normEps)
		y := make([]float64, len(x))
		for i := range x {
			y[i] = x[i] * inv * w[i]
		}
		return y
	}

	x := f64(embedW[2*hidden : 3*hidden])
	h := refRMS(x, f64(opNormW))
	bcx := matVec(inProjW, 3*hidden, hidden, h)
	y := make([]float64, hidden)
	for c := range hidden {
		y[c] = bcx[hidden+c] * (bcx[c] * bcx[2*hidden+c] * float64(convW[c]))
	}
	opOut := matVec(outProjW, hidden, hidden, y)
	for d := range hidden {
		x[d] += opOut[d]
	}
	mh := refRMS(x, f64(ffnNormW))
	g := matVec(w1, adjInter, hidden, mh)
	u := matVec(w3, adjInter, hidden, mh)
	mid := make([]float64, adjInter)
	for i := range adjInter {
		mid[i] = (g[i] / (1.0 + math.Exp(-g[i]))) * u[i]
	}
	mlpOut := matVec(w2, hidden, adjInter, mid)
	for d := range hidden {
		x[d] += mlpOut[d]
	}
	want := matVec(embedW, vocab, hidden, refRMS(x, f64(embedNormW)))

	if d := maxAbsDiff(got, want); d > 1e-12 {
		t.Fatalf("all-conv K=1 logits max_abs_diff = %.3e > 1e-12\n got: %v\nwant: %v", d, got, want)
	}
}
