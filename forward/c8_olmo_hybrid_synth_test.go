package forward

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

// TestSyntheticOlmoHybridRoPEBiasCombinedConvAndAllowNegFalse exercises every
// olmo_hybrid path that olmo_hybrid-tiny cannot see:
//   - linear_allow_neg_eigval = false (beta in [0, 1) rather than [0, 2))
//   - combined linear_attn.conv1d.weight layout (instead of split q/k/v_conv1d)
//   - RoPE enabled (rope_theta = 500000) on full_attention layers
//   - GQA (num_attention_heads=4, num_key_value_heads=2) + GVA (num_k=2, num_v=4)
//   - attention_bias = true on full_attention layers
//   - large rms_norm_eps = 1e-2 confirming o_norm keeps HF's hardcoded eps=1e-5
//   - per-layer norm placement (NormPre on linear_attention, NormPostOnly on full_attention)
func TestSyntheticOlmoHybridRoPEBiasCombinedConvAndAllowNegFalse(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(8805, 8806))

	const (
		vocab      = 12
		hidden     = 8
		inter      = 12
		nLayers    = 2 // default layer_types -> [linear_attention, full_attention]
		nHeads     = 4
		nKV        = 2
		headDim    = 2 // nHeads*headDim = 8
		nKHeads    = 2
		nVHeads    = 4
		headKDim   = 3
		headVDim   = 4
		keyDim     = nKHeads * headKDim
		valueDim   = nVHeads * headVDim
		convDim    = 2*keyDim + valueDim
		convKernel = 5
		rmsEps     = 1e-2 // distinct from o_norm's hardcoded 1e-5
		oNormEps   = 1e-5
		ropeTheta  = 500000.0
	)

	f64 := func(s []float32) []float64 {
		out := make([]float64, len(s))
		for i, v := range s {
			out[i] = float64(v)
		}
		return out
	}
	matVec := func(w, b []float32, rows, cols int, x []float64) []float64 {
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
	refSiLU := func(v float64) float64 { return v / (1.0 + math.Exp(-v)) }
	refSigmoid := func(v float64) float64 { return 1.0 / (1.0 + math.Exp(-v)) }
	refSoftplus := func(v float64) float64 {
		if v > 20.0 {
			return v
		}
		return math.Log1p(math.Exp(v))
	}

	embedW := randF32(rng, vocab*hidden, 0, 0.5)
	finalNormW := randF32(rng, hidden, 1.0, 0.2)
	lmHeadW := randF32(rng, vocab*hidden, 0, 0.4)

	// Layer 0: linear_attention (NormPre) with combined conv1d.weight
	l0InNorm := randF32(rng, hidden, 1.0, 0.2)
	l0PostNorm := randF32(rng, hidden, 1.0, 0.2)
	l0Q := randF32(rng, keyDim*hidden, 0, 0.3)
	l0K := randF32(rng, keyDim*hidden, 0, 0.3)
	l0V := randF32(rng, valueDim*hidden, 0, 0.3)
	l0G := randF32(rng, valueDim*hidden, 0, 0.3)
	l0B := randF32(rng, nVHeads*hidden, 0, 0.3)
	l0A := randF32(rng, nVHeads*hidden, 0, 0.3)
	l0Conv := randF32(rng, convDim*convKernel, 0, 0.35)
	l0DtB := randF32(rng, nVHeads, 0.1, 0.3)
	l0ALog := randF32(rng, nVHeads, 0.0, 0.4)
	l0ONorm := randF32(rng, headVDim, 1.0, 0.2)
	l0O := randF32(rng, hidden*valueDim, 0, 0.3)
	l0Gate := randF32(rng, inter*hidden, 0, 0.3)
	l0Up := randF32(rng, inter*hidden, 0, 0.3)
	l0Down := randF32(rng, hidden*inter, 0, 0.3)

	// Layer 1: full_attention (NormPostOnly) with whole-vector QK norm, RoPE, attention_bias=true
	l1PostAttn := randF32(rng, hidden, 1.0, 0.2)
	l1PostFFN := randF32(rng, hidden, 1.0, 0.2)
	l1QW := randF32(rng, nHeads*headDim*hidden, 0, 0.3)
	l1QB := randF32(rng, nHeads*headDim, 0, 0.3)
	l1KW := randF32(rng, nKV*headDim*hidden, 0, 0.3)
	l1KB := randF32(rng, nKV*headDim, 0, 0.3)
	l1VW := randF32(rng, nKV*headDim*hidden, 0, 0.3)
	l1VB := randF32(rng, nKV*headDim, 0, 0.3)
	l1OW := randF32(rng, hidden*nHeads*headDim, 0, 0.3)
	l1OB := randF32(rng, hidden, 0, 0.3)
	l1QNorm := randF32(rng, nHeads*headDim, 1.0, 0.2)
	l1KNorm := randF32(rng, nKV*headDim, 1.0, 0.2)
	l1Gate := randF32(rng, inter*hidden, 0, 0.3)
	l1Up := randF32(rng, inter*hidden, 0, 0.3)
	l1Down := randF32(rng, hidden*inter, 0, 0.3)

	cfgJSON := fmt.Sprintf(`{
		"model_type": "olmo_hybrid",
		"vocab_size": %d, "hidden_size": %d, "intermediate_size": %d,
		"num_hidden_layers": %d, "num_attention_heads": %d, "num_key_value_heads": %d,
		"max_position_embeddings": 64, "rms_norm_eps": %g,
		"attention_bias": true, "tie_word_embeddings": false,
		"linear_num_key_heads": %d, "linear_num_value_heads": %d,
		"linear_key_head_dim": %d, "linear_value_head_dim": %d,
		"linear_conv_kernel_dim": %d, "linear_allow_neg_eigval": false,
		"rope_parameters": {"rope_type": "default", "rope_theta": %g}
	}`, vocab, hidden, inter, nLayers, nHeads, nKV, rmsEps,
		nKHeads, nVHeads, headKDim, headVDim, convKernel, ropeTheta)

	ts := []c6SynthTensor{
		{"model.embed_tokens.weight", []int{vocab, hidden}, embedW},
		{"model.norm.weight", []int{hidden}, finalNormW},
		{"lm_head.weight", []int{vocab, hidden}, lmHeadW},

		{"model.layers.0.input_layernorm.weight", []int{hidden}, l0InNorm},
		{"model.layers.0.post_attention_layernorm.weight", []int{hidden}, l0PostNorm},
		{"model.layers.0.linear_attn.q_proj.weight", []int{keyDim, hidden}, l0Q},
		{"model.layers.0.linear_attn.k_proj.weight", []int{keyDim, hidden}, l0K},
		{"model.layers.0.linear_attn.v_proj.weight", []int{valueDim, hidden}, l0V},
		{"model.layers.0.linear_attn.g_proj.weight", []int{valueDim, hidden}, l0G},
		{"model.layers.0.linear_attn.b_proj.weight", []int{nVHeads, hidden}, l0B},
		{"model.layers.0.linear_attn.a_proj.weight", []int{nVHeads, hidden}, l0A},
		{"model.layers.0.linear_attn.conv1d.weight", []int{convDim, 1, convKernel}, l0Conv},
		{"model.layers.0.linear_attn.dt_bias", []int{nVHeads}, l0DtB},
		{"model.layers.0.linear_attn.A_log", []int{nVHeads}, l0ALog},
		{"model.layers.0.linear_attn.o_norm.weight", []int{headVDim}, l0ONorm},
		{"model.layers.0.linear_attn.o_proj.weight", []int{hidden, valueDim}, l0O},
		{"model.layers.0.mlp.gate_proj.weight", []int{inter, hidden}, l0Gate},
		{"model.layers.0.mlp.up_proj.weight", []int{inter, hidden}, l0Up},
		{"model.layers.0.mlp.down_proj.weight", []int{hidden, inter}, l0Down},

		{"model.layers.1.post_attention_layernorm.weight", []int{hidden}, l1PostAttn},
		{"model.layers.1.post_feedforward_layernorm.weight", []int{hidden}, l1PostFFN},
		{"model.layers.1.self_attn.q_proj.weight", []int{nHeads * headDim, hidden}, l1QW},
		{"model.layers.1.self_attn.q_proj.bias", []int{nHeads * headDim}, l1QB},
		{"model.layers.1.self_attn.k_proj.weight", []int{nKV * headDim, hidden}, l1KW},
		{"model.layers.1.self_attn.k_proj.bias", []int{nKV * headDim}, l1KB},
		{"model.layers.1.self_attn.v_proj.weight", []int{nKV * headDim, hidden}, l1VW},
		{"model.layers.1.self_attn.v_proj.bias", []int{nKV * headDim}, l1VB},
		{"model.layers.1.self_attn.o_proj.weight", []int{hidden, nHeads * headDim}, l1OW},
		{"model.layers.1.self_attn.o_proj.bias", []int{hidden}, l1OB},
		{"model.layers.1.self_attn.q_norm.weight", []int{nHeads * headDim}, l1QNorm},
		{"model.layers.1.self_attn.k_norm.weight", []int{nKV * headDim}, l1KNorm},
		{"model.layers.1.mlp.gate_proj.weight", []int{inter, hidden}, l1Gate},
		{"model.layers.1.mlp.up_proj.weight", []int{inter, hidden}, l1Up},
		{"model.layers.1.mlp.down_proj.weight", []int{hidden, inter}, l1Down},
	}

	dir := t.TempDir()
	writeC6SynthCheckpoint(t, dir, cfgJSON, ts)
	m, err := Load(dir)
	if err != nil {
		t.Fatalf("Load(olmo_hybrid synth): %v", err)
	}
	defer m.Close()

	prompt := []int{0, 3, 7, 11, 2, 6}
	gotAll, err := m.AllLogits(prompt)
	if err != nil {
		t.Fatalf("AllLogits: %v", err)
	}

	// Independent reference from HF modeling_olmo_hybrid.py.
	seqLen := len(prompt)
	x := make([][]float64, seqLen)
	for p, id := range prompt {
		x[p] = f64(embedW[id*hidden : (id+1)*hidden])
	}

	// Layer 0: NormPre + OlmoHybridGatedDeltaNet (allow_neg_eigval=false, o_norm eps=1e-5) + MLP
	qkv := make([][]float64, seqLen)
	gs := make([][]float64, seqLen)
	bs := make([][]float64, seqLen)
	as := make([][]float64, seqLen)
	for p := range seqLen {
		h0 := refRMS(x[p], f64(l0InNorm), rmsEps)
		q := matVec(l0Q, nil, keyDim, hidden, h0)
		k := matVec(l0K, nil, keyDim, hidden, h0)
		v := matVec(l0V, nil, valueDim, hidden, h0)
		row := make([]float64, convDim)
		copy(row[:keyDim], q)
		copy(row[keyDim:2*keyDim], k)
		copy(row[2*keyDim:], v)
		qkv[p] = row
		gs[p] = matVec(l0G, nil, valueDim, hidden, h0)
		bs[p] = matVec(l0B, nil, nVHeads, hidden, h0)
		as[p] = matVec(l0A, nil, nVHeads, hidden, h0)
	}
	convOut := make([][]float64, seqLen)
	for p := range seqLen {
		row := make([]float64, convDim)
		for c := range convDim {
			var acc float64
			for k := range convKernel {
				src := p + k - (convKernel - 1)
				if src >= 0 {
					acc += qkv[src][c] * float64(l0Conv[c*convKernel+k])
				}
			}
			row[c] = refSiLU(acc)
		}
		convOut[p] = row
	}
	l2 := func(vec []float64) []float64 {
		var sq float64
		for _, v := range vec {
			sq += v * v
		}
		inv := 1.0 / math.Sqrt(sq+1e-6)
		out := make([]float64, len(vec))
		for i, v := range vec {
			out[i] = v * inv
		}
		return out
	}
	core := make([][]float64, seqLen)
	for p := range seqLen {
		core[p] = make([]float64, valueDim)
	}
	vPerK := nVHeads / nKHeads
	for vh := range nVHeads {
		kh := vh / vPerK
		S := make([][]float64, headKDim)
		for i := range headKDim {
			S[i] = make([]float64, headVDim)
		}
		for p := range seqLen {
			qt := l2(convOut[p][kh*headKDim : (kh+1)*headKDim])
			for i := range qt {
				qt[i] /= math.Sqrt(float64(headKDim))
			}
			kt := l2(convOut[p][keyDim+kh*headKDim : keyDim+(kh+1)*headKDim])
			vt := convOut[p][2*keyDim+vh*headVDim : 2*keyDim+(vh+1)*headVDim]
			bt := refSigmoid(bs[p][vh]) // allow_neg_eigval=false -> NO *2.0
			dec := math.Exp(-math.Exp(float64(l0ALog[vh])) * refSoftplus(as[p][vh]+float64(l0DtB[vh])))
			for i := range headKDim {
				for j := range headVDim {
					S[i][j] *= dec
				}
			}
			for j := range headVDim {
				var mem float64
				for i := range headKDim {
					mem += S[i][j] * kt[i]
				}
				d := (vt[j] - mem) * bt
				for i := range headKDim {
					S[i][j] += kt[i] * d
				}
				var o float64
				for i := range headKDim {
					o += S[i][j] * qt[i]
				}
				core[p][vh*headVDim+j] = o
			}
		}
	}
	for p := range seqLen {
		for vh := range nVHeads {
			lo := vh * headVDim
			normed := refRMS(core[p][lo:lo+headVDim], f64(l0ONorm), oNormEps)
			for d := range headVDim {
				core[p][lo+d] = normed[d] * refSiLU(gs[p][lo+d])
			}
		}
		op := matVec(l0O, nil, hidden, valueDim, core[p])
		for d := range hidden {
			x[p][d] += op[d]
		}
		mh := refRMS(x[p], f64(l0PostNorm), rmsEps)
		g := matVec(l0Gate, nil, inter, hidden, mh)
		u := matVec(l0Up, nil, inter, hidden, mh)
		mid := make([]float64, inter)
		for i := range inter {
			mid[i] = refSiLU(g[i]) * u[i]
		}
		mo := matVec(l0Down, nil, hidden, inter, mid)
		for d := range hidden {
			x[p][d] += mo[d]
		}
	}

	// Layer 1: NormPostOnly + whole-vector QK norm + RoPE (headDim=2 -> 1 pair)
	invFreq := []float64{1.0}
	rotHead := func(v []float64, pos int) []float64 {
		c, s := math.Cos(float64(pos)*invFreq[0]), math.Sin(float64(pos)*invFreq[0])
		return []float64{v[0]*c - v[1]*s, v[1]*c + v[0]*s}
	}
	qs := make([][][]float64, seqLen)
	ks := make([][][]float64, seqLen)
	vs := make([][][]float64, seqLen)
	for p := range seqLen {
		qf := refRMS(matVec(l1QW, l1QB, nHeads*headDim, hidden, x[p]), f64(l1QNorm), rmsEps)
		kf := refRMS(matVec(l1KW, l1KB, nKV*headDim, hidden, x[p]), f64(l1KNorm), rmsEps)
		vf := matVec(l1VW, l1VB, nKV*headDim, hidden, x[p])
		qs[p] = make([][]float64, nHeads)
		for hd := range nHeads {
			qs[p][hd] = rotHead(qf[hd*headDim:(hd+1)*headDim], p)
		}
		ks[p] = make([][]float64, nKV)
		vs[p] = make([][]float64, nKV)
		for hd := range nKV {
			ks[p][hd] = rotHead(kf[hd*headDim:(hd+1)*headDim], p)
			vs[p][hd] = vf[hd*headDim : (hd+1)*headDim]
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
		ao := refRMS(matVec(l1OW, l1OB, hidden, nHeads*headDim, cat), f64(l1PostAttn), rmsEps)
		for d := range hidden {
			x[p][d] += ao[d]
		}
		g := matVec(l1Gate, nil, inter, hidden, x[p])
		u := matVec(l1Up, nil, inter, hidden, x[p])
		mid := make([]float64, inter)
		for i := range inter {
			mid[i] = refSiLU(g[i]) * u[i]
		}
		mo := refRMS(matVec(l1Down, nil, hidden, inter, mid), f64(l1PostFFN), rmsEps)
		for d := range hidden {
			x[p][d] += mo[d]
		}
	}

	for p := range seqLen {
		want := matVec(lmHeadW, nil, vocab, hidden, refRMS(x[p], f64(finalNormW), rmsEps))
		if d := maxAbsDiff(gotAll[p], want); d > 1e-12 {
			t.Fatalf("pos %d olmo_hybrid synth max_abs_diff = %.3e > 1e-12\n got: %v\nwant: %v", p, d, gotAll[p], want)
		}
	}
}
