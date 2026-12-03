package forward

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

// TestSyntheticKDADecayAxisGVAAndInitialState pins three structural properties
// of kdaRecurrent and kdaLowerboundGate that bailing_hybrid-tiny cannot see:
//  1. Per-channel decay indexes the KEY axis of S[hv, K, V] (broadcast over V),
//     not the value axis (following kda_oracle.py's self-check).
//  2. Rectangular head dims (K=4, V=5), GVA head expansion (nQKHeads=2,
//     nVHeads=4), and non-zero initialState match an independent reference.
//  3. kdaLowerboundGate with nil aLog or nil dtBias matches the formula.
func TestSyntheticKDADecayAxisGVAAndInitialState(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(811, 812))

	t.Run("decay_indexes_key_axis", func(t *testing.T) {
		t.Parallel()
		const (
			T, H, HV, K, V = 3, 2, 2, 4, 5
		)
		q := make([][]float64, T)
		k := make([][]float64, T)
		v := make([][]float64, T)
		g := make([][]float64, T)
		betaZero := make([][]float64, T)
		for pos := range T {
			q[pos] = make([]float64, H*K)
			k[pos] = make([]float64, H*K)
			v[pos] = make([]float64, HV*V)
			g[pos] = make([]float64, HV*K)
			betaZero[pos] = make([]float64, HV)
			for i := range q[pos] {
				q[pos][i] = rng.NormFloat64()
				k[pos][i] = rng.NormFloat64()
			}
			for i := range v[pos] {
				v[pos][i] = rng.NormFloat64()
			}
			for hv := range HV {
				// Annihilate key-row 1 only; other key-rows keep decay 0 (exp(0)=1).
				g[pos][hv*K+1] = -60.0
			}
		}

		// With zero initial state and beta=0, S stays identically zero.
		_, sZero := kdaRecurrent(q, k, v, g, betaZero, H, HV, K, V, nil)
		for hv := range HV {
			for i, val := range sZero[hv] {
				if val != 0 {
					t.Fatalf("beta=0 zero-init S[%d][%d] = %g, want 0", hv, i, val)
				}
			}
		}

		s0 := make([][]float64, HV)
		for hv := range HV {
			s0[hv] = make([]float64, K*V)
			for i := range s0[hv] {
				s0[hv][i] = 1.0 + rng.NormFloat64()
			}
		}
		_, sFinal := kdaRecurrent(q, k, v, g, betaZero, H, HV, K, V, s0)
		for hv := range HV {
			for ki := range K {
				factor := math.Pow(math.Exp(g[0][hv*K+ki]), float64(T))
				for vi := range V {
					got := sFinal[hv][ki*V+vi]
					want := s0[hv][ki*V+vi] * factor
					if diff := math.Abs(got - want); diff > 1e-12 {
						t.Fatalf("hv=%d ki=%d vi=%d: got=%g want=%g diff=%.3e", hv, ki, vi, got, want, diff)
					}
					if ki == 1 && math.Abs(got) > 1e-9 {
						t.Fatalf("key-row 1 not annihilated: got=%g", got)
					}
					if ki == 0 && math.Abs(got) < 1e-6 {
						t.Fatalf("key-row 0 unexpectedly vanished: got=%g", got)
					}
				}
			}
		}
	})

	t.Run("gva_rectangular_and_initial_state", func(t *testing.T) {
		t.Parallel()
		const (
			T, H, HV, K, V = 5, 2, 4, 4, 5
			G              = HV / H
		)
		r := rand.New(rand.NewPCG(813, 814))
		q := make([][]float64, T)
		k := make([][]float64, T)
		v := make([][]float64, T)
		g := make([][]float64, T)
		beta := make([][]float64, T)
		for pos := range T {
			q[pos] = make([]float64, H*K)
			k[pos] = make([]float64, H*K)
			v[pos] = make([]float64, HV*V)
			g[pos] = make([]float64, HV*K)
			beta[pos] = make([]float64, HV)
			for i := range q[pos] {
				q[pos][i] = r.NormFloat64()
				k[pos][i] = r.NormFloat64()
			}
			for i := range v[pos] {
				v[pos][i] = r.NormFloat64()
			}
			for i := range g[pos] {
				g[pos][i] = -math.Exp(r.NormFloat64() * 0.5)
			}
			for i := range beta[pos] {
				beta[pos][i] = 1.0 / (1.0 + math.Exp(-r.NormFloat64()))
			}
		}
		s0 := make([][]float64, HV)
		for hv := range HV {
			s0[hv] = make([]float64, K*V)
			for i := range s0[hv] {
				s0[hv][i] = r.NormFloat64() * 0.3
			}
		}

		gotOut, gotS := kdaRecurrent(q, k, v, g, beta, H, HV, K, V, s0)

		// Independent reference matching kda_oracle.py:kda_recurrent.
		scale := 1.0 / math.Sqrt(float64(K))
		refS := make([][][]float64, HV)
		for hv := range HV {
			refS[hv] = make([][]float64, K)
			for ki := range K {
				refS[hv][ki] = make([]float64, V)
				for vi := range V {
					refS[hv][ki][vi] = s0[hv][ki*V+vi]
				}
			}
		}
		for pos := range T {
			for hv := range HV {
				qk := hv / G
				for ki := range K {
					dec := math.Exp(g[pos][hv*K+ki])
					for vi := range V {
						refS[hv][ki][vi] *= dec
					}
				}
				errVec := make([]float64, V)
				for vi := range V {
					var kv float64
					for ki := range K {
						kv += k[pos][qk*K+ki] * refS[hv][ki][vi]
					}
					errVec[vi] = v[pos][hv*V+vi] - kv
				}
				b := beta[pos][hv]
				for ki := range K {
					for vi := range V {
						refS[hv][ki][vi] += b * k[pos][qk*K+ki] * errVec[vi]
					}
				}
				for vi := range V {
					var oVal float64
					for ki := range K {
						oVal += (q[pos][qk*K+ki] * scale) * refS[hv][ki][vi]
					}
					if diff := math.Abs(gotOut[pos][hv*V+vi] - oVal); diff > 1e-13 {
						t.Fatalf("pos=%d hv=%d vi=%d: got=%g want=%g diff=%.3e", pos, hv, vi, gotOut[pos][hv*V+vi], oVal, diff)
					}
				}
			}
		}
		for hv := range HV {
			for ki := range K {
				for vi := range V {
					if diff := math.Abs(gotS[hv][ki*V+vi] - refS[hv][ki][vi]); diff > 1e-13 {
						t.Fatalf("finalS hv=%d ki=%d vi=%d: got=%g want=%g diff=%.3e", hv, ki, vi, gotS[hv][ki*V+vi], refS[hv][ki][vi], diff)
					}
				}
			}
		}
	})

	t.Run("lowerbound_gate_optional_terms", func(t *testing.T) {
		t.Parallel()
		raw := [][]float64{{0.5, -1.0, 2.0, 0.0}}
		got := kdaLowerboundGate(raw, nil, nil, 2, 2, -4.0)
		for i, v := range raw[0] {
			want := -4.0 / (1.0 + math.Exp(-v))
			if diff := math.Abs(got[0][i] - want); diff > 1e-14 {
				t.Fatalf("nil aLog/dtBias idx=%d: got=%g want=%g diff=%.3e", i, got[0][i], want, diff)
			}
		}
	})
}

// TestSyntheticBailingHybridVariants exercises every bailing_hybrid option
// that bailing_hybrid-tiny does not cover:
//   - tail MLA layers (num_hidden_layers=5, layer_group_size=3 -> KDA, KDA, MLA, MLA, MLA)
//   - decoupled KDA head_dim=6 != MLA qk_rope_head_dim=4
//   - short_conv_kernel_size=2 and kda_lower_bound=-2.5
//   - direct q_proj (q_lora_rank=null), rope_interleave=false (NeoX rotate_half),
//     and ungated MLA (gated_attention_proj_granularity_type="none")
//   - top_k=1 MoE routing (no top-k renormalization), no shared expert
//     (num_shared_experts=0), and non-zero expert_bias
//   - custom rms_norm_eps=1e-4
//
// All 5 positions' logits are verified against an independent reference.
func TestSyntheticBailingHybridVariants(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(815, 816))

	const (
		vocab       = 12
		hidden      = 12
		denseInter  = 16
		nLayers     = 5
		groupSize   = 3 // tailStart=(5/3)*3=3 -> layers 0,1 KDA; layers 2,3,4 MLA
		nHeads      = 2
		kdaHeadDim  = 6 // != qk_rope_head_dim=4
		kdaProj     = nHeads * kdaHeadDim
		convKernel  = 2
		lowerBound  = -2.5
		kvLoRARank  = 8
		qkNope      = 6
		qkRope      = 4
		qkHeadDim   = qkNope + qkRope
		vHeadDim    = 6
		nExp        = 4
		topK        = 1 // skips top-k renormalization
		moeInter    = 8
		firstKDense = 1
		routedScale = 1.75
		rmsEps      = 1e-4
		ropeTheta   = 50000.0
	)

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
	refSwiGLU := func(x []float64, gW, uW, dW []float32, inter int) []float64 {
		g := matVec(gW, inter, hidden, x)
		u := matVec(uW, inter, hidden, x)
		mid := make([]float64, inter)
		for i := range inter {
			mid[i] = (g[i] / (1.0 + math.Exp(-g[i]))) * u[i]
		}
		return matVec(dW, hidden, inter, mid)
	}

	embedW := randF32(rng, vocab*hidden, 0, 0.4)
	finalNormW := randF32(rng, hidden, 1.0, 0.2)
	lmHeadW := randF32(rng, vocab*hidden, 0, 0.35)

	type expW struct {
		g, u, d []float32
	}
	type layerW struct {
		isKDA   bool
		isMoE   bool
		inNorm  []float32
		postNrm []float32
		// KDA
		qW, kW, vW          []float32
		qConv, kConv, vConv []float32
		aLog, fW, dtBias    []float32
		bW, gW, oNorm, oW   []float32
		// MLA (direct q_proj, ungated)
		mlaQW, kvAW, kvANrm, kvBW, denseW []float32
		// Dense MLP
		mlpG, mlpU, mlpD []float32
		// MoE
		routerW, expBias []float32
		experts          []expW
	}

	lw := make([]layerW, nLayers)
	for l := range nLayers {
		w := layerW{
			isKDA:   l < 2,
			isMoE:   l >= firstKDense,
			inNorm:  randF32(rng, hidden, 1.0, 0.2),
			postNrm: randF32(rng, hidden, 1.0, 0.2),
		}
		if w.isKDA {
			w.qW = randF32(rng, kdaProj*hidden, 0, 0.3)
			w.kW = randF32(rng, kdaProj*hidden, 0, 0.3)
			w.vW = randF32(rng, kdaProj*hidden, 0, 0.3)
			w.qConv = randF32(rng, kdaProj*convKernel, 0, 0.35)
			w.kConv = randF32(rng, kdaProj*convKernel, 0, 0.35)
			w.vConv = randF32(rng, kdaProj*convKernel, 0, 0.35)
			w.aLog = randF32(rng, nHeads, 0.5, 0.4)
			w.fW = randF32(rng, kdaProj*hidden, 0, 0.3)
			w.dtBias = randF32(rng, kdaProj, 0, 0.3)
			w.bW = randF32(rng, nHeads*hidden, 0, 0.3)
			w.gW = randF32(rng, kdaProj*hidden, 0, 0.3)
			w.oNorm = randF32(rng, kdaHeadDim, 1.0, 0.2)
			w.oW = randF32(rng, hidden*kdaProj, 0, 0.3)
		} else {
			w.mlaQW = randF32(rng, nHeads*qkHeadDim*hidden, 0, 0.3)
			w.kvAW = randF32(rng, (kvLoRARank+qkRope)*hidden, 0, 0.3)
			w.kvANrm = randF32(rng, kvLoRARank, 1.0, 0.2)
			w.kvBW = randF32(rng, nHeads*(qkNope+vHeadDim)*kvLoRARank, 0, 0.3)
			w.denseW = randF32(rng, hidden*nHeads*vHeadDim, 0, 0.3)
		}
		if w.isMoE {
			w.routerW = randF32(rng, nExp*hidden, 0, 0.4)
			w.expBias = randF32(rng, nExp, 0, 0.5)
			w.experts = make([]expW, nExp)
			for e := range nExp {
				w.experts[e] = expW{
					g: randF32(rng, moeInter*hidden, 0, 0.3),
					u: randF32(rng, moeInter*hidden, 0, 0.3),
					d: randF32(rng, hidden*moeInter, 0, 0.3),
				}
			}
		} else {
			w.mlpG = randF32(rng, denseInter*hidden, 0, 0.3)
			w.mlpU = randF32(rng, denseInter*hidden, 0, 0.3)
			w.mlpD = randF32(rng, hidden*denseInter, 0, 0.3)
		}
		lw[l] = w
	}

	cfgJSON := fmt.Sprintf(`{
		"model_type": "bailing_hybrid",
		"vocab_size": %d, "hidden_size": %d, "intermediate_size": %d,
		"num_hidden_layers": %d, "num_attention_heads": %d, "num_key_value_heads": %d,
		"layer_group_size": %d,
		"q_lora_rank": null, "kv_lora_rank": %d,
		"qk_nope_head_dim": %d, "qk_rope_head_dim": %d, "v_head_dim": %d,
		"head_dim": %d, "short_conv_kernel_size": %d, "kda_lower_bound": %g,
		"no_kda_lora": true, "kda_safe_gate": true,
		"gated_attention_proj_granularity_type": "none",
		"rope_theta": %g, "rope_interleave": false,
		"rms_norm_eps": %g, "tie_word_embeddings": false,
		"num_experts": %d, "num_experts_per_tok": %d, "moe_intermediate_size": %d,
		"num_shared_experts": 0, "first_k_dense_replace": %d,
		"n_group": 1, "topk_group": 1, "routed_scaling_factor": %g
	}`, vocab, hidden, denseInter, nLayers, nHeads, nHeads, groupSize,
		kvLoRARank, qkNope, qkRope, vHeadDim,
		kdaHeadDim, convKernel, lowerBound,
		ropeTheta, rmsEps,
		nExp, topK, moeInter, firstKDense, routedScale)

	ts := []c6SynthTensor{
		{"model.word_embeddings.weight", []int{vocab, hidden}, embedW},
		{"model.norm.weight", []int{hidden}, finalNormW},
		{"lm_head.weight", []int{vocab, hidden}, lmHeadW},
	}
	for l, w := range lw {
		pfx := fmt.Sprintf("model.layers.%d.", l)
		ts = append(ts,
			c6SynthTensor{pfx + "input_layernorm.weight", []int{hidden}, w.inNorm},
			c6SynthTensor{pfx + "post_attention_layernorm.weight", []int{hidden}, w.postNrm},
		)
		if w.isKDA {
			ap := pfx + "attention."
			ts = append(ts,
				c6SynthTensor{ap + "q_proj.weight", []int{kdaProj, hidden}, w.qW},
				c6SynthTensor{ap + "k_proj.weight", []int{kdaProj, hidden}, w.kW},
				c6SynthTensor{ap + "v_proj.weight", []int{kdaProj, hidden}, w.vW},
				c6SynthTensor{ap + "q_conv1d.weight", []int{kdaProj, 1, convKernel}, w.qConv},
				c6SynthTensor{ap + "k_conv1d.weight", []int{kdaProj, 1, convKernel}, w.kConv},
				c6SynthTensor{ap + "v_conv1d.weight", []int{kdaProj, 1, convKernel}, w.vConv},
				c6SynthTensor{ap + "A_log", []int{nHeads}, w.aLog},
				c6SynthTensor{ap + "f_proj.weight", []int{kdaProj, hidden}, w.fW},
				c6SynthTensor{ap + "dt_bias", []int{kdaProj}, w.dtBias},
				c6SynthTensor{ap + "b_proj.weight", []int{nHeads, hidden}, w.bW},
				c6SynthTensor{ap + "g_proj.weight", []int{kdaProj, hidden}, w.gW},
				c6SynthTensor{ap + "o_norm.weight", []int{kdaHeadDim}, w.oNorm},
				c6SynthTensor{ap + "o_proj.weight", []int{hidden, kdaProj}, w.oW},
			)
		} else {
			ap := pfx + "attention."
			ts = append(ts,
				c6SynthTensor{ap + "q_proj.weight", []int{nHeads * qkHeadDim, hidden}, w.mlaQW},
				c6SynthTensor{ap + "kv_a_proj_with_mqa.weight", []int{kvLoRARank + qkRope, hidden}, w.kvAW},
				c6SynthTensor{ap + "kv_a_layernorm.weight", []int{kvLoRARank}, w.kvANrm},
				c6SynthTensor{ap + "kv_b_proj.weight", []int{nHeads * (qkNope + vHeadDim), kvLoRARank}, w.kvBW},
				c6SynthTensor{ap + "dense.weight", []int{hidden, nHeads * vHeadDim}, w.denseW},
			)
		}
		if w.isMoE {
			ts = append(ts,
				c6SynthTensor{pfx + "mlp.gate.weight", []int{nExp, hidden}, w.routerW},
				c6SynthTensor{pfx + "mlp.gate.expert_bias", []int{nExp}, w.expBias},
			)
			for e, exp := range w.experts {
				ep := fmt.Sprintf("%smlp.experts.%d.", pfx, e)
				ts = append(ts,
					c6SynthTensor{ep + "gate_proj.weight", []int{moeInter, hidden}, exp.g},
					c6SynthTensor{ep + "up_proj.weight", []int{moeInter, hidden}, exp.u},
					c6SynthTensor{ep + "down_proj.weight", []int{hidden, moeInter}, exp.d},
				)
			}
		} else {
			ts = append(ts,
				c6SynthTensor{pfx + "mlp.gate_proj.weight", []int{denseInter, hidden}, w.mlpG},
				c6SynthTensor{pfx + "mlp.up_proj.weight", []int{denseInter, hidden}, w.mlpU},
				c6SynthTensor{pfx + "mlp.down_proj.weight", []int{hidden, denseInter}, w.mlpD},
			)
		}
	}

	dir := t.TempDir()
	writeC6SynthCheckpoint(t, dir, cfgJSON, ts)
	m, err := Load(dir)
	if err != nil {
		t.Fatalf("Load(bailing_hybrid synthetic): %v", err)
	}
	defer m.Close()

	prompt := []int{2, 9, 0, 11, 5}
	gotAll, err := m.AllLogits(prompt)
	if err != nil {
		t.Fatalf("AllLogits: %v", err)
	}

	// Independent reference calculation.
	seqLen := len(prompt)
	x := make([][]float64, seqLen)
	for p, id := range prompt {
		x[p] = f64(embedW[id*hidden : (id+1)*hidden])
	}
	invFreq := make([]float64, qkRope/2)
	for i := range qkRope / 2 {
		invFreq[i] = 1.0 / math.Pow(ropeTheta, float64(2*i)/float64(qkRope))
	}
	rotNeoX := func(v []float64, pos int) []float64 {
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
	refConvSiLU := func(seq [][]float64, convW []float32) [][]float64 {
		out := make([][]float64, seqLen)
		for p := range seqLen {
			row := make([]float64, kdaProj)
			for c := range kdaProj {
				var sum float64
				for k := range convKernel {
					src := p + k - (convKernel - 1)
					if src >= 0 {
						sum += seq[src][c] * float64(convW[c*convKernel+k])
					}
				}
				row[c] = sum / (1.0 + math.Exp(-sum))
			}
			out[p] = row
		}
		return out
	}
	refL2 := func(v []float64) []float64 {
		var sq float64
		for _, val := range v {
			sq += val * val
		}
		inv := 1.0 / math.Sqrt(sq+1e-6)
		out := make([]float64, len(v))
		for i, val := range v {
			out[i] = val * inv
		}
		return out
	}

	for _, w := range lw {
		h := make([][]float64, seqLen)
		for p := range seqLen {
			h[p] = refRMS(x[p], f64(w.inNorm), rmsEps)
		}

		opOut := make([][]float64, seqLen)
		if w.isKDA {
			qRaw := make([][]float64, seqLen)
			kRaw := make([][]float64, seqLen)
			vRaw := make([][]float64, seqLen)
			for p := range seqLen {
				qRaw[p] = matVec(w.qW, kdaProj, hidden, h[p])
				kRaw[p] = matVec(w.kW, kdaProj, hidden, h[p])
				vRaw[p] = matVec(w.vW, kdaProj, hidden, h[p])
			}
			qSeq := refConvSiLU(qRaw, w.qConv)
			kSeq := refConvSiLU(kRaw, w.kConv)
			vSeq := refConvSiLU(vRaw, w.vConv)

			scale := 1.0 / math.Sqrt(float64(kdaHeadDim))
			S := make([][][]float64, nHeads)
			for hd := range nHeads {
				S[hd] = make([][]float64, kdaHeadDim)
				for ki := range kdaHeadDim {
					S[hd][ki] = make([]float64, kdaHeadDim)
				}
			}
			for p := range seqLen {
				fVec := matVec(w.fW, kdaProj, hidden, h[p])
				bVec := matVec(w.bW, nHeads, hidden, h[p])
				gVec := matVec(w.gW, kdaProj, hidden, h[p])
				oFlat := make([]float64, kdaProj)
				for hd := range nHeads {
					lo := hd * kdaHeadDim
					qh := refL2(qSeq[p][lo : lo+kdaHeadDim])
					kh := refL2(kSeq[p][lo : lo+kdaHeadDim])
					vh := vSeq[p][lo : lo+kdaHeadDim]
					b := 1.0 / (1.0 + math.Exp(-bVec[hd]))
					expA := math.Exp(float64(w.aLog[hd]))
					for ki := range kdaHeadDim {
						raw := expA * (fVec[lo+ki] + float64(w.dtBias[lo+ki]))
						dec := math.Exp(lowerBound / (1.0 + math.Exp(-raw)))
						for vi := range kdaHeadDim {
							S[hd][ki][vi] *= dec
						}
					}
					errV := make([]float64, kdaHeadDim)
					for vi := range kdaHeadDim {
						var kv float64
						for ki := range kdaHeadDim {
							kv += kh[ki] * S[hd][ki][vi]
						}
						errV[vi] = vh[vi] - kv
					}
					for ki := range kdaHeadDim {
						for vi := range kdaHeadDim {
							S[hd][ki][vi] += b * kh[ki] * errV[vi]
						}
					}
					oh := make([]float64, kdaHeadDim)
					for vi := range kdaHeadDim {
						var acc float64
						for ki := range kdaHeadDim {
							acc += (qh[ki] * scale) * S[hd][ki][vi]
						}
						oh[vi] = acc
					}
					normed := refRMS(oh, f64(w.oNorm), rmsEps)
					for d := range kdaHeadDim {
						oFlat[lo+d] = normed[d] / (1.0 + math.Exp(-gVec[lo+d]))
					}
				}
				opOut[p] = matVec(w.oW, hidden, kdaProj, oFlat)
			}
		} else {
			qs := make([][][]float64, seqLen)
			ks := make([][][]float64, seqLen)
			vs := make([][][]float64, seqLen)
			for p := range seqLen {
				qAll := matVec(w.mlaQW, nHeads*qkHeadDim, hidden, h[p])
				kvA := matVec(w.kvAW, kvLoRARank+qkRope, hidden, h[p])
				kvLat := refRMS(kvA[:kvLoRARank], f64(w.kvANrm), 1e-6)
				kRot := rotNeoX(kvA[kvLoRARank:], p)
				kvB := matVec(w.kvBW, nHeads*(qkNope+vHeadDim), kvLoRARank, kvLat)
				qs[p] = make([][]float64, nHeads)
				ks[p] = make([][]float64, nHeads)
				vs[p] = make([][]float64, nHeads)
				for hd := range nHeads {
					qSlice := qAll[hd*qkHeadDim : (hd+1)*qkHeadDim]
					qRot := rotNeoX(qSlice[qkNope:], p)
					qs[p][hd] = append(append([]float64(nil), qSlice[:qkNope]...), qRot...)
					kvSlice := kvB[hd*(qkNope+vHeadDim) : (hd+1)*(qkNope+vHeadDim)]
					ks[p][hd] = append(append([]float64(nil), kvSlice[:qkNope]...), kRot...)
					vs[p][hd] = append([]float64(nil), kvSlice[qkNope:]...)
				}
			}
			scale := 1.0 / math.Sqrt(float64(qkHeadDim))
			for p := range seqLen {
				cat := make([]float64, nHeads*vHeadDim)
				for hd := range nHeads {
					scores := make([]float64, p+1)
					mVal := math.Inf(-1)
					for k := range p + 1 {
						var s float64
						for d := range qkHeadDim {
							s += qs[p][hd][d] * ks[k][hd][d]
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
						for d := range vHeadDim {
							cat[hd*vHeadDim+d] += wt * vs[k][hd][d]
						}
					}
				}
				opOut[p] = matVec(w.denseW, hidden, nHeads*vHeadDim, cat)
			}
		}

		for p := range seqLen {
			for d := range hidden {
				x[p][d] += opOut[p][d]
			}
		}
		for p := range seqLen {
			mh := refRMS(x[p], f64(w.postNrm), rmsEps)
			var delta []float64
			if w.isMoE {
				rLogits := matVec(w.routerW, nExp, hidden, mh)
				bestE := 0
				bestSel := math.Inf(-1)
				scores := make([]float64, nExp)
				for e := range nExp {
					scores[e] = 1.0 / (1.0 + math.Exp(-rLogits[e]))
					sel := scores[e] + float64(w.expBias[e])
					if sel > bestSel {
						bestSel = sel
						bestE = e
					}
				}
				// top_k == 1: no renormalization, weight = score * routedScale.
				wt := scores[bestE] * routedScale
				eOut := refSwiGLU(mh, w.experts[bestE].g, w.experts[bestE].u, w.experts[bestE].d, moeInter)
				delta = make([]float64, hidden)
				for d := range hidden {
					delta[d] = eOut[d] * wt
				}
			} else {
				delta = refSwiGLU(mh, w.mlpG, w.mlpU, w.mlpD, denseInter)
			}
			for d := range hidden {
				x[p][d] += delta[d]
			}
		}
	}

	for p := range seqLen {
		want := matVec(lmHeadW, vocab, hidden, refRMS(x[p], f64(finalNormW), rmsEps))
		if d := maxAbsDiff(gotAll[p], want); d > 1e-12 {
			t.Fatalf("pos %d logits max_abs_diff = %.3e > 1e-12\n got: %v\nwant: %v", p, d, gotAll[p], want)
		}
	}
}
