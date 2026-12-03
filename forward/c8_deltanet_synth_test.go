package forward

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

// TestSyntheticQwen3NextOptions exercises Qwen3-Next paths not covered by
// qwen3next-tiny:
//   - explicit layer_types: [full_attention, linear_attention, linear_attention]
//   - mixed dense + MoE via decoder_sparse_step=2 and mlp_only_layers=[0]
//     (layer 0 dense, layer 1 MoE, layer 2 dense)
//   - norm_topk_prob=false and 3D stacked expert tensors (gate_up_proj/down_proj)
//   - attention_bias=true including fused interleaved q_proj.bias ([2*qDim])
//   - partial_rotary_factor=0.5 (instead of 0.25)
//   - linear_conv_kernel_dim=5 with 6-token prompt, linear_key_head_dim=6 !=
//     linear_value_head_dim=4, and GVA ratio 3 (num_k_heads=1, num_v_heads=3)
//   - non-zero add-one RMSNorm weights (distinguishing (1+w) from w on norms
//     and plain w on linear_attn.norm)
//
// All 6 positions' logits are verified against an independent reference written
// directly from HF modeling_qwen3_next.py, and zeroing q_proj.bias's gate half
// is confirmed to move logits visibly.
func TestSyntheticQwen3NextOptions(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(8801, 8802))

	const (
		vocab       = 12
		hidden      = 8
		inter       = 10
		nLayers     = 3
		nHeads      = 2
		nKV         = 1
		headDim     = 8 // nHeads*headDim = 16 != hidden
		rotaryDim   = 4 // partial_rotary_factor = 0.5
		nKHeads     = 1
		nVHeads     = 3
		headKDim    = 6
		headVDim    = 4
		keyDim      = nKHeads * headKDim
		valueDim    = nVHeads * headVDim
		convDim     = 2*keyDim + valueDim
		convKernel  = 5
		nExp        = 3
		topK        = 2
		moeInter    = 6
		sharedInter = 8
		rmsEps      = 1e-5
		ropeTheta   = 500000.0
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
	refRMSAddOne := func(x, w []float64, eps float64) []float64 {
		var sq float64
		for _, v := range x {
			sq += v * v
		}
		inv := 1.0 / math.Sqrt(sq/float64(len(x))+eps)
		y := make([]float64, len(x))
		for i := range x {
			y[i] = x[i] * inv * (1.0 + w[i])
		}
		return y
	}
	refRMSPlain := func(x, w []float64, eps float64) []float64 {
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
	refMLP := func(x []float64, gw, uw, dw []float32, wInter int) []float64 {
		g := matVec(gw, nil, wInter, hidden, x)
		u := matVec(uw, nil, wInter, hidden, x)
		mid := make([]float64, wInter)
		for i := range wInter {
			mid[i] = refSiLU(g[i]) * u[i]
		}
		return matVec(dw, nil, hidden, wInter, mid)
	}

	embedW := randF32(rng, vocab*hidden, 0, 0.5)
	finalNormW := randF32(rng, hidden, 0.15, 0.2)
	lmHeadW := randF32(rng, vocab*hidden, 0, 0.4)

	type synthLayer struct {
		isDelta bool
		isMoE   bool
		inNorm  []float32
		postN   []float32
		// full attention
		qW, qB, kW, kB, vW, vB, oW, oB []float32
		qNorm, kNorm                   []float32
		// deltanet
		qkvzW, baW, convW, dtB, aLog, dnNorm, dnOutW []float32
		// dense mlp
		gW, uW, dW []float32
		// moe (3D stacked)
		routerW, expGU, expD      []float32
		shGW, shUW, shDW, shGateW []float32
	}

	layers := make([]synthLayer, nLayers)
	for l := range nLayers {
		sl := synthLayer{
			isDelta: l != 0,
			isMoE:   l == 1, // decoder_sparse_step=2 -> only layer 1 (index 1, (1+1)%2==0)
			inNorm:  randF32(rng, hidden, 0.1, 0.2),
			postN:   randF32(rng, hidden, -0.1, 0.2),
		}
		if sl.isDelta {
			sl.qkvzW = randF32(rng, (2*keyDim+2*valueDim)*hidden, 0, 0.3)
			sl.baW = randF32(rng, 2*nVHeads*hidden, 0, 0.3)
			sl.convW = randF32(rng, convDim*convKernel, 0, 0.35)
			sl.dtB = randF32(rng, nVHeads, 0.2, 0.3)
			sl.aLog = randF32(rng, nVHeads, 0.0, 0.5)
			sl.dnNorm = randF32(rng, headVDim, 1.0, 0.2)
			sl.dnOutW = randF32(rng, hidden*valueDim, 0, 0.3)
		} else {
			sl.qW = randF32(rng, 2*nHeads*headDim*hidden, 0, 0.3)
			sl.qB = randF32(rng, 2*nHeads*headDim, 0, 0.4)
			sl.kW = randF32(rng, nKV*headDim*hidden, 0, 0.3)
			sl.kB = randF32(rng, nKV*headDim, 0, 0.3)
			sl.vW = randF32(rng, nKV*headDim*hidden, 0, 0.3)
			sl.vB = randF32(rng, nKV*headDim, 0, 0.3)
			sl.oW = randF32(rng, hidden*nHeads*headDim, 0, 0.3)
			sl.oB = randF32(rng, hidden, 0, 0.3)
			sl.qNorm = randF32(rng, headDim, 0.2, 0.2)
			sl.kNorm = randF32(rng, headDim, -0.15, 0.2)
		}
		if sl.isMoE {
			sl.routerW = randF32(rng, nExp*hidden, 0, 0.4)
			sl.expGU = randF32(rng, nExp*2*moeInter*hidden, 0, 0.3)
			sl.expD = randF32(rng, nExp*hidden*moeInter, 0, 0.3)
			sl.shGW = randF32(rng, sharedInter*hidden, 0, 0.3)
			sl.shUW = randF32(rng, sharedInter*hidden, 0, 0.3)
			sl.shDW = randF32(rng, hidden*sharedInter, 0, 0.3)
			sl.shGateW = randF32(rng, hidden, 0, 1.5)
		} else {
			sl.gW = randF32(rng, inter*hidden, 0, 0.3)
			sl.uW = randF32(rng, inter*hidden, 0, 0.3)
			sl.dW = randF32(rng, hidden*inter, 0, 0.3)
		}
		layers[l] = sl
	}

	build := func(zeroQGateBias bool) string {
		dir := t.TempDir()
		cfgJSON := fmt.Sprintf(`{
			"model_type": "qwen3_next",
			"vocab_size": %d, "hidden_size": %d, "intermediate_size": %d,
			"num_hidden_layers": %d, "num_attention_heads": %d, "num_key_value_heads": %d,
			"head_dim": %d, "max_position_embeddings": 64,
			"rms_norm_eps": %g, "attention_bias": true, "tie_word_embeddings": false,
			"partial_rotary_factor": 0.5, "rope_theta": %g,
			"layer_types": ["full_attention", "linear_attention", "linear_attention"],
			"linear_conv_kernel_dim": %d, "linear_key_head_dim": %d, "linear_value_head_dim": %d,
			"linear_num_key_heads": %d, "linear_num_value_heads": %d,
			"num_experts": %d, "num_experts_per_tok": %d,
			"moe_intermediate_size": %d, "shared_expert_intermediate_size": %d,
			"decoder_sparse_step": 2, "mlp_only_layers": [0], "norm_topk_prob": false
		}`, vocab, hidden, inter, nLayers, nHeads, nKV, headDim, rmsEps, ropeTheta,
			convKernel, headKDim, headVDim, nKHeads, nVHeads, nExp, topK, moeInter, sharedInter)

		ts := []c6SynthTensor{
			{"model.embed_tokens.weight", []int{vocab, hidden}, embedW},
			{"model.norm.weight", []int{hidden}, finalNormW},
			{"lm_head.weight", []int{vocab, hidden}, lmHeadW},
		}
		for l, sl := range layers {
			pfx := fmt.Sprintf("model.layers.%d.", l)
			ts = append(ts,
				c6SynthTensor{pfx + "input_layernorm.weight", []int{hidden}, sl.inNorm},
				c6SynthTensor{pfx + "post_attention_layernorm.weight", []int{hidden}, sl.postN},
			)
			if sl.isDelta {
				ts = append(ts,
					c6SynthTensor{pfx + "linear_attn.in_proj_qkvz.weight", []int{2*keyDim + 2*valueDim, hidden}, sl.qkvzW},
					c6SynthTensor{pfx + "linear_attn.in_proj_ba.weight", []int{2 * nVHeads, hidden}, sl.baW},
					c6SynthTensor{pfx + "linear_attn.conv1d.weight", []int{convDim, 1, convKernel}, sl.convW},
					c6SynthTensor{pfx + "linear_attn.dt_bias", []int{nVHeads}, sl.dtB},
					c6SynthTensor{pfx + "linear_attn.A_log", []int{nVHeads}, sl.aLog},
					c6SynthTensor{pfx + "linear_attn.norm.weight", []int{headVDim}, sl.dnNorm},
					c6SynthTensor{pfx + "linear_attn.out_proj.weight", []int{hidden, valueDim}, sl.dnOutW},
				)
			} else {
				qb := append([]float32(nil), sl.qB...)
				if zeroQGateBias {
					for hd := range nHeads {
						for d := range headDim {
							qb[(2*hd+1)*headDim+d] = 0
						}
					}
				}
				ts = append(ts,
					c6SynthTensor{pfx + "self_attn.q_proj.weight", []int{2 * nHeads * headDim, hidden}, sl.qW},
					c6SynthTensor{pfx + "self_attn.q_proj.bias", []int{2 * nHeads * headDim}, qb},
					c6SynthTensor{pfx + "self_attn.k_proj.weight", []int{nKV * headDim, hidden}, sl.kW},
					c6SynthTensor{pfx + "self_attn.k_proj.bias", []int{nKV * headDim}, sl.kB},
					c6SynthTensor{pfx + "self_attn.v_proj.weight", []int{nKV * headDim, hidden}, sl.vW},
					c6SynthTensor{pfx + "self_attn.v_proj.bias", []int{nKV * headDim}, sl.vB},
					c6SynthTensor{pfx + "self_attn.o_proj.weight", []int{hidden, nHeads * headDim}, sl.oW},
					c6SynthTensor{pfx + "self_attn.o_proj.bias", []int{hidden}, sl.oB},
					c6SynthTensor{pfx + "self_attn.q_norm.weight", []int{headDim}, sl.qNorm},
					c6SynthTensor{pfx + "self_attn.k_norm.weight", []int{headDim}, sl.kNorm},
				)
			}
			if sl.isMoE {
				ts = append(ts,
					c6SynthTensor{pfx + "mlp.gate.weight", []int{nExp, hidden}, sl.routerW},
					c6SynthTensor{pfx + "mlp.experts.gate_up_proj", []int{nExp, 2 * moeInter, hidden}, sl.expGU},
					c6SynthTensor{pfx + "mlp.experts.down_proj", []int{nExp, hidden, moeInter}, sl.expD},
					c6SynthTensor{pfx + "mlp.shared_expert.gate_proj.weight", []int{sharedInter, hidden}, sl.shGW},
					c6SynthTensor{pfx + "mlp.shared_expert.up_proj.weight", []int{sharedInter, hidden}, sl.shUW},
					c6SynthTensor{pfx + "mlp.shared_expert.down_proj.weight", []int{hidden, sharedInter}, sl.shDW},
					c6SynthTensor{pfx + "mlp.shared_expert_gate.weight", []int{1, hidden}, sl.shGateW},
				)
			} else {
				ts = append(ts,
					c6SynthTensor{pfx + "mlp.gate_proj.weight", []int{inter, hidden}, sl.gW},
					c6SynthTensor{pfx + "mlp.up_proj.weight", []int{inter, hidden}, sl.uW},
					c6SynthTensor{pfx + "mlp.down_proj.weight", []int{hidden, inter}, sl.dW},
				)
			}
		}
		writeC6SynthCheckpoint(t, dir, cfgJSON, ts)
		return dir
	}

	prompt := []int{0, 5, 11, 3, 8, 2}
	m, err := Load(build(false))
	if err != nil {
		t.Fatalf("Load(qwen3_next synth): %v", err)
	}
	defer m.Close()

	gotAll, err := m.AllLogits(prompt)
	if err != nil {
		t.Fatalf("AllLogits: %v", err)
	}

	// Independent reference directly from HF modeling_qwen3_next.py.
	seqLen := len(prompt)
	x := make([][]float64, seqLen)
	for p, id := range prompt {
		x[p] = f64(embedW[id*hidden : (id+1)*hidden])
	}
	invFreq := make([]float64, rotaryDim/2)
	for i := range rotaryDim / 2 {
		invFreq[i] = 1.0 / math.Pow(ropeTheta, float64(2*i)/float64(rotaryDim))
	}
	rotPartial := func(v []float64, pos int) []float64 {
		out := append([]float64(nil), v...)
		half := rotaryDim / 2
		for i := range half {
			ang := float64(pos) * invFreq[i]
			c, s := math.Cos(ang), math.Sin(ang)
			out[i] = v[i]*c - v[i+half]*s
			out[i+half] = v[i+half]*c + v[i]*s
		}
		return out
	}

	for _, sl := range layers {
		h := make([][]float64, seqLen)
		for p := range seqLen {
			h[p] = refRMSAddOne(x[p], f64(sl.inNorm), rmsEps)
		}

		opOut := make([][]float64, seqLen)
		if !sl.isDelta {
			qs := make([][][]float64, seqLen)
			gates := make([][]float64, seqLen)
			ks := make([][][]float64, seqLen)
			vs := make([][][]float64, seqLen)
			for p := range seqLen {
				qg := matVec(sl.qW, sl.qB, 2*nHeads*headDim, hidden, h[p])
				kf := matVec(sl.kW, sl.kB, nKV*headDim, hidden, h[p])
				vf := matVec(sl.vW, sl.vB, nKV*headDim, hidden, h[p])
				qs[p] = make([][]float64, nHeads)
				gates[p] = make([]float64, nHeads*headDim)
				for hd := range nHeads {
					qRaw := qg[2*hd*headDim : (2*hd+1)*headDim]
					copy(gates[p][hd*headDim:(hd+1)*headDim], qg[(2*hd+1)*headDim:(2*hd+2)*headDim])
					qs[p][hd] = rotPartial(refRMSAddOne(qRaw, f64(sl.qNorm), rmsEps), p)
				}
				ks[p] = make([][]float64, nKV)
				vs[p] = make([][]float64, nKV)
				for hd := range nKV {
					ks[p][hd] = rotPartial(refRMSAddOne(kf[hd*headDim:(hd+1)*headDim], f64(sl.kNorm), rmsEps), p)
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
				for i := range cat {
					cat[i] *= refSigmoid(gates[p][i])
				}
				opOut[p] = matVec(sl.oW, sl.oB, hidden, nHeads*headDim, cat)
			}
		} else {
			// Qwen3NextGatedDeltaNet reference
			qkv := make([][]float64, seqLen)
			zs := make([][]float64, seqLen)
			bs := make([][]float64, seqLen)
			as := make([][]float64, seqLen)
			vPerK := nVHeads / nKHeads
			vBlock := vPerK * headVDim
			qkvzStride := 2*headKDim + 2*vBlock
			for p := range seqLen {
				rawQKVZ := matVec(sl.qkvzW, nil, 2*keyDim+2*valueDim, hidden, h[p])
				rawBA := matVec(sl.baW, nil, 2*nVHeads, hidden, h[p])
				rowQKV := make([]float64, convDim)
				rowZ := make([]float64, valueDim)
				rowB := make([]float64, nVHeads)
				rowA := make([]float64, nVHeads)
				for g := range nKHeads {
					base := g * qkvzStride
					copy(rowQKV[g*headKDim:(g+1)*headKDim], rawQKVZ[base:base+headKDim])
					copy(rowQKV[keyDim+g*headKDim:keyDim+(g+1)*headKDim], rawQKVZ[base+headKDim:base+2*headKDim])
					copy(rowQKV[2*keyDim+g*vBlock:2*keyDim+(g+1)*vBlock], rawQKVZ[base+2*headKDim:base+2*headKDim+vBlock])
					copy(rowZ[g*vBlock:(g+1)*vBlock], rawQKVZ[base+2*headKDim+vBlock:base+2*headKDim+2*vBlock])
					baBase := g * 2 * vPerK
					copy(rowB[g*vPerK:(g+1)*vPerK], rawBA[baBase:baBase+vPerK])
					copy(rowA[g*vPerK:(g+1)*vPerK], rawBA[baBase+vPerK:baBase+2*vPerK])
				}
				qkv[p], zs[p], bs[p], as[p] = rowQKV, rowZ, rowB, rowA
			}
			// Causal conv1d + SiLU
			convOut := make([][]float64, seqLen)
			for p := range seqLen {
				row := make([]float64, convDim)
				for c := range convDim {
					var acc float64
					for k := range convKernel {
						src := p + k - (convKernel - 1)
						if src >= 0 {
							acc += qkv[src][c] * float64(sl.convW[c*convKernel+k])
						}
					}
					row[c] = refSiLU(acc)
				}
				convOut[p] = row
			}
			// Sequential delta rule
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
					bt := refSigmoid(bs[p][vh])
					gt := -math.Exp(float64(sl.aLog[vh])) * refSoftplus(as[p][vh]+float64(sl.dtB[vh]))
					dec := math.Exp(gt)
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
			// Gated RMSNorm (plain weight) + out_proj
			for p := range seqLen {
				for vh := range nVHeads {
					lo := vh * headVDim
					normed := refRMSPlain(core[p][lo:lo+headVDim], f64(sl.dnNorm), rmsEps)
					for d := range headVDim {
						core[p][lo+d] = normed[d] * refSiLU(zs[p][lo+d])
					}
				}
				opOut[p] = matVec(sl.dnOutW, nil, hidden, valueDim, core[p])
			}
		}

		for p := range seqLen {
			for d := range hidden {
				x[p][d] += opOut[p][d]
			}
		}

		for p := range seqLen {
			mh := refRMSAddOne(x[p], f64(sl.postN), rmsEps)
			var ffnOut []float64
			if !sl.isMoE {
				ffnOut = refMLP(mh, sl.gW, sl.uW, sl.dW, inter)
			} else {
				// Softmax top-k with norm_topk_prob=false + sigmoid-gated shared expert
				rl := matVec(sl.routerW, nil, nExp, hidden, mh)
				mVal := rl[0]
				for _, v := range rl[1:] {
					mVal = max(mVal, v)
				}
				var sum float64
				probs := make([]float64, nExp)
				for e, v := range rl {
					probs[e] = math.Exp(v - mVal)
					sum += probs[e]
				}
				for e := range probs {
					probs[e] /= sum
				}
				chosen := make([]bool, nExp)
				ffnOut = make([]float64, hidden)
				for range topK {
					best := -1
					for e := range nExp {
						if !chosen[e] && (best < 0 || probs[e] > probs[best]) {
							best = e
						}
					}
					chosen[best] = true
					guOff := best * 2 * moeInter * hidden
					gSlice := sl.expGU[guOff : guOff+moeInter*hidden]
					uSlice := sl.expGU[guOff+moeInter*hidden : guOff+2*moeInter*hidden]
					dSlice := sl.expD[best*hidden*moeInter : (best+1)*hidden*moeInter]
					eo := refMLP(mh, gSlice, uSlice, dSlice, moeInter)
					for d := range hidden {
						ffnOut[d] += probs[best] * eo[d]
					}
				}
				sh := refMLP(mh, sl.shGW, sl.shUW, sl.shDW, sharedInter)
				sg := refSigmoid(matVec(sl.shGateW, nil, 1, hidden, mh)[0])
				for d := range hidden {
					ffnOut[d] += sg * sh[d]
				}
			}
			for d := range hidden {
				x[p][d] += ffnOut[d]
			}
		}
	}

	for p := range seqLen {
		want := matVec(lmHeadW, nil, vocab, hidden, refRMSAddOne(x[p], f64(finalNormW), rmsEps))
		if d := maxAbsDiff(gotAll[p], want); d > 1e-12 {
			t.Fatalf("pos %d logits max_abs_diff = %.3e > 1e-12\n got: %v\nwant: %v", p, d, gotAll[p], want)
		}
	}

	// Verify the gate half of q_proj.bias visibly changes the logits.
	mz, err := Load(build(true))
	if err != nil {
		t.Fatalf("Load(zero q_proj gate bias): %v", err)
	}
	defer mz.Close()
	lz, err := mz.LastLogits(prompt)
	if err != nil {
		t.Fatalf("LastLogits(zero q_proj gate bias): %v", err)
	}
	if d := maxAbsDiff(gotAll[seqLen-1], lz); d < 1e-3 {
		t.Errorf("zeroing q_proj gate bias changed logits by only %.3e (< 1e-3)", d)
	}
}

// TestSyntheticQwen35WrapperMRoPEAndBias verifies qwen3_5 multimodal wrapper
// unwrapping (model_type="qwen3_5" with text_config + model.language_model.*
// tensor prefix), full_attention_interval=2, attention_bias=true, non-zero
// add-one RMSNorm weights, and 3-stream interleaved M-RoPE with distinct
// (T, H, W) positions against an independent reference from HF modeling_qwen3_5.py.
func TestSyntheticQwen35WrapperMRoPEAndBias(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(8803, 8804))

	const (
		vocab      = 10
		hidden     = 8
		inter      = 12
		nLayers    = 2 // full_attention_interval=2 -> [linear_attention, full_attention]
		nHeads     = 2
		nKV        = 1
		headDim    = 16
		rotaryDim  = 12 // partial_rotary_factor=0.75 -> half=6, mrope_section=[2, 2, 2]
		nKHeads    = 2
		nVHeads    = 2
		headKDim   = 4
		headVDim   = 6
		keyDim     = nKHeads * headKDim
		valueDim   = nVHeads * headVDim
		convDim    = 2*keyDim + valueDim
		convKernel = 3
		rmsEps     = 1e-5
		ropeTheta  = 100000.0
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
	refRMSAddOne := func(x, w []float64) []float64 {
		var sq float64
		for _, v := range x {
			sq += v * v
		}
		inv := 1.0 / math.Sqrt(sq/float64(len(x))+rmsEps)
		y := make([]float64, len(x))
		for i := range x {
			y[i] = x[i] * inv * (1.0 + w[i])
		}
		return y
	}
	refRMSPlain := func(x, w []float64) []float64 {
		var sq float64
		for _, v := range x {
			sq += v * v
		}
		inv := 1.0 / math.Sqrt(sq/float64(len(x))+rmsEps)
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
	finalNormW := randF32(rng, hidden, 0.1, 0.2)
	lmHeadW := randF32(rng, vocab*hidden, 0, 0.4)

	// Layer 0: linear_attention
	l0InNorm := randF32(rng, hidden, 0.1, 0.2)
	l0PostNorm := randF32(rng, hidden, -0.1, 0.2)
	l0QKV := randF32(rng, convDim*hidden, 0, 0.3)
	l0Z := randF32(rng, valueDim*hidden, 0, 0.3)
	l0B := randF32(rng, nVHeads*hidden, 0, 0.3)
	l0A := randF32(rng, nVHeads*hidden, 0, 0.3)
	l0Conv := randF32(rng, convDim*convKernel, 0, 0.35)
	l0DtB := randF32(rng, nVHeads, 0.1, 0.3)
	l0ALog := randF32(rng, nVHeads, 0.0, 0.4)
	l0Norm := randF32(rng, headVDim, 1.0, 0.2)
	l0Out := randF32(rng, hidden*valueDim, 0, 0.3)
	l0Gate := randF32(rng, inter*hidden, 0, 0.3)
	l0Up := randF32(rng, inter*hidden, 0, 0.3)
	l0Down := randF32(rng, hidden*inter, 0, 0.3)

	// Layer 1: full_attention with attention_bias=true and 3-stream M-RoPE
	l1InNorm := randF32(rng, hidden, -0.05, 0.2)
	l1PostNorm := randF32(rng, hidden, 0.15, 0.2)
	l1QW := randF32(rng, 2*nHeads*headDim*hidden, 0, 0.3)
	l1QB := randF32(rng, 2*nHeads*headDim, 0, 0.3)
	l1KW := randF32(rng, nKV*headDim*hidden, 0, 0.3)
	l1KB := randF32(rng, nKV*headDim, 0, 0.3)
	l1VW := randF32(rng, nKV*headDim*hidden, 0, 0.3)
	l1VB := randF32(rng, nKV*headDim, 0, 0.3)
	l1OW := randF32(rng, hidden*nHeads*headDim, 0, 0.3)
	l1OB := randF32(rng, hidden, 0, 0.3)
	l1QNorm := randF32(rng, headDim, 0.1, 0.2)
	l1KNorm := randF32(rng, headDim, -0.1, 0.2)
	l1Gate := randF32(rng, inter*hidden, 0, 0.3)
	l1Up := randF32(rng, inter*hidden, 0, 0.3)
	l1Down := randF32(rng, hidden*inter, 0, 0.3)

	cfgJSON := fmt.Sprintf(`{
		"model_type": "qwen3_5",
		"tie_word_embeddings": false,
		"vision_config": {"model_type": "qwen3_5_vision", "depth": 1},
		"text_config": {
			"model_type": "qwen3_5_text",
			"vocab_size": %d, "hidden_size": %d, "intermediate_size": %d,
			"num_hidden_layers": %d, "num_attention_heads": %d, "num_key_value_heads": %d,
			"head_dim": %d, "max_position_embeddings": 64,
			"rms_norm_eps": %g, "attention_bias": true, "attn_output_gate": true,
			"full_attention_interval": 2,
			"linear_conv_kernel_dim": %d, "linear_key_head_dim": %d, "linear_value_head_dim": %d,
			"linear_num_key_heads": %d, "linear_num_value_heads": %d,
			"rope_parameters": {
				"rope_type": "default", "rope_theta": %g,
				"partial_rotary_factor": 0.75,
				"mrope_section": [2, 2, 2], "mrope_interleaved": true
			}
		}
	}`, vocab, hidden, inter, nLayers, nHeads, nKV, headDim, rmsEps,
		convKernel, headKDim, headVDim, nKHeads, nVHeads, ropeTheta)

	const bp = "model.language_model."
	ts := []c6SynthTensor{
		{bp + "embed_tokens.weight", []int{vocab, hidden}, embedW},
		{bp + "norm.weight", []int{hidden}, finalNormW},
		{"lm_head.weight", []int{vocab, hidden}, lmHeadW},

		{bp + "layers.0.input_layernorm.weight", []int{hidden}, l0InNorm},
		{bp + "layers.0.post_attention_layernorm.weight", []int{hidden}, l0PostNorm},
		{bp + "layers.0.linear_attn.in_proj_qkv.weight", []int{convDim, hidden}, l0QKV},
		{bp + "layers.0.linear_attn.in_proj_z.weight", []int{valueDim, hidden}, l0Z},
		{bp + "layers.0.linear_attn.in_proj_b.weight", []int{nVHeads, hidden}, l0B},
		{bp + "layers.0.linear_attn.in_proj_a.weight", []int{nVHeads, hidden}, l0A},
		{bp + "layers.0.linear_attn.conv1d.weight", []int{convDim, 1, convKernel}, l0Conv},
		{bp + "layers.0.linear_attn.dt_bias", []int{nVHeads}, l0DtB},
		{bp + "layers.0.linear_attn.A_log", []int{nVHeads}, l0ALog},
		{bp + "layers.0.linear_attn.norm.weight", []int{headVDim}, l0Norm},
		{bp + "layers.0.linear_attn.out_proj.weight", []int{hidden, valueDim}, l0Out},
		{bp + "layers.0.mlp.gate_proj.weight", []int{inter, hidden}, l0Gate},
		{bp + "layers.0.mlp.up_proj.weight", []int{inter, hidden}, l0Up},
		{bp + "layers.0.mlp.down_proj.weight", []int{hidden, inter}, l0Down},

		{bp + "layers.1.input_layernorm.weight", []int{hidden}, l1InNorm},
		{bp + "layers.1.post_attention_layernorm.weight", []int{hidden}, l1PostNorm},
		{bp + "layers.1.self_attn.q_proj.weight", []int{2 * nHeads * headDim, hidden}, l1QW},
		{bp + "layers.1.self_attn.q_proj.bias", []int{2 * nHeads * headDim}, l1QB},
		{bp + "layers.1.self_attn.k_proj.weight", []int{nKV * headDim, hidden}, l1KW},
		{bp + "layers.1.self_attn.k_proj.bias", []int{nKV * headDim}, l1KB},
		{bp + "layers.1.self_attn.v_proj.weight", []int{nKV * headDim, hidden}, l1VW},
		{bp + "layers.1.self_attn.v_proj.bias", []int{nKV * headDim}, l1VB},
		{bp + "layers.1.self_attn.o_proj.weight", []int{hidden, nHeads * headDim}, l1OW},
		{bp + "layers.1.self_attn.o_proj.bias", []int{hidden}, l1OB},
		{bp + "layers.1.self_attn.q_norm.weight", []int{headDim}, l1QNorm},
		{bp + "layers.1.self_attn.k_norm.weight", []int{headDim}, l1KNorm},
		{bp + "layers.1.mlp.gate_proj.weight", []int{inter, hidden}, l1Gate},
		{bp + "layers.1.mlp.up_proj.weight", []int{inter, hidden}, l1Up},
		{bp + "layers.1.mlp.down_proj.weight", []int{hidden, inter}, l1Down},
	}

	dir := t.TempDir()
	writeC6SynthCheckpoint(t, dir, cfgJSON, ts)
	m, err := Load(dir)
	if err != nil {
		t.Fatalf("Load(qwen3_5 wrapper synth): %v", err)
	}
	defer m.Close()

	prompt := []int{1, 4, 9, 2}
	positions := [][3]int{
		{0, 0, 0},
		{1, 5, 2},
		{1, 6, 3},
		{3, 3, 3},
	}
	got, err := m.LastLogitsWithPositions(prompt, positions)
	if err != nil {
		t.Fatalf("LastLogitsWithPositions: %v", err)
	}
	gotScalar, err := m.LastLogits(prompt)
	if err != nil {
		t.Fatalf("LastLogits: %v", err)
	}
	if d := maxAbsDiff(got, gotScalar); d < 1e-3 {
		t.Fatalf("distinct 3-stream M-RoPE positions differed from scalar positions by only %.3e", d)
	}

	// Independent reference.
	seqLen := len(prompt)
	x := make([][]float64, seqLen)
	for p, id := range prompt {
		x[p] = f64(embedW[id*hidden : (id+1)*hidden])
	}
	// Layer 0: linear_attention + MLP
	h0 := make([][]float64, seqLen)
	qkv := make([][]float64, seqLen)
	zs := make([][]float64, seqLen)
	bs := make([][]float64, seqLen)
	as := make([][]float64, seqLen)
	for p := range seqLen {
		h0[p] = refRMSAddOne(x[p], f64(l0InNorm))
		qkv[p] = matVec(l0QKV, nil, convDim, hidden, h0[p])
		zs[p] = matVec(l0Z, nil, valueDim, hidden, h0[p])
		bs[p] = matVec(l0B, nil, nVHeads, hidden, h0[p])
		as[p] = matVec(l0A, nil, nVHeads, hidden, h0[p])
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
	for vh := range nVHeads {
		S := make([][]float64, headKDim)
		for i := range headKDim {
			S[i] = make([]float64, headVDim)
		}
		for p := range seqLen {
			qt := l2(convOut[p][vh*headKDim : (vh+1)*headKDim])
			for i := range qt {
				qt[i] /= math.Sqrt(float64(headKDim))
			}
			kt := l2(convOut[p][keyDim+vh*headKDim : keyDim+(vh+1)*headKDim])
			vt := convOut[p][2*keyDim+vh*headVDim : 2*keyDim+(vh+1)*headVDim]
			bt := refSigmoid(bs[p][vh])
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
			normed := refRMSPlain(core[p][lo:lo+headVDim], f64(l0Norm))
			for d := range headVDim {
				core[p][lo+d] = normed[d] * refSiLU(zs[p][lo+d])
			}
		}
		op := matVec(l0Out, nil, hidden, valueDim, core[p])
		for d := range hidden {
			x[p][d] += op[d]
		}
		mh := refRMSAddOne(x[p], f64(l0PostNorm))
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

	// Layer 1: full_attention with interleaved M-RoPE (streams [0,1,2,0,1,2] for mrope_section=[2,2,2])
	streams := [6]int{0, 1, 2, 0, 1, 2}
	invFreq := make([]float64, rotaryDim/2)
	for i := range rotaryDim / 2 {
		invFreq[i] = 1.0 / math.Pow(ropeTheta, float64(2*i)/float64(rotaryDim))
	}
	rotMRoPE := func(v []float64, pos [3]int) []float64 {
		out := append([]float64(nil), v...)
		half := rotaryDim / 2
		for i := range half {
			ang := float64(pos[streams[i]]) * invFreq[i]
			c, s := math.Cos(ang), math.Sin(ang)
			out[i] = v[i]*c - v[i+half]*s
			out[i+half] = v[i+half]*c + v[i]*s
		}
		return out
	}

	qs := make([][][]float64, seqLen)
	gates := make([][]float64, seqLen)
	ks := make([][][]float64, seqLen)
	vs := make([][][]float64, seqLen)
	for p := range seqLen {
		h1 := refRMSAddOne(x[p], f64(l1InNorm))
		qg := matVec(l1QW, l1QB, 2*nHeads*headDim, hidden, h1)
		kf := matVec(l1KW, l1KB, nKV*headDim, hidden, h1)
		vf := matVec(l1VW, l1VB, nKV*headDim, hidden, h1)
		qs[p] = make([][]float64, nHeads)
		gates[p] = make([]float64, nHeads*headDim)
		for hd := range nHeads {
			copy(gates[p][hd*headDim:(hd+1)*headDim], qg[(2*hd+1)*headDim:(2*hd+2)*headDim])
			qs[p][hd] = rotMRoPE(refRMSAddOne(qg[2*hd*headDim:(2*hd+1)*headDim], f64(l1QNorm)), positions[p])
		}
		ks[p] = make([][]float64, nKV)
		vs[p] = make([][]float64, nKV)
		for hd := range nKV {
			ks[p][hd] = rotMRoPE(refRMSAddOne(kf[hd*headDim:(hd+1)*headDim], f64(l1KNorm)), positions[p])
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
		for i := range cat {
			cat[i] *= refSigmoid(gates[p][i])
		}
		ao := matVec(l1OW, l1OB, hidden, nHeads*headDim, cat)
		for d := range hidden {
			x[p][d] += ao[d]
		}
		mh := refRMSAddOne(x[p], f64(l1PostNorm))
		g := matVec(l1Gate, nil, inter, hidden, mh)
		u := matVec(l1Up, nil, inter, hidden, mh)
		mid := make([]float64, inter)
		for i := range inter {
			mid[i] = refSiLU(g[i]) * u[i]
		}
		mo := matVec(l1Down, nil, hidden, inter, mid)
		for d := range hidden {
			x[p][d] += mo[d]
		}
	}

	want := matVec(lmHeadW, nil, vocab, hidden, refRMSAddOne(x[seqLen-1], f64(finalNormW)))
	if d := maxAbsDiff(got, want); d > 1e-12 {
		t.Fatalf("qwen3_5 wrapper+MRoPE logits max_abs_diff = %.3e > 1e-12\n got: %v\nwant: %v", d, got, want)
	}
}
