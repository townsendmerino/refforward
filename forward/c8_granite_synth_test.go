package forward

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

// TestSyntheticGraniteMoeHybridRoPEBiasesGroupsAndClamp exercises every
// GraniteMoeHybrid option that granite-tiny cannot see:
//   - position_embedding_type = "rope" (RoPE on attention, NoPE on mamba)
//   - mamba_proj_bias = true (in_proj.bias + out_proj.bias) and mamba_conv_bias = false
//   - mamba_n_groups = 2 (mamba_n_heads = 4 -> 2 heads per group)
//   - mamba_d_conv = 5 with a 6-token prompt (prefix padding + full window)
//   - finite time_step_limit = [0.35, 0.75] (clamping both below and above)
//   - attention_bias = true (q/k/v/o biases)
//   - transformers 5.16+ MoE tensor names (router.weight, experts.gate_up_proj, experts.down_proj)
//
// All 6 positions' logits are checked against an independent reference written
// directly from HF modeling_granitemoehybrid.py, and ablating in_proj.bias,
// out_proj.bias, and time_step_limit confirms each contributes visibly.
func TestSyntheticGraniteMoeHybridRoPEBiasesGroupsAndClamp(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(821, 822))

	const (
		vocab       = 10
		hidden      = 8
		nLayers     = 2
		nHeads      = 2
		nKV         = 1
		headDim     = hidden / nHeads
		mHeads      = 4
		mDHead      = 4 // mamba_expand=2 -> d_inner=16 = 4*4
		mDState     = 3
		mNGroups    = 2
		mDConv      = 5
		mExpand     = 2
		dInner      = mHeads * mDHead
		convDim     = dInner + 2*mNGroups*mDState
		projDim     = dInner + convDim + mHeads
		nExp        = 4
		topK        = 2
		expInter    = 6
		sharedInter = 10
		rmsEps      = 1e-5
		ropeTheta   = 20000.0
		embMul      = 1.5
		attnMul     = 0.4
		residMul    = 0.6
		logitsScale = 2.0
		dtMin       = 0.35
		dtMax       = 0.75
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
	refRMS := func(x, w []float64) []float64 {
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
	refSoftplus := func(v float64) float64 {
		if v > 20.0 {
			return v
		}
		return math.Log1p(math.Exp(v))
	}

	embedW := randF32(rng, vocab*hidden, 0, 0.5)
	finalNormW := randF32(rng, hidden, 1.0, 0.2)
	lmHeadW := randF32(rng, vocab*hidden, 0, 0.4)

	type layerW struct {
		isMamba                bool
		inNorm, postNorm       []float32
		inProjW, inProjB       []float32
		convW                  []float32
		aLog, dSkip, dtBias    []float32
		mNormW                 []float32
		outProjW, outProjB     []float32
		qW, qB, kW, kB, vW, vB []float32
		oW, oB                 []float32
		routerW                []float32
		expGateUpW, expDownW   []float32
		sharedInW, sharedOutW  []float32
	}

	lw := make([]layerW, nLayers)
	for l := range nLayers {
		w := layerW{
			isMamba:    l == 0,
			inNorm:     randF32(rng, hidden, 1.0, 0.15),
			postNorm:   randF32(rng, hidden, 1.0, 0.15),
			routerW:    randF32(rng, nExp*hidden, 0, 0.4),
			expGateUpW: randF32(rng, nExp*2*expInter*hidden, 0, 0.3),
			expDownW:   randF32(rng, nExp*hidden*expInter, 0, 0.3),
			sharedInW:  randF32(rng, 2*sharedInter*hidden, 0, 0.3),
			sharedOutW: randF32(rng, hidden*sharedInter, 0, 0.3),
		}
		if w.isMamba {
			w.inProjW = randF32(rng, projDim*hidden, 0, 0.35)
			w.inProjB = randF32(rng, projDim, 0, 0.4)
			w.convW = randF32(rng, convDim*mDConv, 0, 0.35)
			w.aLog = randF32(rng, mHeads, 0.2, 0.3)
			w.dSkip = randF32(rng, mHeads, 1.0, 0.3)
			// Spread dtBias wide so softplus hits both the 0.35 floor and 0.75 cap.
			w.dtBias = []float32{-3.0, -0.5, 0.5, 3.0}
			w.mNormW = randF32(rng, dInner, 1.0, 0.2)
			w.outProjW = randF32(rng, hidden*dInner, 0, 0.35)
			w.outProjB = randF32(rng, hidden, 0, 0.3)
		} else {
			w.qW = randF32(rng, nHeads*headDim*hidden, 0, 0.35)
			w.qB = randF32(rng, nHeads*headDim, 0, 0.2)
			w.kW = randF32(rng, nKV*headDim*hidden, 0, 0.35)
			w.kB = randF32(rng, nKV*headDim, 0, 0.2)
			w.vW = randF32(rng, nKV*headDim*hidden, 0, 0.35)
			w.vB = randF32(rng, nKV*headDim, 0, 0.2)
			w.oW = randF32(rng, hidden*nHeads*headDim, 0, 0.35)
			w.oB = randF32(rng, hidden, 0, 0.2)
		}
		lw[l] = w
	}

	build := func(ablate string) string {
		dir := t.TempDir()
		dtLimJSON := fmt.Sprintf("[%g, %g]", dtMin, dtMax)
		if ablate == "dt_limit" {
			dtLimJSON = `[0.0, {"__float__": "Infinity"}]`
		}
		cfgJSON := fmt.Sprintf(`{
			"model_type": "granitemoehybrid",
			"vocab_size": %d, "hidden_size": %d, "intermediate_size": %d,
			"num_hidden_layers": %d, "num_attention_heads": %d, "num_key_value_heads": %d,
			"max_position_embeddings": 64, "rms_norm_eps": %g,
			"layer_types": ["linear_attention", "full_attention"],
			"position_embedding_type": "rope",
			"rope_parameters": {"rope_type": "default", "rope_theta": %g},
			"attention_bias": true,
			"mamba_n_heads": %d, "mamba_d_head": %d, "mamba_d_state": %d,
			"mamba_n_groups": %d, "mamba_d_conv": %d, "mamba_expand": %d,
			"mamba_conv_bias": false, "mamba_proj_bias": true,
			"time_step_limit": %s,
			"num_local_experts": %d, "num_experts_per_tok": %d,
			"shared_intermediate_size": %d,
			"embedding_multiplier": %g, "attention_multiplier": %g,
			"residual_multiplier": %g, "logits_scaling": %g,
			"tie_word_embeddings": false
		}`, vocab, hidden, expInter, nLayers, nHeads, nKV, rmsEps, ropeTheta,
			mHeads, mDHead, mDState, mNGroups, mDConv, mExpand, dtLimJSON,
			nExp, topK, sharedInter, embMul, attnMul, residMul, logitsScale)

		ts := []c6SynthTensor{
			{"model.embed_tokens.weight", []int{vocab, hidden}, embedW},
			{"model.norm.weight", []int{hidden}, finalNormW},
			{"lm_head.weight", []int{vocab, hidden}, lmHeadW},
		}
		for l, w := range lw {
			pfx := fmt.Sprintf("model.layers.%d.", l)
			ts = append(ts,
				c6SynthTensor{pfx + "input_layernorm.weight", []int{hidden}, w.inNorm},
				c6SynthTensor{pfx + "post_attention_layernorm.weight", []int{hidden}, w.postNorm},
				c6SynthTensor{pfx + "block_sparse_moe.router.weight", []int{nExp, hidden}, w.routerW},
				c6SynthTensor{pfx + "block_sparse_moe.experts.gate_up_proj", []int{nExp, 2 * expInter, hidden}, w.expGateUpW},
				c6SynthTensor{pfx + "block_sparse_moe.experts.down_proj", []int{nExp, hidden, expInter}, w.expDownW},
				c6SynthTensor{pfx + "shared_mlp.input_linear.weight", []int{2 * sharedInter, hidden}, w.sharedInW},
				c6SynthTensor{pfx + "shared_mlp.output_linear.weight", []int{hidden, sharedInter}, w.sharedOutW},
			)
			if w.isMamba {
				inB, outB := w.inProjB, w.outProjB
				if ablate == "in_proj_bias" {
					inB = make([]float32, len(inB))
				}
				if ablate == "out_proj_bias" {
					outB = make([]float32, len(outB))
				}
				ts = append(ts,
					c6SynthTensor{pfx + "mamba.in_proj.weight", []int{projDim, hidden}, w.inProjW},
					c6SynthTensor{pfx + "mamba.in_proj.bias", []int{projDim}, inB},
					c6SynthTensor{pfx + "mamba.conv1d.weight", []int{convDim, 1, mDConv}, w.convW},
					c6SynthTensor{pfx + "mamba.A_log", []int{mHeads}, w.aLog},
					c6SynthTensor{pfx + "mamba.D", []int{mHeads}, w.dSkip},
					c6SynthTensor{pfx + "mamba.dt_bias", []int{mHeads}, w.dtBias},
					c6SynthTensor{pfx + "mamba.norm.weight", []int{dInner}, w.mNormW},
					c6SynthTensor{pfx + "mamba.out_proj.weight", []int{hidden, dInner}, w.outProjW},
					c6SynthTensor{pfx + "mamba.out_proj.bias", []int{hidden}, outB},
				)
			} else {
				ts = append(ts,
					c6SynthTensor{pfx + "self_attn.q_proj.weight", []int{nHeads * headDim, hidden}, w.qW},
					c6SynthTensor{pfx + "self_attn.q_proj.bias", []int{nHeads * headDim}, w.qB},
					c6SynthTensor{pfx + "self_attn.k_proj.weight", []int{nKV * headDim, hidden}, w.kW},
					c6SynthTensor{pfx + "self_attn.k_proj.bias", []int{nKV * headDim}, w.kB},
					c6SynthTensor{pfx + "self_attn.v_proj.weight", []int{nKV * headDim, hidden}, w.vW},
					c6SynthTensor{pfx + "self_attn.v_proj.bias", []int{nKV * headDim}, w.vB},
					c6SynthTensor{pfx + "self_attn.o_proj.weight", []int{hidden, nHeads * headDim}, w.oW},
					c6SynthTensor{pfx + "self_attn.o_proj.bias", []int{hidden}, w.oB},
				)
			}
		}
		writeC6SynthCheckpoint(t, dir, cfgJSON, ts)
		return dir
	}

	prompt := []int{1, 6, 3, 8, 2, 5}
	m, err := Load(build(""))
	if err != nil {
		t.Fatalf("Load(granitemoehybrid synth): %v", err)
	}
	defer m.Close()

	gotAll, err := m.AllLogits(prompt)
	if err != nil {
		t.Fatalf("AllLogits: %v", err)
	}

	// Independent reference calculation from HF modeling_granitemoehybrid.py.
	seqLen := len(prompt)
	x := make([][]float64, seqLen)
	for p, id := range prompt {
		row := f64(embedW[id*hidden : (id+1)*hidden])
		for d := range hidden {
			row[d] *= embMul
		}
		x[p] = row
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
			h[p] = refRMS(x[p], f64(w.inNorm))
		}
		opOut := make([][]float64, seqLen)
		if w.isMamba {
			gate := make([][]float64, seqLen)
			xbc := make([][]float64, seqLen)
			dtRaw := make([][]float64, seqLen)
			for p := range seqLen {
				pr := matVec(w.inProjW, w.inProjB, projDim, hidden, h[p])
				gate[p] = pr[:dInner]
				xbc[p] = pr[dInner : dInner+convDim]
				dtRaw[p] = pr[dInner+convDim:]
			}
			// Causal depthwise conv1d + SiLU (no conv bias).
			convOut := make([][]float64, seqLen)
			for p := range seqLen {
				row := make([]float64, convDim)
				for c := range convDim {
					var acc float64
					for k := range mDConv {
						src := p + k - (mDConv - 1)
						if src >= 0 {
							acc += xbc[src][c] * float64(w.convW[c*mDConv+k])
						}
					}
					row[c] = refSiLU(acc)
				}
				convOut[p] = row
			}
			// Sequential Mamba-2 SSM scan with n_groups=2 and time_step_limit clamp.
			state := make([][][]float64, mHeads)
			for hd := range mHeads {
				state[hd] = make([][]float64, mDHead)
				for i := range mDHead {
					state[hd][i] = make([]float64, mDState)
				}
			}
			for p := range seqLen {
				y := make([]float64, dInner)
				xPart := convOut[p][:dInner]
				bPart := convOut[p][dInner : dInner+mNGroups*mDState]
				cPart := convOut[p][dInner+mNGroups*mDState:]
				for hd := range mHeads {
					a := -math.Exp(float64(w.aLog[hd]))
					dt := refSoftplus(dtRaw[p][hd] + float64(w.dtBias[hd]))
					dt = max(dtMin, min(dtMax, dt))
					dA := math.Exp(a * dt)
					grp := hd / (mHeads / mNGroups)
					for d := range mDHead {
						xv := xPart[hd*mDHead+d]
						var acc float64
						for n := range mDState {
							state[hd][d][n] = state[hd][d][n]*dA + dt*xv*bPart[grp*mDState+n]
							acc += state[hd][d][n] * cPart[grp*mDState+n]
						}
						y[hd*mDHead+d] = acc + float64(w.dSkip[hd])*xv
					}
				}
				// Gate before RMSNorm across all dInner channels.
				gated := make([]float64, dInner)
				for i := range dInner {
					gated[i] = y[i] * refSiLU(gate[p][i])
				}
				normed := refRMS(gated, f64(w.mNormW))
				opOut[p] = matVec(w.outProjW, w.outProjB, hidden, dInner, normed)
			}
		} else {
			qs := make([][][]float64, seqLen)
			ks := make([][][]float64, seqLen)
			vs := make([][][]float64, seqLen)
			for p := range seqLen {
				qf := matVec(w.qW, w.qB, nHeads*headDim, hidden, h[p])
				kf := matVec(w.kW, w.kB, nKV*headDim, hidden, h[p])
				vf := matVec(w.vW, w.vB, nKV*headDim, hidden, h[p])
				qs[p] = make([][]float64, nHeads)
				for hd := range nHeads {
					qs[p][hd] = rotHalf(qf[hd*headDim:(hd+1)*headDim], p)
				}
				ks[p] = make([][]float64, nKV)
				vs[p] = make([][]float64, nKV)
				for hd := range nKV {
					ks[p][hd] = rotHalf(kf[hd*headDim:(hd+1)*headDim], p)
					vs[p][hd] = vf[hd*headDim : (hd+1)*headDim]
				}
			}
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
						scores[k] = s * attnMul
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
				opOut[p] = matVec(w.oW, w.oB, hidden, nHeads*headDim, cat)
			}
		}

		for p := range seqLen {
			for d := range hidden {
				x[p][d] += residMul * opOut[p][d]
			}
		}

		// Post-attention norm + MoE (top-k before softmax) + shared_mlp.
		for p := range seqLen {
			mh := refRMS(x[p], f64(w.postNorm))
			rLogits := matVec(w.routerW, nil, nExp, hidden, mh)
			// Top-k on raw logits, then softmax on top-k.
			topIdx := make([]int, topK)
			topVal := make([]float64, topK)
			used := make([]bool, nExp)
			for s := range topK {
				best := -1
				for e := range nExp {
					if !used[e] && (best < 0 || rLogits[e] > rLogits[best]) {
						best = e
					}
				}
				used[best] = true
				topIdx[s] = best
				topVal[s] = rLogits[best]
			}
			maxV := max(topVal[0], topVal[1])
			e0, e1 := math.Exp(topVal[0]-maxV), math.Exp(topVal[1]-maxV)
			wTop := []float64{e0 / (e0 + e1), e1 / (e0 + e1)}

			ffn := make([]float64, hidden)
			for s, eIdx := range topIdx {
				gu := w.expGateUpW[eIdx*2*expInter*hidden : (eIdx+1)*2*expInter*hidden]
				dn := w.expDownW[eIdx*hidden*expInter : (eIdx+1)*hidden*expInter]
				g := matVec(gu[:expInter*hidden], nil, expInter, hidden, mh)
				u := matVec(gu[expInter*hidden:], nil, expInter, hidden, mh)
				mid := make([]float64, expInter)
				for i := range expInter {
					mid[i] = refSiLU(g[i]) * u[i]
				}
				eo := matVec(dn, nil, hidden, expInter, mid)
				for d := range hidden {
					ffn[d] += wTop[s] * eo[d]
				}
			}
			sg := matVec(w.sharedInW[:sharedInter*hidden], nil, sharedInter, hidden, mh)
			su := matVec(w.sharedInW[sharedInter*hidden:], nil, sharedInter, hidden, mh)
			smid := make([]float64, sharedInter)
			for i := range sharedInter {
				smid[i] = refSiLU(sg[i]) * su[i]
			}
			shOut := matVec(w.sharedOutW, nil, hidden, sharedInter, smid)
			for d := range hidden {
				x[p][d] += residMul * (ffn[d] + shOut[d])
			}
		}
	}

	for p := range seqLen {
		want := matVec(lmHeadW, nil, vocab, hidden, refRMS(x[p], f64(finalNormW)))
		for i := range want {
			want[i] /= logitsScale
		}
		if d := maxAbsDiff(gotAll[p], want); d > 1e-12 {
			t.Fatalf("pos %d logits max_abs_diff = %.3e > 1e-12\n got: %v\nwant: %v", p, d, gotAll[p], want)
		}
	}

	// Verify in_proj.bias, out_proj.bias, and time_step_limit each move the logits.
	lastGot := gotAll[seqLen-1]
	for _, ablate := range []string{"in_proj_bias", "out_proj_bias", "dt_limit"} {
		ma, err := Load(build(ablate))
		if err != nil {
			t.Fatalf("Load(ablate %s): %v", ablate, err)
		}
		la, err := ma.LastLogits(prompt)
		ma.Close()
		if err != nil {
			t.Fatalf("LastLogits(ablate %s): %v", ablate, err)
		}
		if d := maxAbsDiff(lastGot, la); d < 1e-3 {
			t.Errorf("ablating %s changed logits by only %.3e (< 1e-3)", ablate, d)
		}
	}
}

// TestSyntheticGraniteMoeHybridDenseNoExperts verifies a dense GraniteMoeHybrid
// checkpoint (num_local_experts=0, shared_mlp only, mamba_d_head="auto",
// layers_block_type alias, tie_word_embeddings=true, mamba_d_conv=1).
func TestSyntheticGraniteMoeHybridDenseNoExperts(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(823, 824))

	const (
		vocab       = 8
		hidden      = 4
		sharedInter = 6
		mHeads      = 2
		mExpand     = 2
		dInner      = hidden * mExpand // 8 -> auto mamba_d_head = 4
		mDHead      = dInner / mHeads
		mDState     = 2
		mNGroups    = 1
		mDConv      = 1
		convDim     = dInner + 2*mNGroups*mDState
		projDim     = dInner + convDim + mHeads
		rmsEps      = 1e-6
	)

	embedW := randF32(rng, vocab*hidden, 0, 0.5)
	finalNormW := randF32(rng, hidden, 1.0, 0.1)
	inNormW := randF32(rng, hidden, 1.0, 0.1)
	postNormW := randF32(rng, hidden, 1.0, 0.1)
	inProjW := randF32(rng, projDim*hidden, 0, 0.35)
	convW := randF32(rng, convDim*mDConv, 0, 0.35)
	convB := randF32(rng, convDim, 0, 0.2)
	aLog := randF32(rng, mHeads, 0.1, 0.2)
	dSkip := randF32(rng, mHeads, 1.0, 0.2)
	dtBias := randF32(rng, mHeads, 0.3, 0.2)
	mNormW := randF32(rng, dInner, 1.0, 0.1)
	outProjW := randF32(rng, hidden*dInner, 0, 0.35)
	sharedInW := randF32(rng, 2*sharedInter*hidden, 0, 0.3)
	sharedOutW := randF32(rng, hidden*sharedInter, 0, 0.3)

	cfgJSON := fmt.Sprintf(`{
		"model_type": "granitemoehybrid",
		"vocab_size": %d, "hidden_size": %d,
		"num_hidden_layers": 1, "num_attention_heads": 2,
		"num_local_experts": 0, "shared_intermediate_size": %d,
		"layers_block_type": ["mamba"],
		"mamba_n_heads": %d, "mamba_d_head": "auto", "mamba_d_state": %d,
		"mamba_n_groups": %d, "mamba_d_conv": %d, "mamba_expand": %d,
		"mamba_conv_bias": true, "mamba_proj_bias": false,
		"tie_word_embeddings": true
	}`, vocab, hidden, sharedInter, mHeads, mDState, mNGroups, mDConv, mExpand)

	ts := []c6SynthTensor{
		{"model.embed_tokens.weight", []int{vocab, hidden}, embedW},
		{"model.norm.weight", []int{hidden}, finalNormW},
		{"model.layers.0.input_layernorm.weight", []int{hidden}, inNormW},
		{"model.layers.0.post_attention_layernorm.weight", []int{hidden}, postNormW},
		{"model.layers.0.mamba.in_proj.weight", []int{projDim, hidden}, inProjW},
		{"model.layers.0.mamba.conv1d.weight", []int{convDim, 1, mDConv}, convW},
		{"model.layers.0.mamba.conv1d.bias", []int{convDim}, convB},
		{"model.layers.0.mamba.A_log", []int{mHeads}, aLog},
		{"model.layers.0.mamba.D", []int{mHeads}, dSkip},
		{"model.layers.0.mamba.dt_bias", []int{mHeads}, dtBias},
		{"model.layers.0.mamba.norm.weight", []int{dInner}, mNormW},
		{"model.layers.0.mamba.out_proj.weight", []int{hidden, dInner}, outProjW},
		{"model.layers.0.shared_mlp.input_linear.weight", []int{2 * sharedInter, hidden}, sharedInW},
		{"model.layers.0.shared_mlp.output_linear.weight", []int{hidden, sharedInter}, sharedOutW},
	}

	dir := t.TempDir()
	writeC6SynthCheckpoint(t, dir, cfgJSON, ts)
	m, err := Load(dir)
	if err != nil {
		t.Fatalf("Load(dense granitemoehybrid): %v", err)
	}
	defer m.Close()

	if m.Config().Layers[0].IsMoE || m.Config().IntermediateSize != sharedInter {
		t.Fatalf("expected dense layer with inter=%d, got IsMoE=%v inter=%d", sharedInter, m.Config().Layers[0].IsMoE, m.Config().IntermediateSize)
	}

	prompt := []int{0, 4, 2}
	got, err := m.LastLogits(prompt)
	if err != nil {
		t.Fatalf("LastLogits: %v", err)
	}

	// Independent reference for the 3-token sequence (K=1 conv, recurrence carries state).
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
		inv := 1.0 / math.Sqrt(sq/float64(len(x))+rmsEps)
		y := make([]float64, len(x))
		for i := range x {
			y[i] = x[i] * inv * w[i]
		}
		return y
	}
	refSiLU := func(v float64) float64 { return v / (1.0 + math.Exp(-v)) }

	state := make([][][]float64, mHeads)
	for hd := range mHeads {
		state[hd] = make([][]float64, mDHead)
		for d := range mDHead {
			state[hd][d] = make([]float64, mDState)
		}
	}
	var lastX []float64
	for _, id := range prompt {
		x := f64(embedW[id*hidden : (id+1)*hidden])
		h := refRMS(x, f64(inNormW))
		pr := matVec(inProjW, projDim, hidden, h)
		gate := pr[:dInner]
		xbc := pr[dInner : dInner+convDim]
		dtRaw := pr[dInner+convDim:]
		convOut := make([]float64, convDim)
		for c := range convDim {
			convOut[c] = refSiLU(xbc[c]*float64(convW[c]) + float64(convB[c]))
		}
		xPart := convOut[:dInner]
		bPart := convOut[dInner : dInner+mDState]
		cPart := convOut[dInner+mDState:]
		y := make([]float64, dInner)
		for hd := range mHeads {
			a := -math.Exp(float64(aLog[hd]))
			dt := math.Log1p(math.Exp(dtRaw[hd] + float64(dtBias[hd])))
			dA := math.Exp(a * dt)
			for d := range mDHead {
				xv := xPart[hd*mDHead+d]
				var acc float64
				for n := range mDState {
					state[hd][d][n] = state[hd][d][n]*dA + dt*xv*bPart[n]
					acc += state[hd][d][n] * cPart[n]
				}
				y[hd*mDHead+d] = acc + float64(dSkip[hd])*xv
			}
		}
		gated := make([]float64, dInner)
		for i := range dInner {
			gated[i] = y[i] * refSiLU(gate[i])
		}
		mOut := matVec(outProjW, hidden, dInner, refRMS(gated, f64(mNormW)))
		for d := range hidden {
			x[d] += mOut[d]
		}
		mh := refRMS(x, f64(postNormW))
		sg := matVec(sharedInW[:sharedInter*hidden], sharedInter, hidden, mh)
		su := matVec(sharedInW[sharedInter*hidden:], sharedInter, hidden, mh)
		mid := make([]float64, sharedInter)
		for i := range sharedInter {
			mid[i] = refSiLU(sg[i]) * su[i]
		}
		sOut := matVec(sharedOutW, hidden, sharedInter, mid)
		for d := range hidden {
			x[d] += sOut[d]
		}
		lastX = x
	}
	want := matVec(embedW, vocab, hidden, refRMS(lastX, f64(finalNormW)))
	if d := maxAbsDiff(got, want); d > 1e-12 {
		t.Fatalf("dense granitemoehybrid logits max_abs_diff = %.3e > 1e-12\n got: %v\nwant: %v", d, got, want)
	}
}
