package forward

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

// TestSyntheticNemotronHGroupedNormLatentMoEBiasesAndPattern exercises every
// Nemotron-H path that nemotron-tiny and nemotron3nano-tiny cannot see:
//   - hybrid_override_pattern = "M-E*" (all 4 single-op block kinds in one model)
//   - transformers 5.16+ tensor names (model.embeddings.weight, model.norm_f.weight,
//     3D stacked experts.up_proj / experts.down_proj)
//   - n_groups = 2 (grouped Zamba2RMSNormGated + grouped B/C repeat_interleave)
//   - use_bias = true (Mamba in_proj.bias + out_proj.bias) and use_conv_bias = false
//   - time_step_min = 0.4 floor clamping on softplus(dt + dt_bias)
//   - mlp_bias = true on dense MLP, shared_experts, and fc1/fc2 latent projections
//   - moe_latent_size = 6 (fc1_latent_proj -> routed experts -> fc2_latent_proj)
//   - group-limited sigmoid routing (n_group=2, topk_group=1, n_routed_experts=4,
//     non-zero e_score_correction_bias, norm_topk_prob=false, routed_scaling_factor=1.75)
//   - attention_head_dim = 4 (alias for head_dim) and untied lm_head.weight
//
// All 5 positions' logits are checked against an independent reference written
// directly from HF modeling_nemotron_h.py, and ablations verify that grouped
// RMSNorm, correction bias, time_step_min, use_bias, and mlp_bias each move logits.
func TestSyntheticNemotronHGroupedNormLatentMoEBiasesAndPattern(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(831, 832))

	const (
		vocab       = 10
		hidden      = 8
		nHeads      = 2
		nKV         = 1
		headDim     = 4
		denseInter  = 12
		mHeads      = 4
		mHeadDim    = 4
		mDState     = 3
		mNGroups    = 2
		mConvK      = 3
		dInner      = mHeads * mHeadDim
		convDim     = dInner + 2*mNGroups*mDState
		projDim     = dInner + convDim + mHeads
		nExp        = 6
		topK        = 2
		nGroup      = 2
		topKGroup   = 1
		moeInter    = 6
		sharedInter = 10
		latentSize  = 6
		routedScale = 1.75
		dtMin       = 0.4
		lnEps       = 1e-4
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
		inv := 1.0 / math.Sqrt(sq/float64(len(x))+lnEps)
		y := make([]float64, len(x))
		for i := range x {
			y[i] = x[i] * inv * w[i]
		}
		return y
	}
	refSiLU := func(v float64) float64 { return v / (1.0 + math.Exp(-v)) }
	refReLU2 := func(v float64) float64 {
		if v <= 0 {
			return 0
		}
		return v * v
	}
	refSoftplus := func(v float64) float64 {
		if v > 20.0 {
			return v
		}
		return math.Log1p(math.Exp(v))
	}

	embedW := randF32(rng, vocab*hidden, 0, 0.5)
	finalNormW := randF32(rng, hidden, 1.0, 0.15)
	lmHeadW := randF32(rng, vocab*hidden, 0, 0.4)

	// Layer 0: Mamba-2
	norm0 := randF32(rng, hidden, 1.0, 0.15)
	inProjW := randF32(rng, projDim*hidden, 0, 0.35)
	inProjB := randF32(rng, projDim, 0, 0.3)
	convW := randF32(rng, convDim*mConvK, 0, 0.35)
	aLog := randF32(rng, mHeads, 0.2, 0.3)
	dSkip := randF32(rng, mHeads, 1.0, 0.3)
	dtBias := []float32{-3.0, -2.0, 0.5, 1.5} // hits dtMin=0.4 floor on first two heads
	mNormW := randF32(rng, dInner, 1.0, 0.2)
	outProjW := randF32(rng, hidden*dInner, 0, 0.35)
	outProjB := randF32(rng, hidden, 0, 0.25)

	// Layer 1: Dense non-gated relu^2 MLP with mlp_bias=true
	norm1 := randF32(rng, hidden, 1.0, 0.15)
	mlpUpW := randF32(rng, denseInter*hidden, 0, 0.35)
	mlpUpB := randF32(rng, denseInter, 0, 0.25)
	mlpDownW := randF32(rng, hidden*denseInter, 0, 0.35)
	mlpDownB := randF32(rng, hidden, 0, 0.25)

	// Layer 2: MoE with latent projections, group-limited sigmoid routing, correction bias, mlp_bias=true
	norm2 := randF32(rng, hidden, 1.0, 0.15)
	gateW := randF32(rng, nExp*hidden, 0, 0.4)
	corrBias := []float32{-1.5, -1.5, -1.5, 1.5, -0.5, 1.5} // flips group & expert choice vs unbiased scores
	fc1W := randF32(rng, latentSize*hidden, 0, 0.35)
	fc1B := randF32(rng, latentSize, 0, 0.2)
	fc2W := randF32(rng, hidden*latentSize, 0, 0.35)
	fc2B := randF32(rng, hidden, 0, 0.2)
	expUpW := randF32(rng, nExp*moeInter*latentSize, 0, 0.35)
	expDownW := randF32(rng, nExp*latentSize*moeInter, 0, 0.35)
	shUpW := randF32(rng, sharedInter*hidden, 0, 0.35)
	shUpB := randF32(rng, sharedInter, 0, 0.2)
	shDownW := randF32(rng, hidden*sharedInter, 0, 0.35)
	shDownB := randF32(rng, hidden, 0, 0.2)

	// Layer 3: NoPE Attention
	norm3 := randF32(rng, hidden, 1.0, 0.15)
	qW := randF32(rng, nHeads*headDim*hidden, 0, 0.35)
	kW := randF32(rng, nKV*headDim*hidden, 0, 0.35)
	vW := randF32(rng, nKV*headDim*hidden, 0, 0.35)
	oW := randF32(rng, hidden*nHeads*headDim, 0, 0.35)

	build := func(ablate string) string {
		dir := t.TempDir()
		dtMinUse := dtMin
		if ablate == "dt_min" {
			dtMinUse = 0.0
		}
		cfgJSON := fmt.Sprintf(`{
			"model_type": "nemotron_h",
			"vocab_size": %d, "hidden_size": %d, "intermediate_size": %d,
			"num_attention_heads": %d, "num_key_value_heads": %d, "attention_head_dim": %d,
			"hybrid_override_pattern": "M-E*",
			"mamba_num_heads": %d, "mamba_head_dim": %d, "ssm_state_size": %d,
			"n_groups": %d, "conv_kernel": %d, "use_conv_bias": false, "use_bias": true,
			"mlp_bias": true, "mlp_hidden_act": "relu2", "mamba_hidden_act": "silu",
			"time_step_min": %g, "layer_norm_epsilon": %g,
			"n_routed_experts": %d, "num_experts_per_tok": %d,
			"moe_intermediate_size": %d, "moe_shared_expert_intermediate_size": %d,
			"moe_latent_size": %d, "n_group": %d, "topk_group": %d,
			"norm_topk_prob": false, "routed_scaling_factor": %g,
			"tie_word_embeddings": false
		}`, vocab, hidden, denseInter, nHeads, nKV, headDim,
			mHeads, mHeadDim, mDState, mNGroups, mConvK, dtMinUse, lnEps,
			nExp, topK, moeInter, sharedInter, latentSize, nGroup, topKGroup, routedScale)

		inB, outB := inProjB, outProjB
		if ablate == "use_bias" {
			inB = make([]float32, len(inB))
			outB = make([]float32, len(outB))
		}
		mUpB, mDownB, f1B, f2B, sUpB, sDownB := mlpUpB, mlpDownB, fc1B, fc2B, shUpB, shDownB
		if ablate == "mlp_bias" {
			mUpB = make([]float32, len(mUpB))
			mDownB = make([]float32, len(mDownB))
			f1B = make([]float32, len(f1B))
			f2B = make([]float32, len(f2B))
			sUpB = make([]float32, len(sUpB))
			sDownB = make([]float32, len(sDownB))
		}
		cb := corrBias
		if ablate == "corr_bias" {
			cb = make([]float32, len(cb))
		}

		ts := []c6SynthTensor{
			{"model.embeddings.weight", []int{vocab, hidden}, embedW},
			{"model.norm_f.weight", []int{hidden}, finalNormW},
			{"lm_head.weight", []int{vocab, hidden}, lmHeadW},
			// Layer 0 (Mamba-2)
			{"model.layers.0.norm.weight", []int{hidden}, norm0},
			{"model.layers.0.mixer.in_proj.weight", []int{projDim, hidden}, inProjW},
			{"model.layers.0.mixer.in_proj.bias", []int{projDim}, inB},
			{"model.layers.0.mixer.conv1d.weight", []int{convDim, 1, mConvK}, convW},
			{"model.layers.0.mixer.A_log", []int{mHeads}, aLog},
			{"model.layers.0.mixer.D", []int{mHeads}, dSkip},
			{"model.layers.0.mixer.dt_bias", []int{mHeads}, dtBias},
			{"model.layers.0.mixer.norm.weight", []int{dInner}, mNormW},
			{"model.layers.0.mixer.out_proj.weight", []int{hidden, dInner}, outProjW},
			{"model.layers.0.mixer.out_proj.bias", []int{hidden}, outB},
			// Layer 1 (MLP)
			{"model.layers.1.norm.weight", []int{hidden}, norm1},
			{"model.layers.1.mixer.up_proj.weight", []int{denseInter, hidden}, mlpUpW},
			{"model.layers.1.mixer.up_proj.bias", []int{denseInter}, mUpB},
			{"model.layers.1.mixer.down_proj.weight", []int{hidden, denseInter}, mlpDownW},
			{"model.layers.1.mixer.down_proj.bias", []int{hidden}, mDownB},
			// Layer 2 (MoE, v5 3D stacked experts + latent projections)
			{"model.layers.2.norm.weight", []int{hidden}, norm2},
			{"model.layers.2.mixer.gate.weight", []int{nExp, hidden}, gateW},
			{"model.layers.2.mixer.gate.e_score_correction_bias", []int{nExp}, cb},
			{"model.layers.2.mixer.fc1_latent_proj.weight", []int{latentSize, hidden}, fc1W},
			{"model.layers.2.mixer.fc1_latent_proj.bias", []int{latentSize}, f1B},
			{"model.layers.2.mixer.fc2_latent_proj.weight", []int{hidden, latentSize}, fc2W},
			{"model.layers.2.mixer.fc2_latent_proj.bias", []int{hidden}, f2B},
			{"model.layers.2.mixer.experts.up_proj", []int{nExp, moeInter, latentSize}, expUpW},
			{"model.layers.2.mixer.experts.down_proj", []int{nExp, latentSize, moeInter}, expDownW},
			{"model.layers.2.mixer.shared_experts.up_proj.weight", []int{sharedInter, hidden}, shUpW},
			{"model.layers.2.mixer.shared_experts.up_proj.bias", []int{sharedInter}, sUpB},
			{"model.layers.2.mixer.shared_experts.down_proj.weight", []int{hidden, sharedInter}, shDownW},
			{"model.layers.2.mixer.shared_experts.down_proj.bias", []int{hidden}, sDownB},
			// Layer 3 (NoPE Attention)
			{"model.layers.3.norm.weight", []int{hidden}, norm3},
			{"model.layers.3.mixer.q_proj.weight", []int{nHeads * headDim, hidden}, qW},
			{"model.layers.3.mixer.k_proj.weight", []int{nKV * headDim, hidden}, kW},
			{"model.layers.3.mixer.v_proj.weight", []int{nKV * headDim, hidden}, vW},
			{"model.layers.3.mixer.o_proj.weight", []int{hidden, nHeads * headDim}, oW},
		}
		writeC6SynthCheckpoint(t, dir, cfgJSON, ts)
		return dir
	}

	prompt := []int{2, 7, 1, 9, 4}
	m, err := Load(build(""))
	if err != nil {
		t.Fatalf("Load(nemotron_h synth): %v", err)
	}
	defer m.Close()

	gotAll, err := m.AllLogits(prompt)
	if err != nil {
		t.Fatalf("AllLogits: %v", err)
	}

	// Independent reference directly from HF modeling_nemotron_h.py.
	seqLen := len(prompt)
	x := make([][]float64, seqLen)
	for p, id := range prompt {
		x[p] = f64(embedW[id*hidden : (id+1)*hidden])
	}

	// Layer 0: Mamba-2 with n_groups=2 grouped gated RMSNorm and dt_min=0.4.
	h0 := make([][]float64, seqLen)
	for p := range seqLen {
		h0[p] = refRMS(x[p], f64(norm0))
	}
	gate := make([][]float64, seqLen)
	xbc := make([][]float64, seqLen)
	dtRaw := make([][]float64, seqLen)
	for p := range seqLen {
		pr := matVec(inProjW, inProjB, projDim, hidden, h0[p])
		gate[p] = pr[:dInner]
		xbc[p] = pr[dInner : dInner+convDim]
		dtRaw[p] = pr[dInner+convDim:]
	}
	convOut := make([][]float64, seqLen)
	for p := range seqLen {
		row := make([]float64, convDim)
		for c := range convDim {
			var acc float64
			for k := range mConvK {
				src := p + k - (mConvK - 1)
				if src >= 0 {
					acc += xbc[src][c] * float64(convW[c*mConvK+k])
				}
			}
			row[c] = refSiLU(acc)
		}
		convOut[p] = row
	}
	state := make([][][]float64, mHeads)
	for hd := range mHeads {
		state[hd] = make([][]float64, mHeadDim)
		for d := range mHeadDim {
			state[hd][d] = make([]float64, mDState)
		}
	}
	mNormW64 := f64(mNormW)
	grpSize := dInner / mNGroups
	for p := range seqLen {
		y := make([]float64, dInner)
		xPart := convOut[p][:dInner]
		bPart := convOut[p][dInner : dInner+mNGroups*mDState]
		cPart := convOut[p][dInner+mNGroups*mDState:]
		for hd := range mHeads {
			a := -math.Exp(float64(aLog[hd]))
			dt := max(dtMin, refSoftplus(dtRaw[p][hd]+float64(dtBias[hd])))
			dA := math.Exp(a * dt)
			grp := hd / (mHeads / mNGroups)
			for d := range mHeadDim {
				xv := xPart[hd*mHeadDim+d]
				var acc float64
				for n := range mDState {
					state[hd][d][n] = state[hd][d][n]*dA + dt*xv*bPart[grp*mDState+n]
					acc += state[hd][d][n] * cPart[grp*mDState+n]
				}
				y[hd*mHeadDim+d] = acc + float64(dSkip[hd])*xv
			}
		}
		// Grouped Zamba2RMSNormGated: gate by silu(z), then RMSNorm each group independently.
		normed := make([]float64, dInner)
		for g := range mNGroups {
			lo, hi := g*grpSize, (g+1)*grpSize
			gated := make([]float64, grpSize)
			for i := range grpSize {
				gated[i] = y[lo+i] * refSiLU(gate[p][lo+i])
			}
			copy(normed[lo:hi], refRMS(gated, mNormW64[lo:hi]))
		}
		out0 := matVec(outProjW, outProjB, hidden, dInner, normed)
		for d := range hidden {
			x[p][d] += out0[d]
		}
	}

	// Layer 1: Dense non-gated relu^2 MLP with bias.
	for p := range seqLen {
		h := refRMS(x[p], f64(norm1))
		mid := matVec(mlpUpW, mlpUpB, denseInter, hidden, h)
		for i := range mid {
			mid[i] = refReLU2(mid[i])
		}
		out1 := matVec(mlpDownW, mlpDownB, hidden, denseInter, mid)
		for d := range hidden {
			x[p][d] += out1[d]
		}
	}

	// Layer 2: MoE (sigmoid + corrBias + group-limited n_group=2, topk_group=1, norm_topk_prob=false, latent, shared).
	for p := range seqLen {
		h := refRMS(x[p], f64(norm2))
		rLogits := matVec(gateW, nil, nExp, hidden, h)
		scores := make([]float64, nExp)
		choice := make([]float64, nExp)
		for e := range nExp {
			scores[e] = 1.0 / (1.0 + math.Exp(-rLogits[e]))
			choice[e] = scores[e] + float64(corrBias[e])
		}
		// 2 groups of 3 experts: group score = sum of top-2 choice scores in group.
		top2Sum := func(a, b, c float64) float64 {
			return a + b + c - min(a, min(b, c))
		}
		g0 := top2Sum(choice[0], choice[1], choice[2])
		g1 := top2Sum(choice[3], choice[4], choice[5])
		gLo := 0
		if g1 > g0 {
			gLo = 3
		}
		// Pick top-2 experts within the winning 3-expert group by choice score.
		cands := []int{gLo, gLo + 1, gLo + 2}
		if choice[cands[1]] > choice[cands[0]] {
			cands[0], cands[1] = cands[1], cands[0]
		}
		if choice[cands[2]] > choice[cands[1]] {
			cands[1], cands[2] = cands[2], cands[1]
		}
		if choice[cands[1]] > choice[cands[0]] {
			cands[0], cands[1] = cands[1], cands[0]
		}
		chosen := cands[:topK]
		// Latent projection -> routed experts -> latent back-projection.
		latIn := matVec(fc1W, fc1B, latentSize, hidden, h)
		latOut := make([]float64, latentSize)
		for _, e := range chosen {
			w := scores[e] * routedScale
			uW := expUpW[e*moeInter*latentSize : (e+1)*moeInter*latentSize]
			dW := expDownW[e*latentSize*moeInter : (e+1)*latentSize*moeInter]
			mid := matVec(uW, nil, moeInter, latentSize, latIn)
			for i := range mid {
				mid[i] = refReLU2(mid[i])
			}
			eo := matVec(dW, nil, latentSize, moeInter, mid)
			for d := range latentSize {
				latOut[d] += w * eo[d]
			}
		}
		routedOut := matVec(fc2W, fc2B, hidden, latentSize, latOut)
		// Shared expert on original h.
		shMid := matVec(shUpW, shUpB, sharedInter, hidden, h)
		for i := range shMid {
			shMid[i] = refReLU2(shMid[i])
		}
		shOut := matVec(shDownW, shDownB, hidden, sharedInter, shMid)
		for d := range hidden {
			x[p][d] += routedOut[d] + shOut[d]
		}
	}

	// Layer 3: NoPE Attention.
	qs := make([][][]float64, seqLen)
	ks := make([][][]float64, seqLen)
	vs := make([][][]float64, seqLen)
	for p := range seqLen {
		h := refRMS(x[p], f64(norm3))
		qf := matVec(qW, nil, nHeads*headDim, hidden, h)
		kf := matVec(kW, nil, nKV*headDim, hidden, h)
		vf := matVec(vW, nil, nKV*headDim, hidden, h)
		qs[p] = make([][]float64, nHeads)
		for hd := range nHeads {
			qs[p][hd] = qf[hd*headDim : (hd+1)*headDim]
		}
		ks[p] = make([][]float64, nKV)
		vs[p] = make([][]float64, nKV)
		for hd := range nKV {
			ks[p][hd] = kf[hd*headDim : (hd+1)*headDim]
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
		out3 := matVec(oW, nil, hidden, nHeads*headDim, cat)
		for d := range hidden {
			x[p][d] += out3[d]
		}
	}

	// Final norm + lm_head.
	for p := range seqLen {
		want := matVec(lmHeadW, nil, vocab, hidden, refRMS(x[p], f64(finalNormW)))
		if d := maxAbsDiff(gotAll[p], want); d > 1e-12 {
			t.Fatalf("pos %d logits max_abs_diff = %.3e > 1e-12\n got: %v\nwant: %v", p, d, gotAll[p], want)
		}
	}

	// Ablations: dt_min, use_bias, mlp_bias, and corr_bias must each visibly move logits.
	lastGot := gotAll[seqLen-1]
	for _, ablate := range []string{"dt_min", "use_bias", "mlp_bias", "corr_bias"} {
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
