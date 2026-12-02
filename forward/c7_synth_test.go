package forward

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/internal/fmath"
)

// TestSyntheticDeepSeekV2EndToEnd exercises DeepSeek V2 (not yet anchored
// against a committed HF golden) end-to-end and verifies every logit against an
// independent reference calculation written directly from HF's
// modeling_deepseek_v2.py:
//   - direct q_proj (q_lora_rank: null)
//   - compressed KV latent with kv_a_layernorm (fixed eps=1e-6 while rms_norm_eps=1e-5)
//   - complex-form pairwise RoPE with YaRN (factor=4, mscale=1.0, mscale_all_dim=0.707)
//   - separate v_head_dim != qk_head_dim and separate qk_nope_head_dim / qk_rope_head_dim
//   - layer 0 dense MLP (first_k_dense_replace=1) and layer 1 DeepSeekV2Moe
//   - softmax group_limited_greedy (group score = max per group, distinct from V3 top-2 sum)
//   - norm_topk_prob ignored by V2 even when config sets norm_topk_prob=true
//   - routed_scaling_factor and ungated shared experts (n_shared_experts=2)
func TestSyntheticDeepSeekV2EndToEnd(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(701, 702))

	const (
		vocab       = 12
		hidden      = 8
		denseInter  = 10
		moeInter    = 6
		nShared     = 2
		sharedInter = moeInter * nShared
		nHeads      = 2
		kvRank      = 6
		qkNope      = 4
		qkRope      = 4
		qkHeadDim   = qkNope + qkRope
		vHeadDim    = 6 // intentionally != qkHeadDim (8) and != qkNope (4)
		nExp        = 4
		topK        = 2
		nGroup      = 2
		topKGroup   = 1
		rmsEps      = 1e-5 // deliberately differs from MLA latent norm eps 1e-6
		routedScale = 1.75
		ropeTheta   = 10000.0
		yarnFactor  = 4.0
		yarnOrigPos = 16
		yarnMScale  = 1.0
		yarnMAllDim = 0.707
	)

	// Shared independent linear/norm helpers using exact float64 arithmetic.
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
	refMLP := func(x []float64, gW, uW, dW []float32, inter int) []float64 {
		g := matVec(gW, inter, hidden, x)
		u := matVec(uW, inter, hidden, x)
		mid := make([]float64, inter)
		for i := range inter {
			mid[i] = (g[i] / (1.0 + math.Exp(-g[i]))) * u[i]
		}
		return matVec(dW, hidden, inter, mid)
	}

	// Build weights for a 2-layer DeepSeek V2 checkpoint: layer 0 dense, layer 1 MoE.
	embedW := randF32(rng, vocab*hidden, 0.4, 0.3)
	lmHeadW := randF32(rng, vocab*hidden, 0, 0.4)
	finalNormW := randF32(rng, hidden, 1.0, 0.2)

	type layerW struct {
		inNorm, postNorm []float32
		qProj, kvA, kvB  []float32
		kvANorm          []float32
		oProj            []float32
		// Dense MLP (layer 0)
		gate, up, down []float32
		// MoE (layer 1)
		router        []float32
		shG, shU, shD []float32
		eG, eU, eD    [][]float32
	}
	lw := make([]layerW, 2)
	for l := range 2 {
		lw[l] = layerW{
			inNorm:   randF32(rng, hidden, 1.0, 0.2),
			postNorm: randF32(rng, hidden, 1.0, 0.2),
			qProj:    randF32(rng, nHeads*qkHeadDim*hidden, 0, 0.35),
			kvA:      randF32(rng, (kvRank+qkRope)*hidden, 0, 0.35),
			kvANorm:  randF32(rng, kvRank, 1.0, 0.2),
			kvB:      randF32(rng, nHeads*(qkNope+vHeadDim)*kvRank, 0, 0.35),
			oProj:    randF32(rng, hidden*nHeads*vHeadDim, 0, 0.35),
		}
	}
	lw[0].gate = randF32(rng, denseInter*hidden, 0, 0.3)
	lw[0].up = randF32(rng, denseInter*hidden, 0, 0.3)
	lw[0].down = randF32(rng, hidden*denseInter, 0, 0.3)

	// Design router weights so for positive sum(mh) around 1..2:
	//   group 0 logits ~ [+0.35, -4.0] -> max ~ exp(0.35)=1.42 > 1.0 (wins V2 max-per-group)
	//   group 1 logits ~ [0.0, 0.0]    -> top-2 sum = 2.0 > 1.44 (would win V3 top-2 sum)
	lw[1].router = make([]float32, nExp*hidden)
	for d := range hidden {
		lw[1].router[0*hidden+d] = 0.05
		lw[1].router[1*hidden+d] = -1.5
		lw[1].router[2*hidden+d] = 0.0
		lw[1].router[3*hidden+d] = 0.0
	}
	lw[1].shG = randF32(rng, sharedInter*hidden, 0, 0.3)
	lw[1].shU = randF32(rng, sharedInter*hidden, 0, 0.3)
	lw[1].shD = randF32(rng, hidden*sharedInter, 0, 0.3)
	lw[1].eG = make([][]float32, nExp)
	lw[1].eU = make([][]float32, nExp)
	lw[1].eD = make([][]float32, nExp)
	for e := range nExp {
		sc := 0.25 * float64(e+1)
		lw[1].eG[e] = randF32(rng, moeInter*hidden, 0, sc)
		lw[1].eU[e] = randF32(rng, moeInter*hidden, 0, sc)
		lw[1].eD[e] = randF32(rng, hidden*moeInter, 0, sc)
	}

	ts := []c6SynthTensor{
		{"model.embed_tokens.weight", []int{vocab, hidden}, embedW},
		{"lm_head.weight", []int{vocab, hidden}, lmHeadW},
		{"model.norm.weight", []int{hidden}, finalNormW},
	}
	for l := range 2 {
		pfx := fmt.Sprintf("model.layers.%d.", l)
		ts = append(ts,
			c6SynthTensor{pfx + "input_layernorm.weight", []int{hidden}, lw[l].inNorm},
			c6SynthTensor{pfx + "post_attention_layernorm.weight", []int{hidden}, lw[l].postNorm},
			c6SynthTensor{pfx + "self_attn.q_proj.weight", []int{nHeads * qkHeadDim, hidden}, lw[l].qProj},
			c6SynthTensor{pfx + "self_attn.kv_a_proj_with_mqa.weight", []int{kvRank + qkRope, hidden}, lw[l].kvA},
			c6SynthTensor{pfx + "self_attn.kv_a_layernorm.weight", []int{kvRank}, lw[l].kvANorm},
			c6SynthTensor{pfx + "self_attn.kv_b_proj.weight", []int{nHeads * (qkNope + vHeadDim), kvRank}, lw[l].kvB},
			c6SynthTensor{pfx + "self_attn.o_proj.weight", []int{hidden, nHeads * vHeadDim}, lw[l].oProj},
		)
	}
	ts = append(ts,
		c6SynthTensor{"model.layers.0.mlp.gate_proj.weight", []int{denseInter, hidden}, lw[0].gate},
		c6SynthTensor{"model.layers.0.mlp.up_proj.weight", []int{denseInter, hidden}, lw[0].up},
		c6SynthTensor{"model.layers.0.mlp.down_proj.weight", []int{hidden, denseInter}, lw[0].down},
		c6SynthTensor{"model.layers.1.mlp.gate.weight", []int{nExp, hidden}, lw[1].router},
		c6SynthTensor{"model.layers.1.mlp.shared_experts.gate_proj.weight", []int{sharedInter, hidden}, lw[1].shG},
		c6SynthTensor{"model.layers.1.mlp.shared_experts.up_proj.weight", []int{sharedInter, hidden}, lw[1].shU},
		c6SynthTensor{"model.layers.1.mlp.shared_experts.down_proj.weight", []int{hidden, sharedInter}, lw[1].shD},
	)
	for e := range nExp {
		ep := fmt.Sprintf("model.layers.1.mlp.experts.%d.", e)
		ts = append(ts,
			c6SynthTensor{ep + "gate_proj.weight", []int{moeInter, hidden}, lw[1].eG[e]},
			c6SynthTensor{ep + "up_proj.weight", []int{moeInter, hidden}, lw[1].eU[e]},
			c6SynthTensor{ep + "down_proj.weight", []int{hidden, moeInter}, lw[1].eD[e]},
		)
	}

	cfgJSON := fmt.Sprintf(`{
		"model_type": "deepseek_v2",
		"vocab_size": %d, "hidden_size": %d, "intermediate_size": %d, "moe_intermediate_size": %d,
		"num_hidden_layers": 2, "first_k_dense_replace": 1,
		"num_attention_heads": %d, "num_key_value_heads": %d,
		"q_lora_rank": null, "kv_lora_rank": %d,
		"qk_nope_head_dim": %d, "qk_rope_head_dim": %d, "v_head_dim": %d,
		"n_routed_experts": %d, "n_shared_experts": %d, "num_experts_per_tok": %d,
		"topk_method": "group_limited_greedy", "n_group": %d, "topk_group": %d,
		"routed_scaling_factor": %g, "norm_topk_prob": true,
		"rms_norm_eps": %g, "max_position_embeddings": 64, "tie_word_embeddings": false,
		"rope_parameters": {
			"rope_type": "yarn",
			"rope_theta": %g,
			"factor": %g,
			"original_max_position_embeddings": %d,
			"beta_fast": 32,
			"beta_slow": 1,
			"mscale": %g,
			"mscale_all_dim": %g,
			"truncate": true
		}
	}`, vocab, hidden, denseInter, moeInter, nHeads, nHeads, kvRank, qkNope, qkRope, vHeadDim,
		nExp, nShared, topK, nGroup, topKGroup, routedScale, rmsEps,
		ropeTheta, yarnFactor, yarnOrigPos, yarnMScale, yarnMAllDim)

	dir := t.TempDir()
	writeC6SynthCheckpoint(t, dir, cfgJSON, ts)
	m, err := Load(dir)
	if err != nil {
		t.Fatalf("Load(deepseek_v2): %v", err)
	}
	defer m.Close()

	prompt := []int{1, 4, 7, 10}
	got, err := m.LastLogits(prompt)
	if err != nil {
		t.Fatalf("LastLogits: %v", err)
	}

	// Independent reference calculation of DeepSeek V2 forward pass.
	getMScale := func(scale, ms float64) float64 {
		if scale <= 1 {
			return 1.0
		}
		return 0.1*ms*math.Log(scale) + 1.0
	}
	ropeAttnFactor := getMScale(yarnFactor, yarnMScale) / getMScale(yarnFactor, yarnMAllDim)
	mAll := getMScale(yarnFactor, yarnMAllDim)
	attnScale := (1.0 / math.Sqrt(float64(qkHeadDim))) * mAll * mAll

	// Independent YaRN inverse frequencies over dim = qkRope.
	findCorr := func(nRot float64) float64 {
		return (float64(qkRope) * math.Log(float64(yarnOrigPos)/(nRot*2*math.Pi))) / (2 * math.Log(ropeTheta))
	}
	low := max(math.Floor(findCorr(32)), 0)
	high := min(math.Ceil(findCorr(1)), float64(qkRope)-1)
	if low == high {
		high += 0.001
	}
	invFreq := make([]float64, qkRope/2)
	for i := range qkRope / 2 {
		pf := math.Pow(ropeTheta, float64(2*i)/float64(qkRope))
		ramp := min(max((float64(i)-low)/(high-low), 0), 1)
		extrap := 1.0 - ramp
		invFreq[i] = (1.0/(yarnFactor*pf))*(1.0-extrap) + (1.0/pf)*extrap
	}
	// Complex-form pairwise rotation (modeling_deepseek_v2.py apply_rotary_emb).
	rotComplex := func(v []float64, pos int) []float64 {
		out := make([]float64, len(v))
		for i := range len(v) / 2 {
			ang := float64(pos) * invFreq[i]
			c := math.Cos(ang) * ropeAttnFactor
			s := math.Sin(ang) * ropeAttnFactor
			out[2*i] = v[2*i]*c - v[2*i+1]*s
			out[2*i+1] = v[2*i+1]*c + v[2*i]*s
		}
		return out
	}

	seqLen := len(prompt)
	x := make([][]float64, seqLen)
	for p, id := range prompt {
		x[p] = f64(embedW[id*hidden : (id+1)*hidden])
	}

	var lastLayer1MoEIn []float64
	for l := range 2 {
		w := lw[l]
		h := make([][]float64, seqLen)
		for p := range seqLen {
			h[p] = refRMS(x[p], f64(w.inNorm), rmsEps)
		}
		qs := make([][][]float64, seqLen)
		ks := make([][][]float64, seqLen)
		vs := make([][][]float64, seqLen)
		for p := range seqLen {
			qFlat := matVec(w.qProj, nHeads*qkHeadDim, hidden, h[p])
			qs[p] = make([][]float64, nHeads)
			for hd := range nHeads {
				qHead := qFlat[hd*qkHeadDim : (hd+1)*qkHeadDim]
				qRot := rotComplex(qHead[qkNope:], p)
				qs[p][hd] = append(append([]float64(nil), qHead[:qkNope]...), qRot...)
			}
			kvComp := matVec(w.kvA, kvRank+qkRope, hidden, h[p])
			kvLat := refRMS(kvComp[:kvRank], f64(w.kvANorm), 1e-6)
			kRot := rotComplex(kvComp[kvRank:], p)
			kvExp := matVec(w.kvB, nHeads*(qkNope+vHeadDim), kvRank, kvLat)
			ks[p] = make([][]float64, nHeads)
			vs[p] = make([][]float64, nHeads)
			for hd := range nHeads {
				seg := kvExp[hd*(qkNope+vHeadDim) : (hd+1)*(qkNope+vHeadDim)]
				ks[p][hd] = append(append([]float64(nil), seg[:qkNope]...), kRot...)
				vs[p][hd] = append([]float64(nil), seg[qkNope:]...)
			}
		}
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
					scores[k] = s * attnScale
					mVal = max(mVal, scores[k])
				}
				var sum float64
				for k := range scores {
					scores[k] = math.Exp(scores[k] - mVal)
					sum += scores[k]
				}
				for k := range scores {
					wgt := scores[k] / sum
					for d := range vHeadDim {
						cat[hd*vHeadDim+d] += wgt * vs[k][hd][d]
					}
				}
			}
			attnOut := matVec(w.oProj, hidden, nHeads*vHeadDim, cat)
			for d := range hidden {
				x[p][d] += attnOut[d]
			}
		}

		// MLP or DeepSeekV2Moe.
		for p := range seqLen {
			mh := refRMS(x[p], f64(w.postNorm), rmsEps)
			var delta []float64
			if l == 0 {
				delta = refMLP(mh, w.gate, w.up, w.down, denseInter)
			} else {
				if p == seqLen-1 {
					lastLayer1MoEIn = mh
				}
				logits := matVec(w.router, nExp, hidden, mh)
				mVal := slices.Max(logits)
				probs := make([]float64, nExp)
				var sum float64
				for e, v := range logits {
					probs[e] = math.Exp(v - mVal)
					sum += probs[e]
				}
				for e := range probs {
					probs[e] /= sum
				}
				// V2 group_limited_greedy: score each group by max(probs in group).
				g0 := max(probs[0], probs[1])
				g1 := max(probs[2], probs[3])
				chosen := []int{0, 1}
				if g1 > g0 {
					chosen = []int{2, 3}
				}
				// Unnormalized softmax weights * routed_scaling_factor (V2 ignores norm_topk_prob).
				delta = refMLP(mh, w.shG, w.shU, w.shD, sharedInter)
				for _, e := range chosen {
					eo := refMLP(mh, w.eG[e], w.eU[e], w.eD[e], moeInter)
					wgt := probs[e] * routedScale
					for d := range hidden {
						delta[d] += eo[d] * wgt
					}
				}
			}
			for d := range hidden {
				x[p][d] += delta[d]
			}
		}
	}
	want := matVec(lmHeadW, vocab, hidden, refRMS(x[seqLen-1], f64(finalNormW), rmsEps))

	if d := maxAbsDiff(got, want); d > 1e-12 {
		t.Fatalf("DeepSeek V2 synthetic forward max_abs_diff = %.3e > 1e-12\n got: %v\nwant: %v", d, got, want)
	}

	// Verify groupTopK=1 (V2 max-per-group) vs groupTopK=2 (V3 top-2 sum)
	// actually picks different groups on the layer-1 router logits!
	rLogits := [][]float64{matVec(lw[1].router, nExp, hidden, lastLayer1MoEIn)}
	_, idxMax := routeTokens(rLogits, moeRouterSpec{
		router:    config.RouterSoftmax,
		topK:      2,
		numGroups: 2,
		topKGroup: 1,
		groupTopK: 1,
	})
	_, idxTop2 := routeTokens(rLogits, moeRouterSpec{
		router:    config.RouterSoftmax,
		topK:      2,
		numGroups: 2,
		topKGroup: 1,
		groupTopK: 2,
	})
	if slices.Equal(idxMax[0], idxTop2[0]) {
		t.Fatalf("expected V2 max-per-group %v to differ from top-2-sum %v (logits=%v)", idxMax[0], idxTop2[0], rLogits[0])
	}
}

// TestSyntheticDeepSeekV2YaRNMScale verifies YaRN's mscale and mscale_all_dim
// interactions for MLA:
//   - mscale == mscale_all_dim (e.g. DeepSeek-V2-Lite): ropeAttnFactor == 1.0
//     and AttentionScale == qkHeadDim^(-0.5) * yarnMScale(factor, mscale_all_dim)^2.
//   - mscale != mscale_all_dim: ropeAttnFactor == yarnMScale(factor, mscale) /
//     yarnMScale(factor, mscale_all_dim) and AttentionScale uses mscale_all_dim^2.
func TestSyntheticDeepSeekV2YaRNMScale(t *testing.T) {
	t.Parallel()

	check := func(name string, mscale, mscaleAllDim float64) {
		t.Helper()
		raw := fmt.Sprintf(`{
			"model_type": "deepseek_v2",
			"vocab_size": 32, "hidden_size": 16, "intermediate_size": 32,
			"num_hidden_layers": 1, "num_attention_heads": 2,
			"q_lora_rank": null, "kv_lora_rank": 8,
			"qk_nope_head_dim": 8, "qk_rope_head_dim": 4, "v_head_dim": 8,
			"n_routed_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 16,
			"max_position_embeddings": 163840,
			"rope_scaling": {
				"type": "yarn", "factor": 40.0,
				"original_max_position_embeddings": 4096,
				"mscale": %g, "mscale_all_dim": %g
			}
		}`, mscale, mscaleAllDim)
		cfg, err := config.Parse([]byte(raw))
		if err != nil {
			t.Fatalf("%s: Parse: %v", name, err)
		}
		inv, attnFactor := yarnInvFreq(cfg.MLA.QKRopeHeadDim, cfg.Layers[0].RoPE)
		if len(inv) != 2 {
			t.Fatalf("%s: len(inv) = %d, want 2", name, len(inv))
		}
		wantMS := float64(0.1*mscale*fmath.Log(40.0)) + 1.0
		wantAll := float64(0.1*mscaleAllDim*fmath.Log(40.0)) + 1.0
		wantRopeAF := wantMS / wantAll
		wantScale := (1.0 / math.Sqrt(12.0)) * wantAll * wantAll
		if math.Abs(attnFactor-wantRopeAF) > 1e-14 {
			t.Errorf("%s: ropeAttnFactor = %.16g, want %.16g", name, attnFactor, wantRopeAF)
		}
		if math.Abs(cfg.AttentionScale-wantScale) > 1e-14 {
			t.Errorf("%s: AttentionScale = %.16g, want %.16g", name, cfg.AttentionScale, wantScale)
		}
	}
	check("equal_mscale", 0.707, 0.707)
	check("asymmetric_mscale", 1.2, 0.707)
}

// TestSyntheticDeepSeekV3DirectQNonInterleaveAndBias exercises DeepSeek V3
// paths not present in deepseek-tiny or kimi-tiny:
//   - direct q_proj (q_lora_rank: null, as in Moonlight-16B)
//   - rope_interleave: false (NeoX rotate_half) vs true (interleaved-to-half-split)
//   - attention_bias: true (kv_a_proj_with_mqa.bias + o_proj.bias)
//   - norm_topk_prob: false
//   - 3D-stacked expert weights bit-identical to per-expert weights
func TestSyntheticDeepSeekV3DirectQNonInterleaveAndBias(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(703, 704))

	const (
		vocab       = 10
		hidden      = 8
		moeInter    = 6
		nHeads      = 2
		kvRank      = 6
		qkNope      = 4
		qkRope      = 4
		qkHeadDim   = qkNope + qkRope
		vHeadDim    = 6
		nExp        = 4
		topK        = 2
		routedScale = 2.0
	)

	embedW := randF32(rng, vocab*hidden, 0, 0.5)
	lmHeadW := randF32(rng, vocab*hidden, 0, 0.4)
	finalNormW := randF32(rng, hidden, 1.0, 0.2)
	inNormW := randF32(rng, hidden, 1.0, 0.2)
	postNormW := randF32(rng, hidden, 1.0, 0.2)
	qProjW := randF32(rng, nHeads*qkHeadDim*hidden, 0, 0.35)
	kvAW := randF32(rng, (kvRank+qkRope)*hidden, 0, 0.35)
	kvAB := randF32(rng, kvRank+qkRope, 0, 0.2)
	kvANormW := randF32(rng, kvRank, 1.0, 0.2)
	kvBW := randF32(rng, nHeads*(qkNope+vHeadDim)*kvRank, 0, 0.35)
	oProjW := randF32(rng, hidden*nHeads*vHeadDim, 0, 0.35)
	oProjB := randF32(rng, hidden, 0, 0.2)
	routerW := randF32(rng, nExp*hidden, 0, 0.4)
	corrBias := randF32(rng, nExp, 0, 0.5)
	shG := randF32(rng, moeInter*hidden, 0, 0.3)
	shU := randF32(rng, moeInter*hidden, 0, 0.3)
	shD := randF32(rng, hidden*moeInter, 0, 0.3)
	eG := make([][]float32, nExp)
	eU := make([][]float32, nExp)
	eD := make([][]float32, nExp)
	for e := range nExp {
		eG[e] = randF32(rng, moeInter*hidden, 0, 0.3)
		eU[e] = randF32(rng, moeInter*hidden, 0, 0.3)
		eD[e] = randF32(rng, hidden*moeInter, 0, 0.3)
	}

	build := func(ropeInterleave, stacked, normTopK, attnBias bool) string {
		dir := t.TempDir()
		cfgJSON := fmt.Sprintf(`{
			"model_type": "deepseek_v3",
			"vocab_size": %d, "hidden_size": %d, "intermediate_size": 16, "moe_intermediate_size": %d,
			"num_hidden_layers": 1, "first_k_dense_replace": 0,
			"num_attention_heads": %d, "num_key_value_heads": %d,
			"q_lora_rank": null, "kv_lora_rank": %d,
			"qk_nope_head_dim": %d, "qk_rope_head_dim": %d, "v_head_dim": %d,
			"n_routed_experts": %d, "n_shared_experts": 1, "num_experts_per_tok": %d,
			"n_group": 2, "topk_group": 1, "routed_scaling_factor": %g,
			"norm_topk_prob": %v, "rope_interleave": %v, "attention_bias": %v,
			"rms_norm_eps": 1e-6, "max_position_embeddings": 32, "tie_word_embeddings": false,
			"rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}
		}`, vocab, hidden, moeInter, nHeads, nHeads, kvRank, qkNope, qkRope, vHeadDim,
			nExp, topK, routedScale, normTopK, ropeInterleave, attnBias)
		ts := []c6SynthTensor{
			{"model.embed_tokens.weight", []int{vocab, hidden}, embedW},
			{"lm_head.weight", []int{vocab, hidden}, lmHeadW},
			{"model.norm.weight", []int{hidden}, finalNormW},
			{"model.layers.0.input_layernorm.weight", []int{hidden}, inNormW},
			{"model.layers.0.post_attention_layernorm.weight", []int{hidden}, postNormW},
			{"model.layers.0.self_attn.q_proj.weight", []int{nHeads * qkHeadDim, hidden}, qProjW},
			{"model.layers.0.self_attn.kv_a_proj_with_mqa.weight", []int{kvRank + qkRope, hidden}, kvAW},
			{"model.layers.0.self_attn.kv_a_layernorm.weight", []int{kvRank}, kvANormW},
			{"model.layers.0.self_attn.kv_b_proj.weight", []int{nHeads * (qkNope + vHeadDim), kvRank}, kvBW},
			{"model.layers.0.self_attn.o_proj.weight", []int{hidden, nHeads * vHeadDim}, oProjW},
			{"model.layers.0.mlp.gate.weight", []int{nExp, hidden}, routerW},
			{"model.layers.0.mlp.gate.e_score_correction_bias", []int{nExp}, corrBias},
			{"model.layers.0.mlp.shared_experts.gate_proj.weight", []int{moeInter, hidden}, shG},
			{"model.layers.0.mlp.shared_experts.up_proj.weight", []int{moeInter, hidden}, shU},
			{"model.layers.0.mlp.shared_experts.down_proj.weight", []int{hidden, moeInter}, shD},
		}
		if attnBias {
			ts = append(ts,
				c6SynthTensor{"model.layers.0.self_attn.kv_a_proj_with_mqa.bias", []int{kvRank + qkRope}, kvAB},
				c6SynthTensor{"model.layers.0.self_attn.o_proj.bias", []int{hidden}, oProjB},
			)
		}
		if stacked {
			gu := make([]float32, 0, nExp*2*moeInter*hidden)
			dn := make([]float32, 0, nExp*hidden*moeInter)
			for e := range nExp {
				gu = append(gu, eG[e]...)
				gu = append(gu, eU[e]...)
				dn = append(dn, eD[e]...)
			}
			ts = append(ts,
				c6SynthTensor{"model.layers.0.mlp.experts.gate_up_proj", []int{nExp, 2 * moeInter, hidden}, gu},
				c6SynthTensor{"model.layers.0.mlp.experts.down_proj", []int{nExp, hidden, moeInter}, dn},
			)
		} else {
			for e := range nExp {
				ep := fmt.Sprintf("model.layers.0.mlp.experts.%d.", e)
				ts = append(ts,
					c6SynthTensor{ep + "gate_proj.weight", []int{moeInter, hidden}, eG[e]},
					c6SynthTensor{ep + "up_proj.weight", []int{moeInter, hidden}, eU[e]},
					c6SynthTensor{ep + "down_proj.weight", []int{hidden, moeInter}, eD[e]},
				)
			}
		}
		writeC6SynthCheckpoint(t, dir, cfgJSON, ts)
		return dir
	}

	mNeoX, err := Load(build(false, false, false, true))
	if err != nil {
		t.Fatalf("Load(neox): %v", err)
	}
	defer mNeoX.Close()
	mStacked, err := Load(build(false, true, false, true))
	if err != nil {
		t.Fatalf("Load(stacked): %v", err)
	}
	defer mStacked.Close()
	mInter, err := Load(build(true, false, false, true))
	if err != nil {
		t.Fatalf("Load(interleave): %v", err)
	}
	defer mInter.Close()
	mNorm, err := Load(build(false, false, true, true))
	if err != nil {
		t.Fatalf("Load(norm): %v", err)
	}
	defer mNorm.Close()
	mNoBias, err := Load(build(false, false, false, false))
	if err != nil {
		t.Fatalf("Load(noBias): %v", err)
	}
	defer mNoBias.Close()

	ids := []int{0, 3, 6, 9}
	lNeoX, err := mNeoX.LastLogits(ids)
	if err != nil {
		t.Fatal(err)
	}
	lStacked, err := mStacked.LastLogits(ids)
	if err != nil {
		t.Fatal(err)
	}
	lInter, err := mInter.LastLogits(ids)
	if err != nil {
		t.Fatal(err)
	}
	lNorm, err := mNorm.LastLogits(ids)
	if err != nil {
		t.Fatal(err)
	}
	lNoBias, err := mNoBias.LastLogits(ids)
	if err != nil {
		t.Fatal(err)
	}

	// 1. 3D-stacked experts must be bit-identical to per-expert weights.
	for i := range lNeoX {
		if math.Float64bits(lNeoX[i]) != math.Float64bits(lStacked[i]) {
			t.Fatalf("stacked vs per-expert mismatch at %d: %g vs %g", i, lNeoX[i], lStacked[i])
		}
	}
	// 2. rope_interleave=false vs true, norm_topk_prob=false vs true, and attention_bias=true vs false must visibly differ.
	if d := maxAbsDiff(lNeoX, lInter); d < 1e-4 {
		t.Fatalf("rope_interleave false vs true diff = %.3e < 1e-4", d)
	}
	if d := maxAbsDiff(lNeoX, lNorm); d < 1e-4 {
		t.Fatalf("norm_topk_prob false vs true diff = %.3e < 1e-4", d)
	}
	if d := maxAbsDiff(lNeoX, lNoBias); d < 1e-4 {
		t.Fatalf("attention_bias true vs false diff = %.3e < 1e-4", d)
	}

	// 3. Independent check of applyRoPEInterleave output ordering vs HF's
	// cat([x[0::2]*c - x[1::2]*s, x[1::2]*c + x[0::2]*s]).
	vec := []float64{1.0, 2.0, 3.0, 4.0, 5.0, 6.0}
	inv := ropeInvFreq(6, 10000.0)
	gotRot := append([]float64(nil), vec...)
	applyRoPEInterleave(gotRot, 1, 6, [3]int{7, 7, 7}, inv, 1.25)
	wantRot := make([]float64, 6)
	for i := range 3 {
		ang := 7.0 * inv[i]
		c := math.Cos(ang) * 1.25
		s := math.Sin(ang) * 1.25
		wantRot[i] = vec[2*i]*c - vec[2*i+1]*s
		wantRot[i+3] = vec[2*i+1]*c + vec[2*i]*s
	}
	if d := maxAbsDiff(gotRot, wantRot); d > 1e-13 {
		t.Fatalf("applyRoPEInterleave max_abs_diff = %.3e\n got: %v\nwant: %v", d, gotRot, wantRot)
	}
}
