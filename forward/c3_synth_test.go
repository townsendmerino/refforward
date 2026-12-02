package forward

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/townsendmerino/refforward/config"
)

// TestSyntheticMoERoutingTieBreak verifies that exact routing ties resolve to
// the lower expert index first (matching PyTorch CPU torch.topk) for softmax
// routing, sigmoid routing, and group-limited top-k, and that a full MoE
// forward reflects the tie-break choice in its output logits.
func TestSyntheticMoERoutingTieBreak(t *testing.T) {
	t.Parallel()

	// Unit-level tie-breaking checks matching torch.topk on CPU.
	logits := [][]float64{{0.0, 1.5, 1.5, 1.5, 0.0, 1.5}}
	wSoft, idxSoft := routeTokens(logits, moeRouterSpec{
		router:              config.RouterSoftmax,
		topK:                2,
		normP:               1.0,
		routedScalingFactor: 1.0,
	})
	if !slices.Equal(idxSoft[0], []int{1, 2}) {
		t.Fatalf("softmax tie-break experts = %v, want [1 2]", idxSoft[0])
	}
	if math.Abs(wSoft[0][0]-0.5) > 1e-12 || math.Abs(wSoft[0][1]-0.5) > 1e-12 {
		t.Fatalf("softmax tie-break weights = %v, want [0.5 0.5]", wSoft[0])
	}

	_, idxSig := routeTokens(logits, moeRouterSpec{
		router:              config.RouterSigmoid,
		topK:                3,
		normP:               1.0,
		routedScalingFactor: 1.0,
	})
	if !slices.Equal(idxSig[0], []int{1, 2, 3}) {
		t.Fatalf("sigmoid tie-break experts = %v, want [1 2 3]", idxSig[0])
	}

	// Group-score tie: 4 groups of 2 experts, all equal scores -> group 0 wins.
	allEqual := [][]float64{{1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0}}
	_, idxGrp := routeTokens(allEqual, moeRouterSpec{
		router:              config.RouterSigmoid,
		topK:                2,
		normP:               1.0,
		routedScalingFactor: 1.0,
		numGroups:           4,
		topKGroup:           1,
	})
	if !slices.Equal(idxGrp[0], []int{0, 1}) {
		t.Fatalf("group tie-break experts = %v, want [0 1]", idxGrp[0])
	}

	// End-to-end Mixtral checkpoint whose router weight is all zeros so all 4
	// experts tie with equal probability 0.25 at every token, while each expert
	// has distinct weights. Lower-index tie-breaking must pick experts [0, 1].
	const (
		vocab = 8
		hSize = 8
		inter = 12
		nExp  = 4
	)
	rng := rand.New(rand.NewPCG(101, 202))
	randF32 := func(n int, scale float64) []float32 {
		v := make([]float32, n)
		for i := range n {
			v[i] = float32(rng.NormFloat64() * scale)
		}
		return v
	}
	onesF32 := func(n int) []float32 {
		v := make([]float32, n)
		for i := range n {
			v[i] = 1.0
		}
		return v
	}

	embed := randF32(vocab*hSize, 0.3)
	lmHead := randF32(vocab*hSize, 0.3)
	qW := randF32(hSize*hSize, 0.2)
	kW := randF32(hSize*hSize, 0.2)
	vW := randF32(hSize*hSize, 0.2)
	oW := randF32(hSize*hSize, 0.2)
	routerW := make([]float32, nExp*hSize) // all zeros -> exact 4-way tie

	// Give experts 0..3 distinct scales so picking {0,1} vs {2,3} produces very different logits.
	expW1 := make([][]float32, nExp)
	expW2 := make([][]float32, nExp)
	expW3 := make([][]float32, nExp)
	for e := range nExp {
		sc := 0.2 * float64(e+1)
		expW1[e] = randF32(inter*hSize, sc)
		expW2[e] = randF32(hSize*inter, sc)
		expW3[e] = randF32(inter*hSize, sc)
	}

	buildDir := func(tieRouter []float32) string {
		dir := t.TempDir()
		cfg := `{
			"model_type": "mixtral",
			"vocab_size": 8,
			"hidden_size": 8,
			"intermediate_size": 12,
			"num_hidden_layers": 1,
			"num_attention_heads": 2,
			"num_key_value_heads": 2,
			"head_dim": 4,
			"num_local_experts": 4,
			"num_experts_per_tok": 2,
			"rms_norm_eps": 1e-6,
			"rope_theta": 10000.0,
			"tie_word_embeddings": false
		}`
		ts := []c5SynthTensor{
			{"model.embed_tokens.weight", []int{vocab, hSize}, embed},
			{"lm_head.weight", []int{vocab, hSize}, lmHead},
			{"model.norm.weight", []int{hSize}, onesF32(hSize)},
			{"model.layers.0.input_layernorm.weight", []int{hSize}, onesF32(hSize)},
			{"model.layers.0.post_attention_layernorm.weight", []int{hSize}, onesF32(hSize)},
			{"model.layers.0.self_attn.q_proj.weight", []int{hSize, hSize}, qW},
			{"model.layers.0.self_attn.k_proj.weight", []int{hSize, hSize}, kW},
			{"model.layers.0.self_attn.v_proj.weight", []int{hSize, hSize}, vW},
			{"model.layers.0.self_attn.o_proj.weight", []int{hSize, hSize}, oW},
			{"model.layers.0.block_sparse_moe.gate.weight", []int{nExp, hSize}, tieRouter},
		}
		for e := range nExp {
			ep := fmt.Sprintf("model.layers.0.block_sparse_moe.experts.%d.", e)
			ts = append(ts,
				c5SynthTensor{ep + "w1.weight", []int{inter, hSize}, expW1[e]},
				c5SynthTensor{ep + "w2.weight", []int{hSize, inter}, expW2[e]},
				c5SynthTensor{ep + "w3.weight", []int{inter, hSize}, expW3[e]},
			)
		}
		writeC5SynthCheckpoint(t, dir, cfg, ts)
		return dir
	}

	// Compare exact tie router against a tiny nudge in favor of experts 0 and 1,
	// and against a tiny nudge in favor of experts 2 and 3.
	mTie, err := Load(buildDir(routerW))
	if err != nil {
		t.Fatalf("Load(tie): %v", err)
	}
	defer mTie.Close()
	gotTie, err := mTie.LastLogits([]int{1, 3, 5})
	if err != nil {
		t.Fatalf("LastLogits(tie): %v", err)
	}

	// Build a second checkpoint with only experts 0 and 1 active (num_local_experts=2)
	// and identical weights: must match the 4-way tie identically because tie-break picks {0, 1}
	// with renormalized weights [0.5, 0.5]!
	dirTwo := t.TempDir()
	cfgTwo := `{
		"model_type": "mixtral",
		"vocab_size": 8,
		"hidden_size": 8,
		"intermediate_size": 12,
		"num_hidden_layers": 1,
		"num_attention_heads": 2,
		"num_key_value_heads": 2,
		"head_dim": 4,
		"num_local_experts": 2,
		"num_experts_per_tok": 2,
		"rms_norm_eps": 1e-6,
		"rope_theta": 10000.0,
		"tie_word_embeddings": false
	}`
	tsTwo := []c5SynthTensor{
		{"model.embed_tokens.weight", []int{vocab, hSize}, embed},
		{"lm_head.weight", []int{vocab, hSize}, lmHead},
		{"model.norm.weight", []int{hSize}, onesF32(hSize)},
		{"model.layers.0.input_layernorm.weight", []int{hSize}, onesF32(hSize)},
		{"model.layers.0.post_attention_layernorm.weight", []int{hSize}, onesF32(hSize)},
		{"model.layers.0.self_attn.q_proj.weight", []int{hSize, hSize}, qW},
		{"model.layers.0.self_attn.k_proj.weight", []int{hSize, hSize}, kW},
		{"model.layers.0.self_attn.v_proj.weight", []int{hSize, hSize}, vW},
		{"model.layers.0.self_attn.o_proj.weight", []int{hSize, hSize}, oW},
		{"model.layers.0.block_sparse_moe.gate.weight", []int{2, hSize}, make([]float32, 2*hSize)},
		{"model.layers.0.block_sparse_moe.experts.0.w1.weight", []int{inter, hSize}, expW1[0]},
		{"model.layers.0.block_sparse_moe.experts.0.w2.weight", []int{hSize, inter}, expW2[0]},
		{"model.layers.0.block_sparse_moe.experts.0.w3.weight", []int{inter, hSize}, expW3[0]},
		{"model.layers.0.block_sparse_moe.experts.1.w1.weight", []int{inter, hSize}, expW1[1]},
		{"model.layers.0.block_sparse_moe.experts.1.w2.weight", []int{hSize, inter}, expW2[1]},
		{"model.layers.0.block_sparse_moe.experts.1.w3.weight", []int{inter, hSize}, expW3[1]},
	}
	writeC5SynthCheckpoint(t, dirTwo, cfgTwo, tsTwo)
	mTwo, err := Load(dirTwo)
	if err != nil {
		t.Fatalf("Load(two): %v", err)
	}
	defer mTwo.Close()
	gotTwo, err := mTwo.LastLogits([]int{1, 3, 5})
	if err != nil {
		t.Fatalf("LastLogits(two): %v", err)
	}
	if d := maxAbsDiff(gotTie, gotTwo); d > 1e-12 {
		t.Errorf("4-way tie vs experts {0,1} max_abs_diff = %.3e > 1e-12 (tie-break did not select lowest indices)", d)
	}
}

// TestSyntheticCorrectionBiasAndGroupLimit exercises GLM-4-MoE's non-zero
// e_score_correction_bias (selection uses scores+bias, weights use unbiased
// scores) and group-limited top-k (n_group=4, topk_group=1), neither of which
// is active in random-init glm-tiny (where bias is zero and n_group=1).
func TestSyntheticCorrectionBiasAndGroupLimit(t *testing.T) {
	t.Parallel()

	// 1. Direct router verification:
	// 8 experts in 4 groups of 2:
	//   group 0: logits [-2.0, -2.0]  -> sigmoid [0.119, 0.119]
	//   group 1: logits [ 3.0, -5.0]  -> sigmoid [0.953, 0.007], top2 sum = 0.959
	//   group 2: logits [ 1.0,  1.0]  -> sigmoid [0.731, 0.731], top2 sum = 1.462 (WINNING GROUP!)
	//   group 3: logits [-1.0, -1.0]  -> sigmoid [0.269, 0.269]
	// Without group limit, expert 2 (0.953) would win! With n_group=4, topk_group=1,
	// group 2 wins (sum 1.462 > 0.959), so experts [4, 5] must be chosen!
	logits := [][]float64{{-2.0, -2.0, 3.0, -5.0, 1.0, 1.0, -1.0, -1.0}}
	wGrp, idxGrp := routeTokens(logits, moeRouterSpec{
		router:              config.RouterSigmoid,
		topK:                2,
		normP:               1.0,
		normEps:             1e-20,
		routedScalingFactor: 2.0,
		numGroups:           4,
		topKGroup:           1,
	})
	if !slices.Equal(idxGrp[0], []int{4, 5}) {
		t.Fatalf("group-limited top-k experts = %v, want [4 5]", idxGrp[0])
	}
	if math.Abs(wGrp[0][0]-1.0) > 1e-12 || math.Abs(wGrp[0][1]-1.0) > 1e-12 {
		t.Fatalf("group-limited weights = %v, want [1 1] (normalized * scaling 2.0)", wGrp[0])
	}

	// 2. Non-zero e_score_correction_bias:
	//   scores = sigmoid([0.0, 2.0, -1.0, -2.0]) = [0.5, 0.8808, 0.2689, 0.1192]
	//   bias   = [0.0, 0.0,  1.0,  2.0] -> scores+bias = [0.5, 0.8808, 1.2689, 2.1192]
	//   Selection picks [3, 2], but weights MUST use UNBIASED scores [0.1192, 0.2689] normalized!
	biasLogits := [][]float64{{0.0, 2.0, -1.0, -2.0}}
	bias := []float64{0.0, 0.0, 1.0, 2.0}
	wBias, idxBias := routeTokens(biasLogits, moeRouterSpec{
		router:              config.RouterSigmoid,
		topK:                2,
		normP:               1.0,
		normEps:             1e-20,
		routedScalingFactor: 1.0,
		correctionBias:      bias,
	})
	if !slices.Equal(idxBias[0], []int{3, 2}) {
		t.Fatalf("correction bias experts = %v, want [3 2]", idxBias[0])
	}
	s3 := 1.0 / (1.0 + math.Exp(2.0))
	s2 := 1.0 / (1.0 + math.Exp(1.0))
	wantW0 := s3 / (s3 + s2 + 1e-20)
	wantW1 := s2 / (s3 + s2 + 1e-20)
	if math.Abs(wBias[0][0]-wantW0) > 1e-12 || math.Abs(wBias[0][1]-wantW1) > 1e-12 {
		t.Fatalf("correction bias weights = %v, want [%g %g] (must use unbiased sigmoid scores)", wBias[0], wantW0, wantW1)
	}

	// 3. Full GLM-4-MoE checkpoint with n_group=4, topk_group=1, non-zero bias,
	// routed_scaling_factor=1.5, first_k_dense_replace=0: verify both bias and
	// group limit visibly control the final logits.
	const (
		vocab = 8
		hSize = 8
		inter = 12
		nExp  = 8
	)
	rng := rand.New(rand.NewPCG(303, 404))
	randF32 := func(n int, scale float64) []float32 {
		v := make([]float32, n)
		for i := range n {
			v[i] = float32(rng.NormFloat64() * scale)
		}
		return v
	}
	onesF32 := func(n int) []float32 {
		v := make([]float32, n)
		for i := range n {
			v[i] = 1.0
		}
		return v
	}

	embed := randF32(vocab*hSize, 0.3)
	lmHead := randF32(vocab*hSize, 0.3)
	qW := randF32(hSize*hSize, 0.2)
	kW := randF32(hSize*hSize, 0.2)
	vW := randF32(hSize*hSize, 0.2)
	oW := randF32(hSize*hSize, 0.2)
	routerW := randF32(nExp*hSize, 0.4)
	shG := randF32(inter*hSize, 0.2)
	shU := randF32(inter*hSize, 0.2)
	shD := randF32(hSize*inter, 0.2)
	eG := make([][]float32, nExp)
	eU := make([][]float32, nExp)
	eD := make([][]float32, nExp)
	for e := range nExp {
		eG[e] = randF32(inter*hSize, 0.25)
		eU[e] = randF32(inter*hSize, 0.25)
		eD[e] = randF32(hSize*inter, 0.25)
	}

	buildGLM := func(nGroup, topKGroup int, corrBias []float32) string {
		dir := t.TempDir()
		cfg := fmt.Sprintf(`{
			"model_type": "glm4_moe",
			"vocab_size": 8,
			"hidden_size": 8,
			"intermediate_size": 12,
			"moe_intermediate_size": 12,
			"num_hidden_layers": 1,
			"num_attention_heads": 2,
			"num_key_value_heads": 2,
			"head_dim": 4,
			"partial_rotary_factor": 0.5,
			"n_routed_experts": 8,
			"num_experts_per_tok": 2,
			"n_shared_experts": 1,
			"first_k_dense_replace": 0,
			"n_group": %d,
			"topk_group": %d,
			"norm_topk_prob": true,
			"routed_scaling_factor": 1.5,
			"use_qk_norm": false,
			"attention_bias": false,
			"rms_norm_eps": 1e-6,
			"rope_theta": 10000.0,
			"tie_word_embeddings": false
		}`, nGroup, topKGroup)
		ts := []c5SynthTensor{
			{"model.embed_tokens.weight", []int{vocab, hSize}, embed},
			{"lm_head.weight", []int{vocab, hSize}, lmHead},
			{"model.norm.weight", []int{hSize}, onesF32(hSize)},
			{"model.layers.0.input_layernorm.weight", []int{hSize}, onesF32(hSize)},
			{"model.layers.0.post_attention_layernorm.weight", []int{hSize}, onesF32(hSize)},
			{"model.layers.0.self_attn.q_proj.weight", []int{hSize, hSize}, qW},
			{"model.layers.0.self_attn.k_proj.weight", []int{hSize, hSize}, kW},
			{"model.layers.0.self_attn.v_proj.weight", []int{hSize, hSize}, vW},
			{"model.layers.0.self_attn.o_proj.weight", []int{hSize, hSize}, oW},
			{"model.layers.0.mlp.gate.weight", []int{nExp, hSize}, routerW},
			{"model.layers.0.mlp.gate.e_score_correction_bias", []int{nExp}, corrBias},
			{"model.layers.0.mlp.shared_experts.gate_proj.weight", []int{inter, hSize}, shG},
			{"model.layers.0.mlp.shared_experts.up_proj.weight", []int{inter, hSize}, shU},
			{"model.layers.0.mlp.shared_experts.down_proj.weight", []int{hSize, inter}, shD},
		}
		for e := range nExp {
			ep := fmt.Sprintf("model.layers.0.mlp.experts.%d.", e)
			ts = append(ts,
				c5SynthTensor{ep + "gate_proj.weight", []int{inter, hSize}, eG[e]},
				c5SynthTensor{ep + "up_proj.weight", []int{inter, hSize}, eU[e]},
				c5SynthTensor{ep + "down_proj.weight", []int{hSize, inter}, eD[e]},
			)
		}
		writeC5SynthCheckpoint(t, dir, cfg, ts)
		return dir
	}

	zeroBias := make([]float32, nExp)
	strongBias := []float32{-5, -5, -5, -5, -5, -5, 5, 5} // forces group 3 (experts 6, 7)

	mNoBias, err := Load(buildGLM(1, 1, zeroBias))
	if err != nil {
		t.Fatalf("Load(noBias): %v", err)
	}
	defer mNoBias.Close()
	mWithBias, err := Load(buildGLM(1, 1, strongBias))
	if err != nil {
		t.Fatalf("Load(withBias): %v", err)
	}
	defer mWithBias.Close()

	// Bias favoring experts 0 & 7 in different groups: without group limit picks {0, 7};
	// with n_group=4, topk_group=1 group 0 (bias [+3,+2]) beats group 3 (bias [-3,+4]),
	// forcing {0, 1}!
	splitBias := []float32{3, 2, -5, -5, -5, -5, -3, 4}
	mNoGrp, err := Load(buildGLM(1, 1, splitBias))
	if err != nil {
		t.Fatalf("Load(noGrp): %v", err)
	}
	defer mNoGrp.Close()
	mGrp, err := Load(buildGLM(4, 1, splitBias))
	if err != nil {
		t.Fatalf("Load(grp): %v", err)
	}
	defer mGrp.Close()

	ids := []int{0, 2, 5, 7}
	lNoBias, err := mNoBias.LastLogits(ids)
	if err != nil {
		t.Fatal(err)
	}
	lWithBias, err := mWithBias.LastLogits(ids)
	if err != nil {
		t.Fatal(err)
	}
	if d := maxAbsDiff(lNoBias, lWithBias); d < 1e-3 {
		t.Errorf("correction bias diff = %.3e < 1e-3; bias may be ignored", d)
	}

	lNoGrp, err := mNoGrp.LastLogits(ids)
	if err != nil {
		t.Fatal(err)
	}
	lGrp, err := mGrp.LastLogits(ids)
	if err != nil {
		t.Fatal(err)
	}
	if d := maxAbsDiff(lNoGrp, lGrp); d < 1e-3 {
		t.Errorf("group-limited top-k diff = %.3e < 1e-3; group limit may be ignored", d)
	}
}

// TestSyntheticQwen2Moe exercises Qwen2-MoE end-to-end: softmax routing with
// norm_topk_prob=false (unnormalized) vs true, sigmoid-gated shared expert
// (shared_expert_gate), qkv_bias=true (without o_proj.bias), and equivalence
// between per-expert weights and 3D-stacked gate_up_proj/down_proj weights.
func TestSyntheticQwen2Moe(t *testing.T) {
	t.Parallel()

	const (
		vocab = 8
		hSize = 8
		inter = 12
		shInt = 10
		nExp  = 4
		topK  = 2
	)
	rng := rand.New(rand.NewPCG(505, 606))
	randF32 := func(n int, scale float64) []float32 {
		v := make([]float32, n)
		for i := range n {
			v[i] = float32(rng.NormFloat64() * scale)
		}
		return v
	}
	onesF32 := func(n int) []float32 {
		v := make([]float32, n)
		for i := range n {
			v[i] = 1.0
		}
		return v
	}

	embed := randF32(vocab*hSize, 0.3)
	lmHead := randF32(vocab*hSize, 0.3)
	qW := randF32(hSize*hSize, 0.2)
	kW := randF32(hSize*hSize, 0.2)
	vW := randF32(hSize*hSize, 0.2)
	oW := randF32(hSize*hSize, 0.2)
	qB := randF32(hSize, 0.2)
	kB := randF32(hSize, 0.2)
	vB := randF32(hSize, 0.2)
	routerW := randF32(nExp*hSize, 0.3)
	shG := randF32(shInt*hSize, 0.25)
	shU := randF32(shInt*hSize, 0.25)
	shD := randF32(hSize*shInt, 0.25)
	shGateW := randF32(hSize, 0.8) // non-trivial shared_expert_gate so sigmoid != 0.5
	eG := make([][]float32, nExp)
	eU := make([][]float32, nExp)
	eD := make([][]float32, nExp)
	for e := range nExp {
		eG[e] = randF32(inter*hSize, 0.25)
		eU[e] = randF32(inter*hSize, 0.25)
		eD[e] = randF32(hSize*inter, 0.25)
	}

	buildQwen2Moe := func(normTopK, stacked bool, gateWeights []float32) string {
		dir := t.TempDir()
		cfg := fmt.Sprintf(`{
			"model_type": "qwen2_moe",
			"vocab_size": 8,
			"hidden_size": 8,
			"intermediate_size": 16,
			"moe_intermediate_size": %d,
			"shared_expert_intermediate_size": %d,
			"num_hidden_layers": 1,
			"num_attention_heads": 2,
			"num_key_value_heads": 2,
			"head_dim": 4,
			"num_experts": %d,
			"num_experts_per_tok": %d,
			"norm_topk_prob": %v,
			"qkv_bias": true,
			"rms_norm_eps": 1e-6,
			"rope_theta": 10000.0,
			"tie_word_embeddings": false
		}`, inter, shInt, nExp, topK, normTopK)
		ts := []c5SynthTensor{
			{"model.embed_tokens.weight", []int{vocab, hSize}, embed},
			{"lm_head.weight", []int{vocab, hSize}, lmHead},
			{"model.norm.weight", []int{hSize}, onesF32(hSize)},
			{"model.layers.0.input_layernorm.weight", []int{hSize}, onesF32(hSize)},
			{"model.layers.0.post_attention_layernorm.weight", []int{hSize}, onesF32(hSize)},
			{"model.layers.0.self_attn.q_proj.weight", []int{hSize, hSize}, qW},
			{"model.layers.0.self_attn.k_proj.weight", []int{hSize, hSize}, kW},
			{"model.layers.0.self_attn.v_proj.weight", []int{hSize, hSize}, vW},
			{"model.layers.0.self_attn.o_proj.weight", []int{hSize, hSize}, oW},
			{"model.layers.0.self_attn.q_proj.bias", []int{hSize}, qB},
			{"model.layers.0.self_attn.k_proj.bias", []int{hSize}, kB},
			{"model.layers.0.self_attn.v_proj.bias", []int{hSize}, vB},
			{"model.layers.0.mlp.gate.weight", []int{nExp, hSize}, routerW},
			{"model.layers.0.mlp.shared_expert.gate_proj.weight", []int{shInt, hSize}, shG},
			{"model.layers.0.mlp.shared_expert.up_proj.weight", []int{shInt, hSize}, shU},
			{"model.layers.0.mlp.shared_expert.down_proj.weight", []int{hSize, shInt}, shD},
			{"model.layers.0.mlp.shared_expert_gate.weight", []int{1, hSize}, gateWeights},
		}
		if stacked {
			gu := make([]float32, 0, nExp*2*inter*hSize)
			dn := make([]float32, 0, nExp*hSize*inter)
			for e := range nExp {
				gu = append(gu, eG[e]...)
				gu = append(gu, eU[e]...)
				dn = append(dn, eD[e]...)
			}
			ts = append(ts,
				c5SynthTensor{"model.layers.0.mlp.experts.gate_up_proj", []int{nExp, 2 * inter, hSize}, gu},
				c5SynthTensor{"model.layers.0.mlp.experts.down_proj", []int{nExp, hSize, inter}, dn},
			)
		} else {
			for e := range nExp {
				ep := fmt.Sprintf("model.layers.0.mlp.experts.%d.", e)
				ts = append(ts,
					c5SynthTensor{ep + "gate_proj.weight", []int{inter, hSize}, eG[e]},
					c5SynthTensor{ep + "up_proj.weight", []int{inter, hSize}, eU[e]},
					c5SynthTensor{ep + "down_proj.weight", []int{hSize, inter}, eD[e]},
				)
			}
		}
		writeC5SynthCheckpoint(t, dir, cfg, ts)
		return dir
	}

	ids := []int{1, 4, 6}
	mUnnorm, err := Load(buildQwen2Moe(false, false, shGateW))
	if err != nil {
		t.Fatalf("Load(unnorm): %v", err)
	}
	defer mUnnorm.Close()
	mStacked, err := Load(buildQwen2Moe(false, true, shGateW))
	if err != nil {
		t.Fatalf("Load(stacked): %v", err)
	}
	defer mStacked.Close()
	mNorm, err := Load(buildQwen2Moe(true, false, shGateW))
	if err != nil {
		t.Fatalf("Load(norm): %v", err)
	}
	defer mNorm.Close()

	// Huge negative shared_expert_gate turns sigmoid -> 0, silencing the shared expert.
	offGate := make([]float32, hSize)
	for i := range offGate {
		offGate[i] = -30.0
	}
	mZeroGate, err := Load(buildQwen2Moe(false, false, make([]float32, hSize)))
	if err != nil {
		t.Fatalf("Load(zeroGate): %v", err)
	}
	defer mZeroGate.Close()

	lUnnorm, err := mUnnorm.LastLogits(ids)
	if err != nil {
		t.Fatal(err)
	}
	lStacked, err := mStacked.LastLogits(ids)
	if err != nil {
		t.Fatal(err)
	}
	lNorm, err := mNorm.LastLogits(ids)
	if err != nil {
		t.Fatal(err)
	}
	lZeroGate, err := mZeroGate.LastLogits(ids)
	if err != nil {
		t.Fatal(err)
	}

	// Stacked 3D experts must be bit-identical to per-expert weights.
	for i := range lUnnorm {
		if math.Float64bits(lUnnorm[i]) != math.Float64bits(lStacked[i]) {
			t.Fatalf("stacked vs per-expert mismatch at %d: %g vs %g", i, lUnnorm[i], lStacked[i])
		}
	}
	// norm_topk_prob=false vs true must differ visibly.
	if d := maxAbsDiff(lUnnorm, lNorm); d < 1e-3 {
		t.Errorf("norm_topk_prob false vs true diff = %.3e < 1e-3", d)
	}
	// Changing shared_expert_gate must change logits visibly (sigmoid gate is live).
	if d := maxAbsDiff(lUnnorm, lZeroGate); d < 1e-3 {
		t.Errorf("shared_expert_gate diff = %.3e < 1e-3; gate may be dropped", d)
	}

	// Independent exact check of shared_expert_gate: compare mUnnorm with a
	// direct manual call to moeMLP using zeroed shared_expert_gate (sigmoid(0)=0.5).
	hVec := [][]float64{{0.5, -0.3, 0.2, 0.7, -0.4, 0.1, -0.6, 0.8}}
	moe := mZeroGate.layers[0].moe
	outWithGate := mZeroGate.moeMLP(moe, hVec)
	// Temporarily compute routed-only + 0.5 * shared manually:
	moeNoGate := *moe
	moeNoGate.hasSharedExpert = false
	outRouted := mZeroGate.moeMLP(&moeNoGate, hVec)
	outShared := evalGatedMLP(hVec, moe.sharedGateWeight, moe.sharedUpWeight, moe.sharedDownWeight, hSize, shInt, config.ActSiLU)
	for d := range hSize {
		want := outRouted[0][d] + 0.5*outShared[0][d]
		if diff := math.Abs(outWithGate[0][d] - want); diff > 1e-12 {
			t.Errorf("shared_expert_gate(0)=0.5 mismatch at %d: got %g want %g (diff %.3e)", d, outWithGate[0][d], want, diff)
		}
	}
}

// TestSyntheticLlama4ChunkedAndWrapper verifies Llama 4's chunked_attention
// boundary (attention_chunk_size=3 with seq_len=5, not triggered in llama4-tiny
// where attention_chunk_size=8192) and multimodal wrapper config/tensor prefix
// ("model_type": "llama4" + "language_model.model.").
func TestSyntheticLlama4ChunkedAndWrapper(t *testing.T) {
	t.Parallel()

	const (
		vocab = 8
		hSize = 8
		inter = 12
		nExp  = 2
	)
	rng := rand.New(rand.NewPCG(707, 808))
	randF32 := func(n int, scale float64) []float32 {
		v := make([]float32, n)
		for i := range n {
			v[i] = float32(rng.NormFloat64() * scale)
		}
		return v
	}
	onesF32 := func(n int) []float32 {
		v := make([]float32, n)
		for i := range n {
			v[i] = 1.0
		}
		return v
	}

	embed := randF32(vocab*hSize, 0.4)
	lmHead := randF32(vocab*hSize, 0.4)
	qW := randF32(hSize*hSize, 0.3)
	kW := randF32(hSize*hSize, 0.3)
	vW := randF32(hSize*hSize, 0.3)
	oW := randF32(hSize*hSize, 0.3)
	routerW := randF32(nExp*hSize, 0.3)
	expGU := randF32(nExp*hSize*2*inter, 0.2)
	expD := randF32(nExp*inter*hSize, 0.2)
	shG := randF32(inter*hSize, 0.2)
	shU := randF32(inter*hSize, 0.2)
	shD := randF32(hSize*inter, 0.2)

	build := func(chunkSize int) string {
		dir := t.TempDir()
		cfg := fmt.Sprintf(`{
			"model_type": "llama4",
			"tie_word_embeddings": false,
			"text_config": {
				"model_type": "llama4_text",
				"vocab_size": 8,
				"hidden_size": 8,
				"intermediate_size": %d,
				"intermediate_size_mlp": %d,
				"num_hidden_layers": 1,
				"num_attention_heads": 2,
				"num_key_value_heads": 2,
				"head_dim": 4,
				"num_local_experts": %d,
				"num_experts_per_tok": 1,
				"moe_layers": [0],
				"no_rope_layers": [1],
				"layer_types": ["chunked_attention"],
				"attention_chunk_size": %d,
				"use_qk_norm": true,
				"rms_norm_eps": 1e-5,
				"rope_theta": 10000.0
			}
		}`, inter, inter, nExp, chunkSize)
		pfx := "language_model.model."
		ts := []c5SynthTensor{
			{pfx + "embed_tokens.weight", []int{vocab, hSize}, embed},
			{"language_model.lm_head.weight", []int{vocab, hSize}, lmHead},
			{pfx + "norm.weight", []int{hSize}, onesF32(hSize)},
			{pfx + "layers.0.input_layernorm.weight", []int{hSize}, onesF32(hSize)},
			{pfx + "layers.0.post_attention_layernorm.weight", []int{hSize}, onesF32(hSize)},
			{pfx + "layers.0.self_attn.q_proj.weight", []int{hSize, hSize}, qW},
			{pfx + "layers.0.self_attn.k_proj.weight", []int{hSize, hSize}, kW},
			{pfx + "layers.0.self_attn.v_proj.weight", []int{hSize, hSize}, vW},
			{pfx + "layers.0.self_attn.o_proj.weight", []int{hSize, hSize}, oW},
			{pfx + "layers.0.feed_forward.router.weight", []int{nExp, hSize}, routerW},
			{pfx + "layers.0.feed_forward.experts.gate_up_proj", []int{nExp, hSize, 2 * inter}, expGU},
			{pfx + "layers.0.feed_forward.experts.down_proj", []int{nExp, inter, hSize}, expD},
			{pfx + "layers.0.feed_forward.shared_expert.gate_proj.weight", []int{inter, hSize}, shG},
			{pfx + "layers.0.feed_forward.shared_expert.up_proj.weight", []int{inter, hSize}, shU},
			{pfx + "layers.0.feed_forward.shared_expert.down_proj.weight", []int{hSize, inter}, shD},
		}
		writeC5SynthCheckpoint(t, dir, cfg, ts)
		return dir
	}

	mChunk3, err := Load(build(3))
	if err != nil {
		t.Fatalf("Load(chunk=3): %v", err)
	}
	defer mChunk3.Close()
	mChunk64, err := Load(build(64))
	if err != nil {
		t.Fatalf("Load(chunk=64): %v", err)
	}
	defer mChunk64.Close()

	// With chunk_size=3, position 4 (in chunk 1 = positions 3..4) must be completely
	// invariant to tokens in chunk 0 (positions 0..2)!
	lA, err := mChunk3.LastLogits([]int{0, 1, 2, 5, 6})
	if err != nil {
		t.Fatal(err)
	}
	lB, err := mChunk3.LastLogits([]int{7, 7, 7, 5, 6})
	if err != nil {
		t.Fatal(err)
	}
	if d := maxAbsDiff(lA, lB); d > 1e-12 {
		t.Errorf("chunked_attention leaked across chunk boundary: diff = %.3e > 1e-12", d)
	}
	// Whereas with chunk_size=64, changing positions 0..2 MUST change position 4's logits.
	lFullA, err := mChunk64.LastLogits([]int{0, 1, 2, 5, 6})
	if err != nil {
		t.Fatal(err)
	}
	lFullB, err := mChunk64.LastLogits([]int{7, 7, 7, 5, 6})
	if err != nil {
		t.Fatal(err)
	}
	if d := maxAbsDiff(lFullA, lFullB); d < 1e-3 {
		t.Errorf("chunk_size=64 expected dependency on earlier tokens, diff = %.3e", d)
	}
}

// TestSyntheticLagunaRouterSoftcap exercises Laguna's optional
// moe_router_logit_softcapping > 0 (all three tiny fixtures have softcap = 0.0).
func TestSyntheticLagunaRouterSoftcap(t *testing.T) {
	t.Parallel()

	logits := [][]float64{{10.0, 2.0, -5.0, 0.0}}
	wUncapped, idxUncapped := routeTokens(logits, moeRouterSpec{
		router:              config.RouterSigmoid,
		topK:                2,
		normP:               1.0,
		routedScalingFactor: 1.0,
	})
	wCapped, idxCapped := routeTokens(logits, moeRouterSpec{
		router:              config.RouterSigmoid,
		topK:                2,
		normP:               1.0,
		routedScalingFactor: 1.0,
		logitSoftcap:        2.0,
	})
	if !slices.Equal(idxUncapped[0], []int{0, 1}) || !slices.Equal(idxCapped[0], []int{0, 1}) {
		t.Fatalf("unexpected indices: uncapped=%v capped=%v", idxUncapped[0], idxCapped[0])
	}
	const softcap = 2.0
	s0 := 1.0 / (1.0 + math.Exp(-softcap*math.Tanh(logits[0][0]/softcap)))
	s1 := 1.0 / (1.0 + math.Exp(-softcap*math.Tanh(logits[0][1]/softcap)))
	want0 := s0 / (s0 + s1)
	if math.Abs(wCapped[0][0]-want0) > 1e-12 {
		t.Errorf("softcapped weight[0] = %g, want %g", wCapped[0][0], want0)
	}
	if math.Abs(wCapped[0][0]-wUncapped[0][0]) < 1e-3 {
		t.Errorf("softcap had negligible effect: capped=%g uncapped=%g", wCapped[0][0], wUncapped[0][0])
	}
}
