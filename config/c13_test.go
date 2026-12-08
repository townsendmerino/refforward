package config

import (
	"slices"
	"strings"
	"testing"
)

// TestParseC13ClassDefaults checks what Parse resolves for configs that omit
// every optional key against the Hugging Face config classes' defaults
// (transformers 5.16.1). docs/anchors.md, "C13 sparse MoE decoder goldens",
// records the float64 comparison of these same configs with Hugging Face.
func TestParseC13ClassDefaults(t *testing.T) {
	t.Parallel()

	const dots1 = `,"n_routed_experts":8,"n_shared_experts":1,"num_experts_per_tok":2`
	type want struct {
		kvHeads                         int
		eps                             float64
		qkNorm                          QKNormKind
		nExp, topK, inter, shared       int
		router                          RouterKind
		topKFirst, normTopK, correction bool
		normEps                         float64
		groups, topKGroup               int
	}
	cases := []struct {
		modelType string
		heads     int
		extra     string
		want      want
	}{
		{"granitemoe", 4, "", want{kvHeads: 4, eps: 1e-6, nExp: 8, topK: 2, inter: 96, router: RouterSoftmax, topKFirst: true}},
		{"olmoe", 4, "", want{kvHeads: 4, eps: 1e-5, qkNorm: QKNormWhole, nExp: 64, topK: 8, inter: 96, router: RouterSoftmax}},
		{"dots1", 32, dots1, want{kvHeads: 32, eps: 1e-6, qkNorm: QKNormPerHead, nExp: 8, topK: 2, inter: 1408, shared: 1408,
			router: RouterSigmoid, correction: true, normEps: 1e-20, groups: 1, topKGroup: 1}},
		{"hunyuan_v1_moe", 4, "", want{kvHeads: 4, eps: 1e-5, qkNorm: QKNormPerHeadPostRoPE, nExp: 1, topK: 1, inter: 96, shared: 96,
			router: RouterSoftmax, normTopK: true}},
	}
	for _, tc := range cases {
		cfg, err := Parse(c12Minimal(tc.modelType, tc.heads, tc.extra))
		if err != nil {
			t.Errorf("%s: Parse: %v", tc.modelType, err)
			continue
		}
		m := cfg.MoE
		got := want{
			kvHeads: cfg.NumKeyValueHeads, eps: cfg.RMSNormEps, qkNorm: cfg.QKNorm,
			nExp: m.NumExperts, topK: m.NumExpertsPerTok, inter: m.IntermediateSize, shared: m.SharedExpertIntermediate,
			router: m.Router, topKFirst: m.TopKBeforeActivation, normTopK: m.NormTopKProb, correction: m.HasCorrectionBias,
			normEps: m.NormTopKEps, groups: m.NumGroups, topKGroup: m.TopKGroup,
		}
		if got != tc.want {
			t.Errorf("%s defaults:\n got %+v\nwant %+v", tc.modelType, got, tc.want)
		}
		l0 := cfg.Layers[0]
		if cfg.TieWordEmbeddings || cfg.AttentionBias || !l0.UseRoPE || l0.RoPE.Theta != 1e4 || cfg.NormKind != NormRMS ||
			cfg.NormPlacement != NormPre || m.RoutedScalingFactor != 1 || l0.SlidingWindow != 0 {
			t.Errorf("%s: unexpected common defaults: %+v", tc.modelType, cfg)
		}
		for i, lc := range cfg.Layers {
			if !lc.IsMoE {
				t.Errorf("%s: layer %d is dense, want MoE", tc.modelType, i)
			}
		}
	}
}

// TestParseC13Options covers the keys that only one C13 family has.
func TestParseC13Options(t *testing.T) {
	t.Parallel()

	// GraniteMoe carries dense Granite's four multipliers.
	g, err := Parse(c12Minimal("granitemoe", 4,
		`,"embedding_multiplier":3.0,"attention_multiplier":0.5,"residual_multiplier":0.3,"logits_scaling":4.0`))
	if err != nil {
		t.Fatalf("granitemoe: %v", err)
	}
	if g.EmbeddingMultiplier != 3 || g.AttentionScale != 0.5 || g.ResidualMultiplier != 0.3 || g.LogitsScaling != 4 {
		t.Errorf("granitemoe multipliers: emb=%g attn=%g resid=%g logits=%g", g.EmbeddingMultiplier, g.AttentionScale, g.ResidualMultiplier, g.LogitsScaling)
	}

	o, err := Parse(c12Minimal("olmoe", 4, `,"num_local_experts":6,"num_experts_per_tok":3,"norm_topk_prob":true`))
	if err != nil {
		t.Fatalf("olmoe: %v", err)
	}
	if o.MoE.NumExperts != 6 || o.MoE.NumExpertsPerTok != 3 || !o.MoE.NormTopKProb {
		t.Errorf("olmoe: %+v", o.MoE)
	}

	const dots1 = `,"n_routed_experts":8,"n_shared_experts":2,"num_experts_per_tok":3,"moe_intermediate_size":48`
	d, err := Parse(c12Minimal("dots1", 32, dots1+
		`,"n_group":4,"topk_group":2,"norm_topk_prob":true,"routed_scaling_factor":2.5,"first_k_dense_replace":2,"sliding_window":4,"max_window_layers":3`))
	if err != nil {
		t.Fatalf("dots1: %v", err)
	}
	if d.MoE.IntermediateSize != 48 || d.MoE.SharedExpertIntermediate != 96 || d.MoE.NumGroups != 4 || d.MoE.TopKGroup != 2 ||
		!d.MoE.NormTopKProb || d.MoE.RoutedScalingFactor != 2.5 {
		t.Errorf("dots1: %+v", d.MoE)
	}
	var isMoE []bool
	var windows []int
	for _, lc := range d.Layers {
		isMoE = append(isMoE, lc.IsMoE)
		windows = append(windows, lc.SlidingWindow)
	}
	if !slices.Equal(isMoE, []bool{false, false, true, true, true}) || !slices.Equal(windows, []int{0, 0, 0, 4, 4}) {
		t.Errorf("dots1: isMoE=%v windows=%v", isMoE, windows)
	}
	// An omitted sliding_window is the class default 4096; an explicit null means none.
	for _, tc := range []struct {
		extra   string
		windows []int
	}{
		{`,"max_window_layers":3`, []int{0, 0, 0, 4096, 4096}},
		{`,"max_window_layers":3,"sliding_window":null`, []int{0, 0, 0, 0, 0}},
		{`,"sliding_window":4,"layer_types":["sliding_attention","full_attention","full_attention","sliding_attention","sliding_attention"]`,
			[]int{4, 0, 0, 4, 4}},
	} {
		cfg, err := Parse(c12Minimal("dots1", 32, dots1+tc.extra))
		if err != nil {
			t.Errorf("dots1 %s: %v", tc.extra, err)
			continue
		}
		windows = windows[:0]
		for _, lc := range cfg.Layers {
			windows = append(windows, lc.SlidingWindow)
		}
		if !slices.Equal(windows, tc.windows) {
			t.Errorf("dots1 %s: windows=%v, want %v", tc.extra, windows, tc.windows)
		}
	}

	// HunYuan MoE: moe_topk as a number or as a per-layer list of one value, its
	// alias num_experts_per_tok, and moe_intermediate_size, which the modeling
	// code never reads.
	for _, extra := range []string{
		`,"num_experts":6,"moe_topk":3`,
		`,"num_experts":6,"moe_topk":[3,3,3,3,3]`,
		`,"num_experts":6,"num_experts_per_tok":3`,
		`,"num_experts":6,"moe_topk":3,"moe_intermediate_size":48,"num_shared_expert":2`,
	} {
		h, err := Parse(c12Minimal("hunyuan_v1_moe", 4, extra))
		if err != nil {
			t.Errorf("hunyuan_v1_moe %s: %v", extra, err)
			continue
		}
		if h.MoE.NumExperts != 6 || h.MoE.NumExpertsPerTok != 3 || h.MoE.IntermediateSize != 96 || h.MoE.SharedExpertIntermediate != 96 {
			t.Errorf("hunyuan_v1_moe %s: %+v", extra, h.MoE)
		}
	}
}

func TestParseC13Rejections(t *testing.T) {
	t.Parallel()

	const dots1 = `,"n_routed_experts":8,"n_shared_experts":1,"num_experts_per_tok":2`
	cases := []struct {
		modelType string
		heads     int
		extra     string
		wantSub   string
	}{
		{"granitemoe", 4, `,"num_experts":8`, "num_experts is not used by granitemoe"},
		{"granitemoe", 4, `,"norm_topk_prob":true`, "norm_topk_prob is not used by granitemoe"},
		{"granitemoe", 4, `,"moe_intermediate_size":64`, "moe_intermediate_size is not used by granitemoe"},
		{"granitemoe", 4, `,"sliding_window":4`, "sliding_window=4 is not implemented for granitemoe"},
		{"granitemoe", 4, `,"num_experts_per_tok":9`, "num_experts_per_tok (9)"},
		{"olmoe", 4, `,"clip_qkv":0.5`, "clip_qkv=0.5 is not implemented for olmoe"},
		{"olmoe", 4, `,"sliding_window":4`, "sliding_window=4 is not implemented for olmoe"},
		{"olmoe", 4, `,"num_experts":6,"num_local_experts":8`, "conflicting expert counts"},
		{"olmoe", 4, `,"decoder_sparse_step":2`, "decoder_sparse_step"},
		{"olmoe", 4, `,"moe_topk":2`, "moe_topk is only implemented for hunyuan_v1_moe"},
		{"olmoe", 4, `,"first_k_dense_replace":1`, "first_k_dense_replace is only implemented"},
		{"dots1", 32, ``, "dots1 needs n_routed_experts"},
		{"dots1", 32, `,"n_routed_experts":8,"num_experts_per_tok":2`, "dots1 needs n_shared_experts"},
		{"dots1", 32, `,"n_routed_experts":8,"n_shared_experts":1`, "dots1 needs num_experts_per_tok"},
		{"dots1", 32, dots1 + `,"n_shared_experts":0`, "n_shared_experts"},
		{"dots1", 32, dots1 + `,"n_group":3`, "n_group (3) must positively divide"},
		{"dots1", 32, dots1 + `,"n_group":8`, "must be >= 2 for group top-2 scoring"},
		{"dots1", 32, dots1 + `,"n_group":4,"topk_group":5`, "topk_group (5)"},
		{"dots1", 32, dots1 + `,"routed_scaling_factor":0`, "routed_scaling_factor"},
		{"dots1", 32, dots1 + `,"first_k_dense_replace":6`, "first_k_dense_replace (6) out of range"},
		{"dots1", 32, dots1 + `,"num_experts":8`, "num_experts is not used by dots1"},
		{"dots1", 32, dots1 + `,"sliding_window":null,"layer_types":["sliding_attention","full_attention","full_attention","full_attention","full_attention"]`,
			"sliding_window is null"},
		{"hunyuan_v1_moe", 4, `,"num_experts":6,"moe_topk":[3,2,3,2,3]`, "a per-layer top-k is not implemented"},
		{"hunyuan_v1_moe", 4, `,"num_experts":6,"moe_topk":[3,3]`, "moe_topk has 2 entries for 5 layers"},
		{"hunyuan_v1_moe", 4, `,"num_experts":6,"moe_topk":2,"num_experts_per_tok":3`, "conflicting moe_topk"},
		{"hunyuan_v1_moe", 4, `,"num_experts":6,"moe_topk":"two"`, "want an integer or a list of integers"},
		{"hunyuan_v1_moe", 4, `,"num_experts":6,"moe_topk":2,"norm_topk_prob":false`, "norm_topk_prob is not used by hunyuan_v1_moe"},
		{"hunyuan_v1_moe", 4, `,"num_experts":6,"moe_topk":2,"sliding_window":4`, "sliding_window=4 is not implemented for hunyuan_v1_moe"},
		// A dense family still refuses a C13 family's keys.
		{"olmo2", 4, `,"moe_topk":2`, "moe_topk is only implemented for hunyuan_v1_moe"},
		{"olmo2", 4, `,"embedding_multiplier":2.0`, "embedding_multiplier is only implemented for granite, granitemoe, and granitemoehybrid"},
	}
	for _, tc := range cases {
		_, err := Parse(c12Minimal(tc.modelType, tc.heads, tc.extra))
		if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
			t.Errorf("%s %s: err = %v, want it to contain %q", tc.modelType, tc.extra, err, tc.wantSub)
		}
	}
}
