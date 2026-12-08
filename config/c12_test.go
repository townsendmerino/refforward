package config

import (
	"fmt"
	"slices"
	"strings"
	"testing"
)

// c12Minimal is a config that names only the sizes, so every other key takes
// the family's class default.
func c12Minimal(modelType string, heads int, extra string) []byte {
	if modelType == "gpt_bigcode" {
		return fmt.Appendf(nil, `{"model_type":%q,"vocab_size":256,"n_embd":64,"n_layer":5,"n_head":%d,"n_positions":64%s}`,
			modelType, heads, extra)
	}
	return fmt.Appendf(nil,
		`{"model_type":%q,"vocab_size":256,"hidden_size":%d,"intermediate_size":96,"num_hidden_layers":5,"num_attention_heads":%d,"max_position_embeddings":64%s}`,
		modelType, heads*8, heads, extra)
}

// TestParseC12ClassDefaults checks what Parse resolves for a config that omits
// every optional key against the Hugging Face config classes' defaults
// (transformers 5.16.1). docs/anchors.md, "C12 dense decoder goldens", records
// the float64 comparison of these same minimal configs with Hugging Face.
func TestParseC12ClassDefaults(t *testing.T) {
	t.Parallel()

	type want struct {
		heads, kvHeads, headDim, rotaryDim int
		theta, eps                         float64
		tie, attnBias, mlpBias, nonGated   bool
		normKind                           NormKind
		placement                          NormPlacement
		qkNorm                             QKNormKind
		act                                Activation
		layout                             MRoPELayout
	}
	cases := []struct {
		modelType string
		extra     string
		want      want
	}{
		{"arcee", "", want{heads: 4, kvHeads: 4, headDim: 8, rotaryDim: 8, theta: 1e4, eps: 1e-5, nonGated: true, act: ActReLU2}},
		{"seed_oss", "", want{heads: 8, kvHeads: 8, headDim: 128, rotaryDim: 128, theta: 1e4, eps: 1e-6, attnBias: true}},
		{"ernie4_5", "", want{heads: 4, kvHeads: 2, headDim: 128, rotaryDim: 128, theta: 5e5, eps: 1e-5, tie: true, layout: MRoPEPairwise}},
		{"helium", `,"head_dim":8`, want{heads: 20, kvHeads: 20, headDim: 8, rotaryDim: 8, theta: 1e5, eps: 1e-8, layout: MRoPEPairwise}},
		{"glm", "", want{heads: 4, kvHeads: 2, headDim: 128, rotaryDim: 64, theta: 1e4, eps: 1.5625e-7, attnBias: true, layout: MRoPEPairwise}},
		{"glm4", "", want{heads: 4, kvHeads: 2, headDim: 128, rotaryDim: 64, theta: 1e4, eps: 1.5625e-7, attnBias: true,
			placement: NormSandwich, layout: MRoPEPairwise}},
		{"stablelm", "", want{heads: 32, kvHeads: 32, headDim: 8, rotaryDim: 2, theta: 1e4, eps: 1e-5, normKind: NormLayer}},
		{"olmo", "", want{heads: 4, kvHeads: 4, headDim: 8, rotaryDim: 8, theta: 1e4, eps: 1e-5, normKind: NormLayerNoBias}},
		{"olmo2", "", want{heads: 4, kvHeads: 4, headDim: 8, rotaryDim: 8, theta: 1e4, eps: 1e-5,
			placement: NormPostOnly, qkNorm: QKNormWhole}},
		{"exaone4", "", want{heads: 32, kvHeads: 32, headDim: 8, rotaryDim: 8, theta: 1e4, eps: 1e-5,
			placement: NormPostOnly, qkNorm: QKNormPerHead}},
		{"hunyuan_v1_dense", "", want{heads: 4, kvHeads: 4, headDim: 8, rotaryDim: 8, theta: 1e4, eps: 1e-5,
			qkNorm: QKNormPerHeadPostRoPE}},
		{"starcoder2", "", want{heads: 4, kvHeads: 2, headDim: 8, rotaryDim: 8, theta: 1e4, eps: 1e-5, tie: true, attnBias: true,
			mlpBias: true, nonGated: true, normKind: NormLayer, act: ActGELUNew}},
		{"aion_instruct", "", want{heads: 8, kvHeads: 8, headDim: 128, rotaryDim: 128, theta: 32000, eps: 1e-6, tie: true,
			qkNorm: QKNormPerHead}},
	}
	for _, tc := range cases {
		cfg, err := Parse(c12Minimal(tc.modelType, tc.want.heads, tc.extra))
		if err != nil {
			t.Errorf("%s: Parse: %v", tc.modelType, err)
			continue
		}
		eps := cfg.RMSNormEps
		if cfg.NormKind == NormLayer || cfg.NormKind == NormLayerNoBias {
			eps = cfg.LayerNormEps
		}
		l0 := cfg.Layers[0]
		got := want{
			heads: cfg.NumAttentionHeads, kvHeads: cfg.NumKeyValueHeads, headDim: cfg.HeadDim, rotaryDim: l0.RoPE.RotaryDim,
			theta: l0.RoPE.Theta, eps: eps, tie: cfg.TieWordEmbeddings, attnBias: cfg.AttentionBias, mlpBias: cfg.MLPBias,
			nonGated: cfg.NonGatedMLP, normKind: cfg.NormKind, placement: cfg.NormPlacement, qkNorm: cfg.QKNorm,
			act: cfg.HiddenAct, layout: l0.RoPE.MRoPELayout,
		}
		if got != tc.want {
			t.Errorf("%s defaults:\n got %+v\nwant %+v", tc.modelType, got, tc.want)
		}
		if !l0.UseRoPE || cfg.LearnedPosEmbed {
			t.Errorf("%s: UseRoPE=%v LearnedPosEmbed=%v, want RoPE and no learned positions", tc.modelType, l0.UseRoPE, cfg.LearnedPosEmbed)
		}
	}

	// Aion Instruct with no rope_parameters: full-attention layers default to YaRN
	// (factor 16 over 2048 positions), sliding layers to plain RoPE.
	aion, err := Parse(c12Minimal("aion_instruct", 8,
		`,"layer_types":["full_attention","sliding_attention","full_attention","full_attention","full_attention"]`))
	if err != nil {
		t.Fatalf("aion_instruct: Parse: %v", err)
	}
	full, sliding := aion.Layers[0].RoPE, aion.Layers[1].RoPE
	if full.Type != "yarn" || full.Factor != 16 || full.OrigMaxPos != 2048 || full.BetaFast != 32 || full.BetaSlow != 1 ||
		full.Theta != 32000 || sliding.Type != "default" || sliding.Theta != 32000 {
		t.Errorf("aion_instruct default RoPE: full=%+v sliding=%+v", full, sliding)
	}

	// GPTBigCode: multi-query attention (one KV head), learned positions, no RoPE,
	// a non-gated MLP of width 4*n_embd, LayerNorm with bias.
	cfg, err := Parse(c12Minimal("gpt_bigcode", 4, ""))
	if err != nil {
		t.Fatalf("gpt_bigcode: Parse: %v", err)
	}
	if cfg.NumKeyValueHeads != 1 || cfg.HeadDim != 16 || cfg.Layers[0].UseRoPE || !cfg.LearnedPosEmbed || !cfg.NonGatedMLP ||
		cfg.Layers[0].IntermediateSize != 256 || cfg.NormKind != NormLayer || cfg.LayerNormEps != 1e-5 ||
		!cfg.TieWordEmbeddings || !cfg.AttentionBias || cfg.HiddenAct != ActGELUNew {
		t.Errorf("gpt_bigcode defaults: %+v", cfg)
	}
}

// TestParseC12Qwen1 checks QWenConfig's own key names against the common fields
// they resolve to.
func TestParseC12Qwen1(t *testing.T) {
	t.Parallel()

	const sizes = `"model_type":"qwen","vocab_size":256,"hidden_size":64,"intermediate_size":256,"num_hidden_layers":2,"num_attention_heads":4`
	cfg, err := Parse([]byte(`{` + sizes + `,"kv_channels":16,"layer_norm_epsilon":1e-6,"rotary_emb_base":5000.0,"rotary_pct":0.5,"seq_length":48,"no_bias":true}`))
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	l0 := cfg.Layers[0]
	if cfg.HeadDim != 16 || cfg.NumKeyValueHeads != 4 || cfg.RMSNormEps != 1e-6 || cfg.NormKind != NormRMS ||
		l0.RoPE.Theta != 5000 || l0.RoPE.RotaryDim != 8 || l0.RoPE.NTKSeqLen != 48 || l0.IntermediateSize != 128 ||
		!cfg.AttentionBias || cfg.NonGatedMLP || cfg.HiddenAct != ActSiLU {
		t.Errorf("qwen: %+v", cfg)
	}

	// With use_dynamic_ntk and use_logn_attn both off, seq_length limits nothing;
	// with either on (the default), it does.
	for _, tc := range []struct {
		extra string
		want  int
	}{
		{`,"seq_length":48,"use_dynamic_ntk":false,"use_logn_attn":false`, 0},
		{`,"seq_length":48,"use_dynamic_ntk":false`, 48},
		{`,"seq_length":48,"use_logn_attn":false`, 48},
	} {
		cfg, err = Parse([]byte(`{` + sizes + tc.extra + `}`))
		if err != nil {
			t.Fatalf("Parse(%s): %v", tc.extra, err)
		}
		if got := cfg.Layers[0].RoPE.NTKSeqLen; got != tc.want {
			t.Errorf("%s: NTKSeqLen = %d, want %d", tc.extra, got, tc.want)
		}
	}
}

// TestParseC12LayerTypes covers the EXAONE 4 and Aion Instruct per-layer
// attention types: the class defaults for an omitted sliding_window, EXAONE 4's
// derived pattern, and its rule that full-attention layers are not rotated when
// a sliding window is configured.
func TestParseC12LayerTypes(t *testing.T) {
	t.Parallel()

	mix := `["sliding_attention","full_attention","full_attention","sliding_attention","sliding_attention"]`
	allFull := `["full_attention","full_attention","full_attention","full_attention","full_attention"]`
	cases := []struct {
		name, modelType, extra string
		windows                []int
		rope                   []bool
	}{
		{"exaone4 defaults", "exaone4", ``, []int{4096, 4096, 4096, 0, 4096}, []bool{true, true, true, false, true}},
		{"exaone4 pattern 2", "exaone4", `,"sliding_window":4,"sliding_window_pattern":2`,
			[]int{4, 0, 4, 0, 4}, []bool{true, false, true, false, true}},
		{"exaone4 explicit types", "exaone4", `,"sliding_window":4,"layer_types":` + mix,
			[]int{4, 0, 0, 4, 4}, []bool{true, false, false, true, true}},
		{"exaone4 null window", "exaone4", `,"sliding_window":null,"layer_types":` + allFull,
			[]int{0, 0, 0, 0, 0}, []bool{true, true, true, true, true}},
		{"aion defaults", "aion_instruct", ``, []int{0, 0, 0, 0, 0}, []bool{true, true, true, true, true}},
		{"aion explicit types, default window", "aion_instruct", `,"layer_types":` + mix,
			[]int{2048, 0, 0, 2048, 2048}, []bool{true, true, true, true, true}},
		{"aion explicit types and window", "aion_instruct", `,"sliding_window":4,"layer_types":` + mix,
			[]int{4, 0, 0, 4, 4}, []bool{true, true, true, true, true}},
	}
	for _, tc := range cases {
		heads := 32
		if tc.modelType == "aion_instruct" {
			heads = 8
		}
		cfg, err := Parse(c12Minimal(tc.modelType, heads, tc.extra))
		if err != nil {
			t.Errorf("%s: Parse: %v", tc.name, err)
			continue
		}
		var windows []int
		var rope []bool
		for _, lc := range cfg.Layers {
			windows = append(windows, lc.SlidingWindow)
			rope = append(rope, lc.UseRoPE)
		}
		if !slices.Equal(windows, tc.windows) || !slices.Equal(rope, tc.rope) {
			t.Errorf("%s: windows=%v rope=%v, want %v %v", tc.name, windows, rope, tc.windows, tc.rope)
		}
	}
}

func TestParseC12Rejections(t *testing.T) {
	t.Parallel()

	mix := `["sliding_attention","full_attention","full_attention","sliding_attention","sliding_attention"]`
	cases := []struct {
		modelType, extra, wantSub string
	}{
		{"ernie4_5", `,"use_bias":true`, "use_bias=true is not implemented for ernie4_5"},
		{"stablelm", `,"qk_layernorm":true`, "qk_layernorm=true is not implemented"},
		{"stablelm", `,"use_parallel_residual":true`, "use_parallel_residual=true is not implemented"},
		{"stablelm", `,"head_dim":16`, "custom head_dim"},
		{"stablelm", `,"use_qkv_bias":true,"attention_bias":false`, "conflicting attention_bias"},
		{"olmo", `,"clip_qkv":0.5`, "clip_qkv=0.5 is not implemented for olmo"},
		{"starcoder2", `,"use_bias":false,"attention_bias":true`, "conflicting attention_bias"},
		{"starcoder2", `,"hidden_act":"gelu"`, "hidden_act"},
		{"arcee", `,"hidden_act":"silu"`, "hidden_act"},
		{"arcee", `,"mlp_bias":true`, "mlp_bias"},
		{"gpt_bigcode", `,"multi_query":false`, "multi_query=false is not implemented"},
		{"gpt_bigcode", `,"num_key_value_heads":4`, "conflicts with multi_query"},
		{"gpt_bigcode", `,"scale_attn_weights":false`, "scale_attn_weights"},
		{"exaone4", `,"sliding_window":null`, "needs explicit layer_types"},
		{"exaone4", `,"sliding_window":4,"sliding_window_pattern":"LLG"`, "a string"},
		{"exaone4", `,"sliding_window":4,"sliding_window_pattern":0`, "must be positive"},
		{"exaone4", `,"sliding_window":null,"layer_types":` + mix, "sliding_window is null"},
		{"aion_instruct", `,"sliding_window":null,"layer_types":` + mix, "sliding_window is null"},
		// Each family-only key is refused on the other families.
		{"olmo2", `,"norm_epsilon":1e-5`, "norm_epsilon is only implemented for starcoder2"},
		{"olmo2", `,"use_qkv_bias":true`, "use_qkv_bias is only implemented for stablelm"},
		{"olmo2", `,"qk_layernorm":false`, "qk_layernorm is only implemented for stablelm"},
		{"olmo2", `,"use_parallel_residual":false`, "use_parallel_residual is only implemented for stablelm"},
		{"olmo2", `,"multi_query":true`, "multi_query is only implemented for gpt_bigcode"},
		{"olmo2", `,"kv_channels":8`, "kv_channels is only implemented for qwen"},
		{"olmo2", `,"rotary_emb_base":10000`, "rotary_emb_base is only implemented for qwen"},
		{"olmo2", `,"rotary_pct":1.0`, "rotary_pct is only implemented for qwen"},
		{"olmo2", `,"no_bias":true`, "no_bias is only implemented for qwen"},
		{"olmo2", `,"use_dynamic_ntk":true`, "use_dynamic_ntk is only implemented for qwen"},
		{"olmo2", `,"use_logn_attn":true`, "use_logn_attn is only implemented for qwen"},
		{"olmo2", `,"sliding_window_pattern":4`, "sliding_window_pattern"},
	}
	for _, tc := range cases {
		heads := 4
		switch tc.modelType {
		case "exaone4", "stablelm":
			heads = 32
		case "aion_instruct":
			heads = 8
		}
		_, err := Parse(c12Minimal(tc.modelType, heads, tc.extra))
		if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
			t.Errorf("%s %s: err = %v, want it to contain %q", tc.modelType, tc.extra, err, tc.wantSub)
		}
	}

	const qwen = `"model_type":"qwen","vocab_size":256,"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"seq_length":64`
	for _, tc := range []struct{ extra, wantSub string }{
		{`,"intermediate_size":256,"no_bias":false`, "no_bias=false is not implemented"},
		{`,"intermediate_size":256,"scale_attn_weights":false`, "scale_attn_weights=false is not implemented"},
		{`,"intermediate_size":256,"rms_norm_eps":1e-6`, "rms_norm_eps is not used by qwen"},
		{`,"intermediate_size":256,"kv_channels":16,"head_dim":8`, "conflicting kv_channels"},
		{`,"intermediate_size":256,"rotary_emb_base":10000,"rope_theta":5000`, "conflicting rotary_emb_base"},
		{`,"intermediate_size":256,"rotary_pct":1.0,"partial_rotary_factor":0.5`, "conflicting rotary_pct"},
		{`,"intermediate_size":255`, "positive even integer"},
		{`,"intermediate_size":256,"seq_length":0`, "seq_length must be positive"},
		{`,"intermediate_size":256,"seq_length":null`, "qwen needs seq_length"},
	} {
		_, err := Parse([]byte(`{` + qwen + tc.extra + `}`))
		if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
			t.Errorf("qwen %s: err = %v, want it to contain %q", tc.extra, err, tc.wantSub)
		}
	}
}
