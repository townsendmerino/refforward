package config

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// olmicroLayerKinds renders a resolved stack as one letter per layer: L for a
// Gated DeltaNet linear_attention layer, F for a full_attention layer.
func olmicroLayerKinds(cfg Llama) string {
	var b strings.Builder
	for _, l := range cfg.Layers {
		if l.IsDeltaNet {
			b.WriteByte('L')
		} else {
			b.WriteByte('F')
		}
	}
	return b.String()
}

// olmicroSized is c12Minimal with the layer count as a parameter.
func olmicroSized(layers int, extra string) []byte {
	return fmt.Appendf(nil,
		`{"model_type":"olmicro","vocab_size":256,"hidden_size":64,"intermediate_size":96,"num_hidden_layers":%d,"num_attention_heads":8,"max_position_embeddings":64%s}`,
		layers, extra)
}

// TestParseOlmicroClassDefaults checks what Parse resolves for a config that
// names only the sizes against OlmicroConfig's defaults, read from
// olmicro_configuration.py: head_dim 128 and num_key_value_heads 8 whatever the
// sizes, the linear_* geometry derived from them, embed_scale = sqrt(hidden_size),
// both gates and norms on, and no position encoding.
func TestParseOlmicroClassDefaults(t *testing.T) {
	t.Parallel()
	cfg, err := Parse(c12Minimal("olmicro", 8, ""))
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}

	if cfg.NumAttentionHeads != 8 || cfg.NumKeyValueHeads != 8 || cfg.HeadDim != 128 {
		t.Errorf("heads/kv/head_dim = %d/%d/%d, want 8/8/128", cfg.NumAttentionHeads, cfg.NumKeyValueHeads, cfg.HeadDim)
	}
	if cfg.NormKind != NormRMS || cfg.RMSNormEps != 1e-6 {
		t.Errorf("norm = %v eps %g, want RMSNorm eps 1e-6", cfg.NormKind, cfg.RMSNormEps)
	}
	if cfg.NormPlacement != NormSandwich || cfg.QKNorm != QKNormPerHead {
		t.Errorf("placement/qk norm = %v/%v, want sandwich/per-head", cfg.NormPlacement, cfg.QKNorm)
	}
	if cfg.TieWordEmbeddings || cfg.AttentionBias || cfg.MLPBias || cfg.NonGatedMLP || cfg.HiddenAct != ActSiLU {
		t.Errorf("tie=%v attnBias=%v mlpBias=%v nonGated=%v act=%v, want all false and silu",
			cfg.TieWordEmbeddings, cfg.AttentionBias, cfg.MLPBias, cfg.NonGatedMLP, cfg.HiddenAct)
	}
	if !cfg.AttnOutputGate || cfg.AttnGateAct != AttnGateSigmoid || cfg.AttnGateFusedInQ {
		t.Errorf("gate=%v act=%v fused=%v, want a separate sigmoid gate", cfg.AttnOutputGate, cfg.AttnGateAct, cfg.AttnGateFusedInQ)
	}
	if cfg.EmbeddingMultiplier != 8 || !cfg.EmbedNorm || cfg.EmbedNormEps != 1e-6 {
		t.Errorf("embed scale/norm/eps = %g/%v/%g, want sqrt(64)=8/true/1e-6", cfg.EmbeddingMultiplier, cfg.EmbedNorm, cfg.EmbedNormEps)
	}
	if want := 1 / math.Sqrt(128); cfg.AttentionScale != want {
		t.Errorf("attention scale = %g, want head_dim^-0.5 = %g", cfg.AttentionScale, want)
	}
	if cfg.ResidualMultiplier != 1 || cfg.LogitsScaling != 1 || cfg.LogitScale != 1 {
		t.Errorf("residual/logits scalars = %g/%g/%g, want 1", cfg.ResidualMultiplier, cfg.LogitsScaling, cfg.LogitScale)
	}
	wantDN := DeltaNetConfig{ConvKernelDim: 4, KeyHeadDim: 128, ValueHeadDim: 256, NumKeyHeads: 8, NumValueHeads: 8, AllowNegEigval: true, NormEps: 1e-5}
	if cfg.DeltaNet != wantDN {
		t.Errorf("DeltaNet = %+v, want %+v", cfg.DeltaNet, wantDN)
	}
	if cfg.MoE.NumExperts != 0 || cfg.MLA.Enabled() {
		t.Errorf("unexpected MoE/MLA on olmicro: %+v", cfg)
	}
	if got := olmicroLayerKinds(cfg); got != "LLLLF" {
		t.Errorf("layers = %s, want LLLLF", got)
	}
	if cfg.RopeType != "" || cfg.RopeTheta != 0 {
		t.Errorf("summary RoPE = %q theta %g, want none", cfg.RopeType, cfg.RopeTheta)
	}
	for i, l := range cfg.Layers {
		if l.UseRoPE || l.SlidingWindow != 0 || l.IsMoE || l.NormPlacement != NormSandwich {
			t.Errorf("layer %d: rope=%v window=%d moe=%v placement=%v, want NoPE full-context dense sandwich",
				i, l.UseRoPE, l.SlidingWindow, l.IsMoE, l.NormPlacement)
		}
		if l.NumAttentionHeads != 8 || l.NumKeyValueHeads != 8 || l.HeadDim != 128 || l.IntermediateSize != 96 {
			t.Errorf("layer %d geometry = %+v", i, l)
		}
	}
}

// TestParseOlmicroDefaultLayerTypes checks the default pattern at several
// depths: full_attention at every i%5==4, and the last layer when that gives none.
func TestParseOlmicroDefaultLayerTypes(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		layers int
		want   string
	}{
		{2, "LF"},
		{4, "LLLF"},
		{5, "LLLLF"},
		{6, "LLLLFL"},
		{10, "LLLLFLLLLF"},
		{12, "LLLLFLLLLFLL"},
	} {
		cfg, err := Parse(olmicroSized(tc.layers, ""))
		if err != nil {
			t.Errorf("%d layers: Parse: %v", tc.layers, err)
			continue
		}
		if got := olmicroLayerKinds(cfg); got != tc.want {
			t.Errorf("%d layers: %s, want %s", tc.layers, got, tc.want)
		}
	}
	// "layer_types": null is the class default too.
	cfg, err := Parse(olmicroSized(5, `,"layer_types":null`))
	if err != nil {
		t.Fatalf("layer_types null: %v", err)
	}
	if got := olmicroLayerKinds(cfg); got != "LLLLF" {
		t.Errorf("layer_types null: %s, want LLLLF", got)
	}
}

// TestParseOlmicroFixture checks the committed fixture's config, which sets
// every option, resolves to what it says.
func TestParseOlmicroFixture(t *testing.T) {
	t.Parallel()
	data, err := os.ReadFile(filepath.Join("..", "testdata", "olmicro-tiny", "config.json"))
	if err != nil {
		t.Fatalf("read fixture config: %v", err)
	}
	cfg, err := Parse(data)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if cfg.HiddenSize != 64 || cfg.NumAttentionHeads != 4 || cfg.NumKeyValueHeads != 4 || cfg.HeadDim != 16 {
		t.Errorf("hidden/heads/kv/head_dim = %d/%d/%d/%d, want 64/4/4/16", cfg.HiddenSize, cfg.NumAttentionHeads, cfg.NumKeyValueHeads, cfg.HeadDim)
	}
	wantDN := DeltaNetConfig{ConvKernelDim: 4, KeyHeadDim: 16, ValueHeadDim: 32, NumKeyHeads: 2, NumValueHeads: 2, AllowNegEigval: true, NormEps: 1e-5}
	if cfg.DeltaNet != wantDN {
		t.Errorf("DeltaNet = %+v, want %+v", cfg.DeltaNet, wantDN)
	}
	if cfg.EmbeddingMultiplier != 8 || cfg.EmbedNormEps != 1e-6 || !cfg.AttnOutputGate || cfg.TieWordEmbeddings {
		t.Errorf("embed scale=%g eps=%g gate=%v tie=%v", cfg.EmbeddingMultiplier, cfg.EmbedNormEps, cfg.AttnOutputGate, cfg.TieWordEmbeddings)
	}
	if got := olmicroLayerKinds(cfg); got != "LLLLF" {
		t.Errorf("layers = %s, want LLLLF", got)
	}
	// The fixture carries rope_parameters {"rope_theta": null, "rope_type":
	// "default"}; the model has no rotary embedding either way.
	for i, l := range cfg.Layers {
		if l.UseRoPE {
			t.Errorf("layer %d uses RoPE", i)
		}
	}
}

// TestParseOlmicroOptions checks each option away from its default.
func TestParseOlmicroOptions(t *testing.T) {
	t.Parallel()
	parse := func(t *testing.T, extra string) Llama {
		t.Helper()
		cfg, err := Parse(c12Minimal("olmicro", 8, extra))
		if err != nil {
			t.Fatalf("Parse(%s): %v", extra, err)
		}
		return cfg
	}

	t.Run("attention gate off", func(t *testing.T) {
		cfg := parse(t, `,"use_attention_gate":false`)
		if cfg.AttnOutputGate || cfg.AttnGateAct != AttnGateNone {
			t.Errorf("gate=%v act=%v, want none", cfg.AttnOutputGate, cfg.AttnGateAct)
		}
	})
	t.Run("embedding scale and eps", func(t *testing.T) {
		cfg := parse(t, `,"embed_scale":2.5,"embedding_norm_eps":1e-5,"use_head_qk_norm":true`)
		if cfg.EmbeddingMultiplier != 2.5 || cfg.EmbedNormEps != 1e-5 {
			t.Errorf("embed scale/eps = %g/%g, want 2.5/1e-5", cfg.EmbeddingMultiplier, cfg.EmbedNormEps)
		}
		// embed_scale is typed float | None: null is the sqrt(hidden_size) default.
		if cfg = parse(t, `,"embed_scale":null`); cfg.EmbeddingMultiplier != 8 {
			t.Errorf("embed_scale null = %g, want 8", cfg.EmbeddingMultiplier)
		}
		// Zero is a value, not "unset": upstream tests "is None".
		if cfg = parse(t, `,"embed_scale":0`); cfg.EmbeddingMultiplier != 0 {
			t.Errorf("embed_scale 0 = %g, want 0", cfg.EmbeddingMultiplier)
		}
	})
	t.Run("head_dim drives the linear head widths", func(t *testing.T) {
		cfg := parse(t, `,"head_dim":16,"num_key_value_heads":2`)
		want := DeltaNetConfig{ConvKernelDim: 4, KeyHeadDim: 16, ValueHeadDim: 32, NumKeyHeads: 8, NumValueHeads: 8, AllowNegEigval: true, NormEps: 1e-5}
		if cfg.HeadDim != 16 || cfg.NumKeyValueHeads != 2 || cfg.DeltaNet != want {
			t.Errorf("head_dim=%d kv=%d DeltaNet=%+v, want 16, 2, %+v", cfg.HeadDim, cfg.NumKeyValueHeads, cfg.DeltaNet, want)
		}
		if want := 0.25; cfg.AttentionScale != want {
			t.Errorf("attention scale = %g, want %g", cfg.AttentionScale, want)
		}
	})
	t.Run("linear geometry", func(t *testing.T) {
		cfg := parse(t, `,"linear_num_key_heads":2,"linear_num_value_heads":6,"linear_key_head_dim":12,"linear_conv_kernel_dim":3,"linear_allow_neg_eigval":false`)
		want := DeltaNetConfig{ConvKernelDim: 3, KeyHeadDim: 12, ValueHeadDim: 24, NumKeyHeads: 2, NumValueHeads: 6, NormEps: 1e-5}
		if cfg.DeltaNet != want {
			t.Errorf("DeltaNet = %+v, want %+v", cfg.DeltaNet, want)
		}
		cfg = parse(t, `,"linear_key_head_dim":12,"linear_value_head_dim":20`)
		if cfg.DeltaNet.KeyHeadDim != 12 || cfg.DeltaNet.ValueHeadDim != 20 {
			t.Errorf("key/value head dim = %d/%d, want 12/20", cfg.DeltaNet.KeyHeadDim, cfg.DeltaNet.ValueHeadDim)
		}
		// The linear_* keys are typed int | None: null is the derived default.
		cfg = parse(t, `,"linear_num_key_heads":null,"linear_num_value_heads":null,"linear_key_head_dim":null,"linear_value_head_dim":null`)
		want = DeltaNetConfig{ConvKernelDim: 4, KeyHeadDim: 128, ValueHeadDim: 256, NumKeyHeads: 8, NumValueHeads: 8, AllowNegEigval: true, NormEps: 1e-5}
		if cfg.DeltaNet != want {
			t.Errorf("null linear keys: DeltaNet = %+v, want %+v", cfg.DeltaNet, want)
		}
	})
	t.Run("explicit layer types", func(t *testing.T) {
		cfg := parse(t, `,"layer_types":["full_attention","linear_attention","linear_attention","full_attention","linear_attention"]`)
		if got := olmicroLayerKinds(cfg); got != "FLLFL" {
			t.Errorf("layers = %s, want FLLFL", got)
		}
	})
	t.Run("tied head and attention bias", func(t *testing.T) {
		cfg := parse(t, `,"tie_word_embeddings":true,"attention_bias":true,"rms_norm_eps":1e-5,"hidden_act":"silu"`)
		if !cfg.TieWordEmbeddings || !cfg.AttentionBias || cfg.RMSNormEps != 1e-5 {
			t.Errorf("tie=%v attnBias=%v eps=%g", cfg.TieWordEmbeddings, cfg.AttentionBias, cfg.RMSNormEps)
		}
		// The DeltaNet o_norm keeps its hard-coded eps.
		if cfg.DeltaNet.NormEps != 1e-5 || cfg.EmbedNormEps != 1e-6 {
			t.Errorf("o_norm eps=%g embed eps=%g, want 1e-5 and 1e-6", cfg.DeltaNet.NormEps, cfg.EmbedNormEps)
		}
	})
	t.Run("rope_parameters and init-only keys are ignored", func(t *testing.T) {
		cfg := parse(t, `,"rope_parameters":{"rope_theta":10000.0,"rope_type":"yarn","factor":4.0},`+
			`"linear_a_log_min":0.0,"linear_a_log_max":16.0,"linear_dt_min":0.001,"linear_dt_max":0.1,"linear_dt_init_floor":1e-4,`+
			`"attention_dropout":0.0,"initializer_range":0.02,"sliding_window":null`)
		if slices.ContainsFunc(cfg.Layers, func(l LayerConfig) bool { return l.UseRoPE }) || cfg.RopeType != "" {
			t.Errorf("rope_parameters gave a rotary embedding: %+v", cfg.Layers)
		}
	})
}

// TestParseOlmicroRejections checks every option Parse refuses for olmicro, and
// that other families refuse olmicro's own keys.
func TestParseOlmicroRejections(t *testing.T) {
	t.Parallel()
	cases := []struct {
		modelType string
		heads     int
		extra     string
		wantSub   string
	}{
		// Unimplemented: upstream's own code path does not run for more than one head.
		{"olmicro", 8, `,"use_head_qk_norm":false`, "use_head_qk_norm=false is not implemented for olmicro"},
		// Keys OlmicroConfig types without "| None".
		{"olmicro", 8, `,"head_dim":null`, "head_dim=null is not implemented for olmicro"},
		{"olmicro", 8, `,"num_key_value_heads":null`, "num_key_value_heads=null is not implemented for olmicro"},
		{"olmicro", 8, `,"embedding_norm_eps":null`, "embedding_norm_eps=null is not implemented for olmicro"},
		{"olmicro", 8, `,"use_attention_gate":null`, "use_attention_gate=null is not implemented for olmicro"},
		{"olmicro", 8, `,"use_head_qk_norm":null`, "use_head_qk_norm=null is not implemented for olmicro"},
		{"olmicro", 8, `,"head_dim":0`, "head_dim must be positive for olmicro, got 0"},
		{"olmicro", 8, `,"head_dim":15`, "head_dim must be a positive even integer, got 15"},
		{"olmicro", 8, `,"embedding_norm_eps":0`, "embedding_norm_eps must be positive, got 0"},
		{"olmicro", 8, `,"rms_norm_eps":0`, "rms_norm_eps must be positive"},
		// The class default of 8 KV heads does not divide 4 heads.
		{"olmicro", 4, ``, "num_attention_heads (4) must be a positive multiple of num_key_value_heads (8)"},
		{"olmicro", 8, `,"num_key_value_heads":3`, "num_attention_heads (8) must be a positive multiple of num_key_value_heads (3)"},
		// No position encoding.
		{"olmicro", 8, `,"rope_theta":10000.0`, "rope_theta is not used by olmicro"},
		{"olmicro", 8, `,"rope_scaling":{"rope_type":"yarn","factor":2.0}`, "rope_scaling is not used by olmicro"},
		{"olmicro", 8, `,"partial_rotary_factor":0.5`, "partial_rotary_factor is not used by olmicro"},
		// Layer types.
		{"olmicro", 8, `,"full_attention_interval":4`, "full_attention_interval is not implemented for olmicro"},
		{"olmicro", 8, `,"sliding_window":4`, "sliding_window=4 is not implemented for olmicro"},
		{"olmicro", 8, `,"layer_types":["linear_attention","full_attention"]`, "layer_types length (2) != num_hidden_layers (5)"},
		{"olmicro", 8, `,"layer_types":[]`, "layer_types length (0) != num_hidden_layers (5)"},
		{"olmicro", 8, `,"layer_types":["linear_attention","linear_attention","sliding_attention","linear_attention","full_attention"]`,
			`layer_types[2] = "sliding_attention" is not implemented for olmicro`},
		{"olmicro", 8, `,"layer_types":["linear_attention","linear_attention","attention","linear_attention","full_attention"]`,
			`layer_types[2] = "attention" is not implemented for olmicro`},
		{"olmicro", 8, `,"layer_types":["linear_attention","linear_attention","linear_attention","linear_attention","linear_attention"]`,
			"olmicro requires at least one linear_attention and one full_attention layer"},
		{"olmicro", 8, `,"layer_types":["full_attention","full_attention","full_attention","full_attention","full_attention"]`,
			"olmicro requires at least one linear_attention and one full_attention layer"},
		// Gated DeltaNet geometry.
		{"olmicro", 8, `,"linear_num_key_heads":0`, "linear_num_key_heads must be positive, got 0"},
		{"olmicro", 8, `,"linear_num_key_heads":2,"linear_num_value_heads":3`, "linear_num_value_heads (3) must be a positive multiple of linear_num_key_heads (2)"},
		{"olmicro", 8, `,"linear_num_key_heads":4,"linear_num_value_heads":2`, "linear_num_value_heads (2) must be a positive multiple of linear_num_key_heads (4)"},
		{"olmicro", 8, `,"linear_num_value_heads":0`, "linear_num_value_heads (0) must be a positive multiple"},
		{"olmicro", 8, `,"linear_key_head_dim":0`, "linear_key_head_dim must be positive, got 0"},
		{"olmicro", 8, `,"linear_value_head_dim":0`, "linear_value_head_dim must be positive, got 0"},
		{"olmicro", 8, `,"linear_conv_kernel_dim":0`, "linear_conv_kernel_dim must be positive, got 0"},
		// Options of other families.
		{"olmicro", 8, `,"hidden_act":"gelu"`, `unsupported hidden_act "gelu"`},
		{"olmicro", 8, `,"attn_output_gate":true`, `attn_output_gate is not implemented for "olmicro"`},
		{"olmicro", 8, `,"headwise_attn_output_gate":true`, "headwise_attn_output_gate=true is only implemented for spark2_5"},
		{"olmicro", 8, `,"embedding_multiplier":2.0`, "embedding_multiplier is only implemented for granite"},
		{"olmicro", 8, `,"mlp_bias":true`, "mlp_bias=true is not implemented"},
		// Other families refuse olmicro's keys, the nearest relative included.
		{"olmo_hybrid", 4, `,"embed_scale":8.0`, `embed_scale is only implemented for olmicro, not "olmo_hybrid"`},
		{"olmo_hybrid", 4, `,"embedding_norm_eps":1e-6`, `embedding_norm_eps is only implemented for olmicro, not "olmo_hybrid"`},
		{"olmo2", 4, `,"use_attention_gate":true`, `use_attention_gate is only implemented for olmicro, not "olmo2"`},
		{"olmo2", 4, `,"use_head_qk_norm":true`, `use_head_qk_norm is only implemented for olmicro, not "olmo2"`},
		{"olmo2", 4, `,"embed_scale":null`, `embed_scale is only implemented for olmicro, not "olmo2"`},
		{"qwen3_next", 4, `,"linear_allow_neg_eigval":true`, `linear_allow_neg_eigval is only implemented for olmo_hybrid and olmicro, not "qwen3_next"`},
		{"olmo2", 4, `,"linear_allow_neg_eigval":true`, `linear_allow_neg_eigval is only implemented for olmo_hybrid and olmicro, not "olmo2"`},
	}
	for _, tc := range cases {
		_, err := Parse(c12Minimal(tc.modelType, tc.heads, tc.extra))
		if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
			t.Errorf("%s %s: err = %v, want it to contain %q", tc.modelType, tc.extra, err, tc.wantSub)
		}
	}

	// One layer is full_attention by default, which leaves no linear layer.
	if _, err := Parse(olmicroSized(1, "")); err == nil || !strings.Contains(err.Error(), "olmicro requires at least one linear_attention") {
		t.Errorf("1 layer: err = %v, want the one-of-each rejection", err)
	}
}
