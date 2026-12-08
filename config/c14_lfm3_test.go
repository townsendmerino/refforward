package config

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// TestParseLFM3ClassDefaults checks what Parse resolves for a config that
// names only the sizes against Lfm3Config's class defaults
// (configuration_lfm3.py, transformers 5.16.1).
func TestParseLFM3ClassDefaults(t *testing.T) {
	t.Parallel()

	// 4 heads over hidden 32, 10 layers.
	cfg, err := Parse([]byte(`{"model_type":"lfm3","vocab_size":256,"hidden_size":32,"intermediate_size":96,
		"num_hidden_layers":10,"num_attention_heads":4,"max_position_embeddings":64}`))
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if cfg.NumKeyValueHeads != 4 || cfg.HeadDim != 8 || cfg.IntermediateSize != 96 {
		t.Errorf("kv heads %d, head_dim %d, intermediate %d; want 4, 8 (hidden/heads), 96 (verbatim)",
			cfg.NumKeyValueHeads, cfg.HeadDim, cfg.IntermediateSize)
	}
	if cfg.NormKind != NormRMS || cfg.RMSNormEps != 1e-5 || cfg.NormPlacement != NormSandwich {
		t.Errorf("norm kind %v eps %g placement %v; want RMSNorm, 1e-5, sandwich", cfg.NormKind, cfg.RMSNormEps, cfg.NormPlacement)
	}
	if !cfg.TieWordEmbeddings || cfg.AttentionBias || cfg.MLPBias || cfg.NonGatedMLP || cfg.HiddenAct != ActSiLU {
		t.Errorf("tie %v attention bias %v mlp bias %v non-gated %v act %v; want tied, bias-free, gated SiLU",
			cfg.TieWordEmbeddings, cfg.AttentionBias, cfg.MLPBias, cfg.NonGatedMLP, cfg.HiddenAct)
	}
	if cfg.QKNorm != QKNormPerHead || !cfg.AttnOutputGate || cfg.AttnGateAct != AttnGateSigmoid || cfg.AttnGateFusedInQ {
		t.Errorf("qk norm %v, gate %v/%v; want per-head QK norm and a sigmoid output gate", cfg.QKNorm, cfg.AttnOutputGate, cfg.AttnGateAct)
	}
	if cfg.ShortConv != (ShortConvConfig{KernelSize: 7}) {
		t.Errorf("short conv %+v; want kernel 7, no bias", cfg.ShortConv)
	}
	if cfg.EmbeddingMultiplier != 1 || cfg.ResidualMultiplier != 1 || cfg.AttentionScale != 1/2.8284271247461903 {
		t.Errorf("embedding multiplier %g, residual multiplier %g, attention scale %g; want 1, 1, head_dim^-0.5",
			cfg.EmbeddingMultiplier, cfg.ResidualMultiplier, cfg.AttentionScale)
	}
	// "full_attention" if i % 4 == 2 else "sliding_attention" if i % 4 == 0 and i > 0 else "conv".
	full := RoPE{Type: "proportional", Theta: 1e6, RotaryDim: 4, Factor: 1} // partial_rotary_factor 0.5 of head_dim 8
	sliding := RoPE{Type: "default", Theta: 1e4, RotaryDim: 8}
	wantLayers := []struct {
		conv   bool
		window int
		rope   RoPE
	}{
		{conv: true}, {conv: true}, {rope: full}, {conv: true}, {window: 256, rope: sliding},
		{conv: true}, {rope: full}, {conv: true}, {window: 256, rope: sliding}, {conv: true},
	}
	for i, w := range wantLayers {
		lc := cfg.Layers[i]
		if lc.IsShortConv != w.conv || lc.SlidingWindow != w.window || lc.UseRoPE == w.conv || lc.RoPE != w.rope ||
			lc.NormPlacement != NormSandwich || lc.NumKeyValueHeads != 4 || lc.HeadDim != 8 {
			t.Errorf("layer %d = %+v, want conv=%v window=%d rope=%+v", i, lc, w.conv, w.window, w.rope)
		}
	}
	if cfg.RopeTheta != 1e6 || cfg.RopeType != "proportional" {
		t.Errorf("summary RoPE theta %g type %q; want the full-attention layers' 1e6, proportional", cfg.RopeTheta, cfg.RopeType)
	}
}

// TestParseLFM3Fixture parses the committed lfm3-tiny config, whose
// rope_parameters carries flat rope_theta / rope_type keys beside the
// per-layer-type entries.
func TestParseLFM3Fixture(t *testing.T) {
	t.Parallel()
	data, err := os.ReadFile(filepath.Join("..", "testdata", "lfm3-tiny", "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := Parse(data)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if cfg.NumAttentionHeads != 4 || cfg.NumKeyValueHeads != 2 || cfg.HeadDim != 16 || cfg.ShortConv.KernelSize != 7 {
		t.Errorf("heads %d kv %d head_dim %d kernel %d", cfg.NumAttentionHeads, cfg.NumKeyValueHeads, cfg.HeadDim, cfg.ShortConv.KernelSize)
	}
	want := []LayerConfig{
		{IsShortConv: true},
		{UseRoPE: true, RoPE: RoPE{Type: "proportional", Theta: 1e6, RotaryDim: 8, Factor: 1}},
		{IsShortConv: true},
		{UseRoPE: true, SlidingWindow: 4, RoPE: RoPE{Type: "default", Theta: 1e4, RotaryDim: 16}},
	}
	for i, w := range want {
		lc := cfg.Layers[i]
		if lc.IsShortConv != w.IsShortConv || lc.UseRoPE != w.UseRoPE || lc.SlidingWindow != w.SlidingWindow || lc.RoPE != w.RoPE {
			t.Errorf("layer %d = %+v, want %+v", i, lc, w)
		}
	}
}

// TestParseLFM3Options covers each key away from its class default.
func TestParseLFM3Options(t *testing.T) {
	t.Parallel()

	parse := func(t *testing.T, extra string) Llama {
		t.Helper()
		cfg, err := Parse(c12Minimal("lfm3", 4, extra))
		if err != nil {
			t.Fatalf("Parse(%s): %v", extra, err)
		}
		return cfg
	}
	layerKinds := func(cfg Llama) []string {
		out := make([]string, len(cfg.Layers))
		for i, lc := range cfg.Layers {
			switch {
			case lc.IsShortConv:
				out[i] = "conv"
			case lc.SlidingWindow > 0:
				out[i] = "sliding"
			default:
				out[i] = "full"
			}
		}
		return out
	}

	t.Run("layer_types and sliding_window", func(t *testing.T) {
		cfg := parse(t, `,"sliding_window":3,"layer_types":["sliding_attention","full_attention","conv","conv","sliding_attention"]`)
		if got, want := layerKinds(cfg), []string{"sliding", "full", "conv", "conv", "sliding"}; !slices.Equal(got, want) {
			t.Errorf("layers = %v, want %v", got, want)
		}
		if cfg.Layers[0].SlidingWindow != 3 || cfg.Layers[1].SlidingWindow != 0 {
			t.Errorf("windows = %d, %d; want 3 on the sliding layer and none on the full one", cfg.Layers[0].SlidingWindow, cfg.Layers[1].SlidingWindow)
		}
	})
	t.Run("null layer_types, rope_parameters and head_dim take the defaults", func(t *testing.T) {
		cfg := parse(t, `,"layer_types":null,"rope_parameters":null,"head_dim":null`)
		if got, want := layerKinds(cfg), []string{"conv", "conv", "full", "conv", "sliding"}; !slices.Equal(got, want) {
			t.Errorf("layers = %v, want %v", got, want)
		}
		if cfg.HeadDim != 8 || cfg.Layers[2].RoPE.Theta != 1e6 || cfg.Layers[2].RoPE.RotaryDim != 4 || cfg.Layers[4].RoPE.Theta != 1e4 {
			t.Errorf("head_dim %d, full RoPE %+v, sliding RoPE %+v", cfg.HeadDim, cfg.Layers[2].RoPE, cfg.Layers[4].RoPE)
		}
	})
	t.Run("null sliding_window without a sliding layer", func(t *testing.T) {
		cfg := parse(t, `,"sliding_window":null,"layer_types":["conv","full_attention","conv","conv","full_attention"]`)
		if got, want := layerKinds(cfg), []string{"conv", "full", "conv", "conv", "full"}; !slices.Equal(got, want) {
			t.Errorf("layers = %v, want %v", got, want)
		}
	})
	t.Run("use_sandwich_norm false", func(t *testing.T) {
		cfg := parse(t, `,"use_sandwich_norm":false`)
		if cfg.NormPlacement != NormPre || cfg.Layers[0].NormPlacement != NormPre {
			t.Errorf("placement = %v / %v, want pre-norm", cfg.NormPlacement, cfg.Layers[0].NormPlacement)
		}
		if cfg := parse(t, `,"use_sandwich_norm":true`); cfg.NormPlacement != NormSandwich {
			t.Errorf("placement = %v, want sandwich", cfg.NormPlacement)
		}
	})
	t.Run("conv_bias, conv_L_cache and norm_eps", func(t *testing.T) {
		cfg := parse(t, `,"conv_bias":true,"conv_L_cache":3,"norm_eps":0.001`)
		if cfg.ShortConv != (ShortConvConfig{KernelSize: 3, Bias: true}) || cfg.RMSNormEps != 1e-3 {
			t.Errorf("short conv %+v eps %g", cfg.ShortConv, cfg.RMSNormEps)
		}
	})
	t.Run("tie_word_embeddings and its tie_embedding alias", func(t *testing.T) {
		for _, extra := range []string{`,"tie_word_embeddings":false`, `,"tie_embedding":false`, `,"tie_embedding":false,"tie_word_embeddings":false`} {
			if parse(t, extra).TieWordEmbeddings {
				t.Errorf("%s: embeddings tied, want untied", extra)
			}
		}
		if !parse(t, `,"tie_embedding":true`).TieWordEmbeddings {
			t.Errorf("tie_embedding=true: embeddings untied")
		}
	})
	t.Run("head_dim and num_key_value_heads", func(t *testing.T) {
		cfg := parse(t, `,"head_dim":12,"num_key_value_heads":2`)
		if cfg.HeadDim != 12 || cfg.NumKeyValueHeads != 2 || cfg.Layers[2].RoPE.RotaryDim != 6 {
			t.Errorf("head_dim %d kv %d full RoPE %+v; want 12, 2, rotary dim 6", cfg.HeadDim, cfg.NumKeyValueHeads, cfg.Layers[2].RoPE)
		}
	})
	t.Run("head_dim is the floor of hidden/heads", func(t *testing.T) {
		cfg, err := Parse([]byte(`{"model_type":"lfm3","vocab_size":8,"hidden_size":20,"intermediate_size":8,"num_hidden_layers":3,
			"num_attention_heads":3,"num_key_value_heads":3,"max_position_embeddings":16}`))
		if err != nil {
			t.Fatalf("Parse: %v", err)
		}
		if cfg.HeadDim != 6 {
			t.Errorf("head_dim = %d, want 20 // 3 = 6", cfg.HeadDim)
		}
	})
	t.Run("rope_parameters", func(t *testing.T) {
		// int(0.7 * 8) // 2 = 2 rotated pairs on the full layers; the whole head
		// on the sliding ones at another theta.
		cfg := parse(t, `,"rope_parameters":{"full_attention":{"rope_type":"default","rope_theta":500.0,"partial_rotary_factor":0.7},`+
			`"sliding_attention":{"rope_type":"default","rope_theta":20.0,"partial_rotary_factor":1.0},"rope_theta":1000000.0,"rope_type":"default"}`)
		if got, want := cfg.Layers[2].RoPE, (RoPE{Type: "proportional", Theta: 500, RotaryDim: 4, Factor: 1}); got != want {
			t.Errorf("full RoPE = %+v, want %+v", got, want)
		}
		if got, want := cfg.Layers[4].RoPE, (RoPE{Type: "default", Theta: 20, RotaryDim: 8}); got != want {
			t.Errorf("sliding RoPE = %+v, want %+v", got, want)
		}
		// An entry is needed only for the layer types in use.
		cfg = parse(t, `,"layer_types":["conv","full_attention","conv","conv","conv"],"rope_parameters":{"full_attention":{"rope_type":"default","rope_theta":9.0},"sliding_attention":null}`)
		if got, want := cfg.Layers[1].RoPE, (RoPE{Type: "default", Theta: 9, RotaryDim: 8}); got != want || cfg.RopeTheta != 9 {
			t.Errorf("full RoPE = %+v (summary theta %g), want %+v", got, cfg.RopeTheta, want)
		}
		// With no full-attention layer the summary is the sliding layers'.
		cfg = parse(t, `,"layer_types":["conv","sliding_attention","conv","conv","conv"]`)
		if cfg.RopeTheta != 1e4 || cfg.RopeType != "default" {
			t.Errorf("summary RoPE theta %g type %q, want 1e4 default", cfg.RopeTheta, cfg.RopeType)
		}
	})
}

func TestParseLFM3Rejections(t *testing.T) {
	t.Parallel()

	const full = `"full_attention":{"rope_type":"default","rope_theta":1000000.0,"partial_rotary_factor":0.5}`
	const sliding = `"sliding_attention":{"rope_type":"default","rope_theta":10000.0}`
	cases := []struct {
		modelType string
		heads     int
		extra     string
		wantSub   string
	}{
		// LFM2's other keys are not Lfm3Config fields.
		{"lfm3", 4, `,"block_multiple_of":256`, "block_multiple_of is an lfm2 key"},
		{"lfm3", 4, `,"block_ffn_dim_multiplier":1.0`, "block_ffn_dim_multiplier is an lfm2 key"},
		{"lfm3", 4, `,"block_ffn_dim_multiplier":null`, "block_ffn_dim_multiplier is an lfm2 key"},
		{"lfm3", 4, `,"block_auto_adjust_ff_dim":false`, "block_auto_adjust_ff_dim is an lfm2 key"},
		{"lfm3", 4, `,"full_attn_idxs":[2]`, "full_attn_idxs is an lfm2 key"},
		{"lfm3", 4, `,"block_ff_dim":96`, "block_ff_dim is an lfm2 key"},
		// Options the forward does not implement.
		{"lfm3", 4, `,"attention_bias":true`, "attention_bias=true is not implemented for lfm3"},
		{"lfm3", 4, `,"mlp_bias":true`, "mlp_bias=true is not implemented"},
		{"lfm3", 4, `,"hidden_act":"gelu"`, `unsupported hidden_act "gelu"`},
		{"lfm3", 4, `,"rope_theta":10000.0`, "top-level rope_theta is not implemented for lfm3"},
		{"lfm3", 4, `,"rope_scaling":{"rope_type":"yarn","factor":2.0}`, "rope_scaling is not implemented for lfm3"},
		{"lfm3", 4, `,"partial_rotary_factor":0.5`, "top-level partial_rotary_factor is not implemented for lfm3"},
		{"lfm3", 4, `,"rms_norm_eps":1e-6`, "rms_norm_eps is not used by lfm3"},
		{"lfm3", 4, `,"headwise_attn_output_gate":true`, "headwise_attn_output_gate is only implemented for spark2_5"},
		{"lfm3", 4, `,"gate_attn_act_mode":"sigmoid"`, "gate_attn_act_mode=\"sigmoid\" is only implemented for spark2_5"},
		{"lfm3", 4, `,"attn_output_gate":true`, "attn_output_gate is not implemented"},
		// Values.
		{"lfm3", 4, `,"num_key_value_heads":null`, "num_key_value_heads=null is not implemented for lfm3"},
		{"lfm3", 6, ``, "num_attention_heads (6) must be a positive multiple of num_key_value_heads (4)"},
		{"lfm3", 4, `,"head_dim":7`, "head_dim must be a positive even integer"},
		{"lfm3", 4, `,"norm_eps":0`, "norm_eps must be positive"},
		{"lfm3", 4, `,"conv_L_cache":0`, "conv_L_cache must be positive"},
		{"lfm3", 4, `,"tie_embedding":false,"tie_word_embeddings":true`, "conflicting tie_embedding"},
		// Layer types and windows.
		{"lfm3", 4, `,"layer_types":["conv","full_attention"]`, "layer_types length (2) != num_hidden_layers (5)"},
		{"lfm3", 4, `,"layer_types":[]`, "layer_types length (0) != num_hidden_layers (5)"},
		{"lfm3", 4, `,"layer_types":["conv","linear_attention","conv","conv","conv"]`, `layer_types[1] = "linear_attention" is not implemented for lfm3`},
		{"lfm3", 4, `,"sliding_window":null`, "lfm3 layer 4 is sliding_attention but sliding_window is null"},
		{"lfm3", 4, `,"sliding_window":0`, "sliding_window must be positive"},
		{"lfm3", 4, `,"sliding_window":-1`, "sliding_window must be non-negative"},
		// rope_parameters.
		{"lfm3", 4, `,"rope_parameters":{` + full + `}`, "rope_parameters has no entry for the sliding_attention layers"},
		{"lfm3", 4, `,"rope_parameters":{` + sliding + `}`, "rope_parameters has no entry for the full_attention layers"},
		{"lfm3", 4, `,"rope_parameters":{` + full + `,"sliding_attention":null}`, "rope_parameters has no entry for the sliding_attention layers"},
		{"lfm3", 4, `,"rope_parameters":{"rope_type":"default","rope_theta":1000000.0}`, "rope_parameters has no entry for the full_attention layers"},
		{"lfm3", 4, `,"rope_parameters":{` + full + `,` + sliding + `,"conv":{"rope_type":"default","rope_theta":1.0}}`, `rope_parameters key "conv" is not implemented for lfm3`},
		{"lfm3", 4, `,"rope_parameters":{` + full + `,` + sliding + `,"truncate":false}`, `rope_parameters key "truncate" is not implemented for lfm3`},
		{"lfm3", 4, `,"rope_parameters":{` + full + `,"sliding_attention":{"rope_type":"yarn","rope_theta":10000.0,"factor":2.0}}`, "rope_parameters.sliding_attention.factor is not implemented for lfm3"},
		{"lfm3", 4, `,"rope_parameters":{` + full + `,"sliding_attention":{"rope_type":"yarn","rope_theta":10000.0}}`, `rope_parameters.sliding_attention.rope_type="yarn" is not implemented for lfm3`},
		{"lfm3", 4, `,"rope_parameters":{` + full + `,"sliding_attention":{"rope_type":"linear","rope_theta":10000.0}}`, `rope_type="linear" is not implemented for lfm3`},
		{"lfm3", 4, `,"rope_parameters":{"full_attention":{"rope_type":"dynamic","rope_theta":10000.0},` + sliding + `}`, `rope_parameters.full_attention.rope_type="dynamic" is not implemented for lfm3`},
		{"lfm3", 4, `,"rope_parameters":{"full_attention":{"rope_type":"longrope","rope_theta":10000.0},` + sliding + `}`, `rope_type="longrope" is not implemented for lfm3`},
		{"lfm3", 4, `,"rope_parameters":{"full_attention":{"type":"default","rope_theta":10000.0},` + sliding + `}`, "rope_parameters.full_attention.type is not implemented for lfm3"},
		{"lfm3", 4, `,"rope_parameters":{"full_attention":{"rope_theta":10000.0},` + sliding + `}`, "rope_parameters.full_attention.rope_type is required for lfm3"},
		{"lfm3", 4, `,"rope_parameters":{"full_attention":{"rope_type":"default"},` + sliding + `}`, "rope_parameters.full_attention.rope_theta is required for lfm3"},
		{"lfm3", 4, `,"rope_parameters":{"full_attention":{"rope_type":"default","rope_theta":0},` + sliding + `}`, "rope_parameters.full_attention.rope_theta must be positive, got 0"},
		{"lfm3", 4, `,"rope_parameters":{"full_attention":{"rope_type":"default","rope_theta":null},` + sliding + `}`, "rope_parameters.full_attention.rope_theta must be positive, got null"},
		{"lfm3", 4, `,"rope_parameters":{` + full + `,"sliding_attention":{"rope_type":"default","rope_theta":10000.0,"partial_rotary_factor":1.5}}`, "rope_parameters.sliding_attention.partial_rotary_factor must be in (0, 1], got 1.5"},
		{"lfm3", 4, `,"rope_parameters":{` + full + `,"sliding_attention":{"rope_type":"default","rope_theta":10000.0,"partial_rotary_factor":0}}`, "partial_rotary_factor must be in (0, 1], got 0"},
		{"lfm3", 4, `,"rope_parameters":{` + full + `,"sliding_attention":{"rope_type":"default","rope_theta":10000.0,"partial_rotary_factor":0.2}}`, "partial_rotary_factor=0.2 with head_dim=8 rotates no dimensions"},
		{"lfm3", 4, `,"rope_parameters":[1,2]`, "parse rope_parameters"},
		{"lfm3", 4, `,"rope_parameters":{"full_attention":"default",` + sliding + `}`, "parse rope_parameters.full_attention"},
		// Every other family refuses LFM3's key, and LFM2's shared ones as before.
		{"lfm2", 4, `,"use_sandwich_norm":true`, `use_sandwich_norm is only implemented for lfm3, not "lfm2"`},
		{"llama", 4, `,"use_sandwich_norm":false`, `use_sandwich_norm is only implemented for lfm3, not "llama"`},
		{"llama", 4, `,"norm_eps":1e-5`, `norm_eps is only implemented for lfm2 and lfm3, not "llama"`},
		{"llama", 4, `,"conv_bias":false`, `conv_bias is only implemented for lfm2 and lfm3, not "llama"`},
		{"llama", 4, `,"conv_L_cache":7`, `conv_L_cache is only implemented for lfm2 and lfm3, not "llama"`},
		{"llama", 4, `,"tie_embedding":true`, `tie_embedding is only implemented for lfm2 and lfm3, not "llama"`},
		{"llama", 4, `,"layer_types":["conv","conv","conv","conv","conv"]`, "layer_types is not implemented"},
	}
	for _, tc := range cases {
		_, err := Parse(c12Minimal(tc.modelType, tc.heads, tc.extra))
		if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
			t.Errorf("%s %s: err = %v, want it to contain %q", tc.modelType, tc.extra, err, tc.wantSub)
		}
	}
}
