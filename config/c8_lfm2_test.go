package config_test

import (
	"math"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/refforward/config"
)

func TestLoadC8LFM2Fixtures(t *testing.T) {
	t.Parallel()

	cfg, err := config.LoadFile(filepath.Join("..", "testdata", "lfm2-tiny", "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.ModelType != "lfm2" {
		t.Fatalf("ModelType = %q, want lfm2", cfg.ModelType)
	}
	if cfg.VocabSize != 256 || cfg.HiddenSize != 64 || cfg.NumHiddenLayers != 4 ||
		cfg.NumAttentionHeads != 4 || cfg.NumKeyValueHeads != 2 || cfg.HeadDim != 16 {
		t.Fatalf("unexpected dims: %+v", cfg)
	}
	if cfg.IntermediateSize != 128 {
		t.Fatalf("IntermediateSize = %d, want 128 (block_auto_adjust_ff_dim=false)", cfg.IntermediateSize)
	}
	if cfg.NormKind != config.NormRMS || cfg.RMSNormEps != 1e-5 {
		t.Fatalf("unexpected norm: kind=%v eps=%g", cfg.NormKind, cfg.RMSNormEps)
	}
	if cfg.QKNorm != config.QKNormPerHead || cfg.NormPlacement != config.NormPre {
		t.Fatalf("unexpected QKNorm/NormPlacement: %v / %v", cfg.QKNorm, cfg.NormPlacement)
	}
	if !cfg.TieWordEmbeddings || cfg.AttentionBias {
		t.Fatalf("unexpected tie/bias: tie=%v bias=%v", cfg.TieWordEmbeddings, cfg.AttentionBias)
	}
	if cfg.RopeTheta != 10000000.0 || cfg.RopeType != "default" {
		t.Fatalf("unexpected RoPE: theta=%g type=%q", cfg.RopeTheta, cfg.RopeType)
	}
	if cfg.ShortConv.KernelSize != 3 || cfg.ShortConv.Bias {
		t.Fatalf("unexpected ShortConv: %+v", cfg.ShortConv)
	}
	if want := 1.0 / math.Sqrt(16); math.Abs(cfg.AttentionScale-want) > 1e-15 {
		t.Fatalf("AttentionScale = %.16g, want %.16g", cfg.AttentionScale, want)
	}
	wantConv := []bool{true, false, true, true}
	for i, want := range wantConv {
		lc := cfg.Layers[i]
		if lc.IsShortConv != want {
			t.Errorf("layer %d: IsShortConv = %v, want %v", i, lc.IsShortConv, want)
		}
		if lc.UseRoPE != !want {
			t.Errorf("layer %d: UseRoPE = %v, want %v", i, lc.UseRoPE, !want)
		}
		if lc.IntermediateSize != 128 {
			t.Errorf("layer %d: IntermediateSize = %d, want 128", i, lc.IntermediateSize)
		}
	}
}

func TestParseC8LFM2OptionsAndRejections(t *testing.T) {
	t.Parallel()

	t.Run("defaults_auto_adjust_and_all_full_attn", func(t *testing.T) {
		t.Parallel()
		// Lfm2Config defaults: norm_eps=1e-5, default_theta=1e6, tie_word_embeddings=true,
		// conv_L_cache=3, conv_bias=false, block_auto_adjust_ff_dim=true,
		// block_ffn_dim_multiplier=1.0, block_multiple_of=256, all layers full_attention.
		cfg, err := config.Parse([]byte(`{
			"model_type": "lfm2",
			"vocab_size": 128, "hidden_size": 64, "intermediate_size": 12288,
			"num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2
		}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.RMSNormEps != 1e-5 || cfg.RopeTheta != 1000000.0 || !cfg.TieWordEmbeddings {
			t.Fatalf("unexpected defaults: eps=%g theta=%g tie=%v", cfg.RMSNormEps, cfg.RopeTheta, cfg.TieWordEmbeddings)
		}
		if cfg.ShortConv.KernelSize != 3 || cfg.ShortConv.Bias {
			t.Fatalf("unexpected ShortConv defaults: %+v", cfg.ShortConv)
		}
		// int(2*12288/3) = 8192 -> round up to multiple of 256 = 8192.
		if cfg.IntermediateSize != 8192 {
			t.Fatalf("IntermediateSize = %d, want 8192", cfg.IntermediateSize)
		}
		for i, lc := range cfg.Layers {
			if lc.IsShortConv || !lc.UseRoPE {
				t.Errorf("layer %d: expected full_attention default, got IsShortConv=%v UseRoPE=%v", i, lc.IsShortConv, lc.UseRoPE)
			}
		}
	})

	t.Run("auto_adjust_multiplier_and_multiple_of", func(t *testing.T) {
		t.Parallel()
		// int(2*100/3) = 66; int(1.3*66) = 85; round up to multiple of 16 -> 96.
		cfg, err := config.Parse([]byte(`{
			"model_type": "lfm2",
			"vocab_size": 64, "hidden_size": 32, "intermediate_size": 100,
			"num_hidden_layers": 2, "num_attention_heads": 2,
			"block_auto_adjust_ff_dim": true,
			"block_ffn_dim_multiplier": 1.3,
			"block_multiple_of": 16
		}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.IntermediateSize != 96 {
			t.Fatalf("IntermediateSize = %d, want 96", cfg.IntermediateSize)
		}
	})

	t.Run("auto_adjust_null_multiplier_skips_rounding", func(t *testing.T) {
		t.Parallel()
		// HF Lfm2MLP.__init__ places block_multiple_of rounding inside
		// `if config.block_ffn_dim_multiplier is not None:`, so explicit null
		// leaves int(2*100/3) = 66 unrounded.
		cfg, err := config.Parse([]byte(`{
			"model_type": "lfm2",
			"vocab_size": 64, "hidden_size": 32, "intermediate_size": 100,
			"num_hidden_layers": 2, "num_attention_heads": 2,
			"block_auto_adjust_ff_dim": true,
			"block_ffn_dim_multiplier": null,
			"block_multiple_of": 16
		}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.IntermediateSize != 66 {
			t.Fatalf("IntermediateSize = %d, want 66", cfg.IntermediateSize)
		}
	})

	t.Run("full_attn_idxs_mixed_and_empty", func(t *testing.T) {
		t.Parallel()
		cfg, err := config.Parse([]byte(`{
			"model_type": "lfm2",
			"vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
			"num_hidden_layers": 4, "num_attention_heads": 2,
			"block_auto_adjust_ff_dim": false,
			"full_attn_idxs": [1, 3],
			"conv_L_cache": 5, "conv_bias": true
		}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.ShortConv.KernelSize != 5 || !cfg.ShortConv.Bias {
			t.Fatalf("unexpected ShortConv: %+v", cfg.ShortConv)
		}
		wantConv := []bool{true, false, true, false}
		for i, want := range wantConv {
			if cfg.Layers[i].IsShortConv != want || cfg.Layers[i].UseRoPE != !want {
				t.Errorf("layer %d: IsShortConv=%v UseRoPE=%v, want %v/%v", i, cfg.Layers[i].IsShortConv, cfg.Layers[i].UseRoPE, want, !want)
			}
		}

		allConv, err := config.Parse([]byte(`{
			"model_type": "lfm2",
			"vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
			"num_hidden_layers": 2, "num_attention_heads": 2,
			"block_auto_adjust_ff_dim": false,
			"full_attn_idxs": []
		}`))
		if err != nil {
			t.Fatal(err)
		}
		for i, lc := range allConv.Layers {
			if !lc.IsShortConv || lc.UseRoPE {
				t.Errorf("empty full_attn_idxs layer %d: expected conv, got IsShortConv=%v UseRoPE=%v", i, lc.IsShortConv, lc.UseRoPE)
			}
		}
	})

	t.Run("legacy_aliases_and_agreeing_layer_types_full_attn_idxs", func(t *testing.T) {
		t.Parallel()
		cfg, err := config.Parse([]byte(`{
			"model_type": "lfm2",
			"vocab_size": 64, "hidden_size": 32, "block_ff_dim": 96,
			"num_hidden_layers": 3, "num_attention_heads": 2,
			"block_auto_adjust_ff_dim": false,
			"tie_embedding": false,
			"layer_types": ["conv", "full_attention", "conv"],
			"full_attn_idxs": [1]
		}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.IntermediateSize != 96 || cfg.TieWordEmbeddings {
			t.Fatalf("unexpected legacy alias resolution: inter=%d tie=%v", cfg.IntermediateSize, cfg.TieWordEmbeddings)
		}
	})

	rejectCases := []struct {
		name    string
		json    string
		wantSub string
	}{
		{
			name:    "lfm2_rms_norm_eps_rejected",
			json:    `{"model_type":"lfm2","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"rms_norm_eps":1e-5}`,
			wantSub: "rms_norm_eps",
		},
		{
			name:    "lfm2_attention_bias_rejected",
			json:    `{"model_type":"lfm2","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"attention_bias":true}`,
			wantSub: "attention_bias",
		},
		{
			name:    "lfm2_sliding_window_rejected",
			json:    `{"model_type":"lfm2","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"sliding_window":16}`,
			wantSub: "sliding_window",
		},
		{
			name:    "lfm2_sliding_attention_layer_type_rejected",
			json:    `{"model_type":"lfm2","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"layer_types":["conv","sliding_attention"]}`,
			wantSub: "sliding_attention",
		},
		{
			name:    "lfm2_unknown_layer_type_rejected",
			json:    `{"model_type":"lfm2","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"layer_types":["conv","linear_attention"]}`,
			wantSub: "linear_attention",
		},
		{
			name:    "lfm2_empty_layer_types_rejected",
			json:    `{"model_type":"lfm2","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"layer_types":[]}`,
			wantSub: "layer_types",
		},
		{
			name:    "lfm2_conflicting_layer_types_and_full_attn_idxs",
			json:    `{"model_type":"lfm2","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"layer_types":["conv","full_attention"],"full_attn_idxs":[0]}`,
			wantSub: "conflicting layer_types",
		},
		{
			name:    "lfm2_full_attn_idxs_out_of_range",
			json:    `{"model_type":"lfm2","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"full_attn_idxs":[2]}`,
			wantSub: "full_attn_idxs",
		},
		{
			name:    "lfm2_non_positive_conv_L_cache",
			json:    `{"model_type":"lfm2","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"conv_L_cache":0}`,
			wantSub: "conv_L_cache",
		},
		{
			name:    "lfm2_non_positive_block_multiple_of",
			json:    `{"model_type":"lfm2","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"block_multiple_of":0}`,
			wantSub: "block_multiple_of",
		},
		{
			name:    "lfm2_non_positive_block_ffn_dim_multiplier",
			json:    `{"model_type":"lfm2","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"block_ffn_dim_multiplier":0}`,
			wantSub: "block_ffn_dim_multiplier",
		},
		{
			name:    "lfm2_partial_rotary_rejected",
			json:    `{"model_type":"lfm2","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"partial_rotary_factor":0.5}`,
			wantSub: "partial_rotary_factor",
		},
		{
			name:    "lfm2_hidden_act_gelu_rejected",
			json:    `{"model_type":"lfm2","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"hidden_act":"gelu"}`,
			wantSub: "hidden_act",
		},
		{
			name:    "lfm2_conflicting_block_ff_dim",
			json:    `{"model_type":"lfm2","vocab_size":64,"hidden_size":32,"intermediate_size":64,"block_ff_dim":96,"num_hidden_layers":2,"num_attention_heads":2}`,
			wantSub: "block_ff_dim",
		},
		{
			name:    "lfm2_conflicting_tie_embedding",
			json:    `{"model_type":"lfm2","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"tie_word_embeddings":true,"tie_embedding":false}`,
			wantSub: "tie_embedding",
		},
		{
			name:    "lfm2_moe_model_type_rejected",
			json:    `{"model_type":"lfm2_moe","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2}`,
			wantSub: "lfm2_moe",
		},
		{
			name:    "llama_norm_eps_rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"norm_eps":1e-5}`,
			wantSub: "norm_eps",
		},
		{
			name:    "llama_conv_L_cache_rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"conv_L_cache":3}`,
			wantSub: "conv_L_cache",
		},
		{
			name:    "llama_conv_bias_rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"conv_bias":false}`,
			wantSub: "conv_bias",
		},
		{
			name:    "llama_full_attn_idxs_rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"full_attn_idxs":[0]}`,
			wantSub: "full_attn_idxs",
		},
		{
			name:    "llama_block_auto_adjust_ff_dim_rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"block_auto_adjust_ff_dim":false}`,
			wantSub: "block_auto_adjust_ff_dim",
		},
		{
			name:    "llama_block_ffn_dim_multiplier_null_rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"block_ffn_dim_multiplier":null}`,
			wantSub: "block_ffn_dim_multiplier",
		},
	}

	for _, tc := range rejectCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := config.Parse([]byte(tc.json))
			if err == nil {
				t.Fatalf("expected error containing %q, got nil", tc.wantSub)
			}
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("error = %q, want substring %q", err.Error(), tc.wantSub)
			}
		})
	}
}
