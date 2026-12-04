package config_test

import (
	"math"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/refforward/config"
)

func TestLoadC8NemotronHFixtures(t *testing.T) {
	t.Parallel()

	t.Run("nemotron_tiny", func(t *testing.T) {
		t.Parallel()
		cfg, err := config.LoadFile(filepath.Join("..", "testdata", "nemotron-tiny", "config.json"))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.ModelType != "nemotron_h" || !cfg.SingleOpLayers || !cfg.NonGatedMLP {
			t.Fatalf("unexpected model flags: type=%q singleOp=%v nonGated=%v", cfg.ModelType, cfg.SingleOpLayers, cfg.NonGatedMLP)
		}
		if cfg.VocabSize != 256 || cfg.HiddenSize != 64 || cfg.NumHiddenLayers != 5 ||
			cfg.NumAttentionHeads != 4 || cfg.NumKeyValueHeads != 2 || cfg.HeadDim != 16 || cfg.IntermediateSize != 128 {
			t.Fatalf("unexpected dims: %+v", cfg)
		}
		if cfg.HiddenAct != config.ActReLU2 || cfg.NormKind != config.NormRMS || cfg.RMSNormEps != 1e-5 {
			t.Fatalf("unexpected act/norm: act=%v kind=%v eps=%g", cfg.HiddenAct, cfg.NormKind, cfg.RMSNormEps)
		}
		if cfg.Mamba2.NumHeads != 8 || cfg.Mamba2.HeadDim != 8 || cfg.Mamba2.StateSize != 16 ||
			cfg.Mamba2.NumGroups != 1 || cfg.Mamba2.NormGroups != 1 || cfg.Mamba2.ConvKernelSize != 4 ||
			!cfg.Mamba2.ConvBias || cfg.Mamba2.ProjBias ||
			cfg.Mamba2.TimeStepLimit[0] != 0.001 || !math.IsInf(cfg.Mamba2.TimeStepLimit[1], 1) {
			t.Fatalf("unexpected Mamba2 config: %+v", cfg.Mamba2)
		}
		// Pattern: [mamba, attention, mlp, mamba, attention]
		wantMamba := []bool{true, false, false, true, false}
		wantMLP := []bool{false, false, true, false, false}
		for i, lc := range cfg.Layers {
			if lc.IsMamba2 != wantMamba[i] || lc.IsMLPOnly != wantMLP[i] || lc.IsMoE || lc.UseRoPE {
				t.Errorf("layer %d: got %+v", i, lc)
			}
		}
	})

	t.Run("nemotron3nano_tiny", func(t *testing.T) {
		t.Parallel()
		cfg, err := config.LoadFile(filepath.Join("..", "testdata", "nemotron3nano-tiny", "config.json"))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.NumHiddenLayers != 6 {
			t.Fatalf("NumHiddenLayers = %d, want 6", cfg.NumHiddenLayers)
		}
		if cfg.MoE.NumExperts != 4 || cfg.MoE.NumExpertsPerTok != 2 ||
			cfg.MoE.IntermediateSize != 32 || cfg.MoE.SharedExpertIntermediate != 64 ||
			cfg.MoE.Router != config.RouterSigmoid || !cfg.MoE.NormTopKProb ||
			cfg.MoE.NormTopKEps != 1e-20 || cfg.MoE.RoutedScalingFactor != 2.5 ||
			!cfg.MoE.HasCorrectionBias || cfg.MoE.NumGroups != 1 || cfg.MoE.TopKGroup != 1 {
			t.Fatalf("unexpected MoE config: %+v", cfg.MoE)
		}
		// Pattern: [linear_attention, moe, linear_attention, full_attention, linear_attention, moe]
		wantMamba := []bool{true, false, true, false, true, false}
		wantMoE := []bool{false, true, false, false, false, true}
		for i, lc := range cfg.Layers {
			if lc.IsMamba2 != wantMamba[i] || lc.IsMoE != wantMoE[i] || lc.IsMLPOnly || lc.UseRoPE {
				t.Errorf("layer %d: got %+v", i, lc)
			}
		}
	})
}

func TestParseC8NemotronHOptionsAndRejections(t *testing.T) {
	t.Parallel()

	t.Run("hybrid_override_pattern_biases_groups_and_latent", func(t *testing.T) {
		t.Parallel()
		cfg, err := config.Parse([]byte(`{
			"model_type": "nemotron_h",
			"vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
			"num_attention_heads": 4, "num_key_value_heads": 2, "attention_head_dim": 16,
			"hybrid_override_pattern": "ME*-",
			"mamba_num_heads": 8, "mamba_head_dim": 8, "ssm_state_size": 8,
			"n_groups": 4, "conv_kernel": 3, "use_conv_bias": false, "use_bias": true,
			"mlp_bias": true, "time_step_min": 0.05,
			"n_routed_experts": 8, "num_experts_per_tok": 2,
			"moe_intermediate_size": 24, "moe_shared_expert_intermediate_size": 48,
			"moe_latent_size": 16, "n_group": 2, "topk_group": 1,
			"norm_topk_prob": false, "routed_scaling_factor": 1.5,
			"layer_norm_epsilon": 1e-4
		}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.NumHiddenLayers != 4 || cfg.HeadDim != 16 || cfg.RMSNormEps != 1e-4 || !cfg.MLPBias {
			t.Fatalf("unexpected basic config: %+v", cfg)
		}
		if cfg.Mamba2.NumGroups != 4 || cfg.Mamba2.NormGroups != 4 ||
			cfg.Mamba2.ConvBias || !cfg.Mamba2.ProjBias || cfg.Mamba2.TimeStepLimit[0] != 0.05 {
			t.Fatalf("unexpected Mamba2 config: %+v", cfg.Mamba2)
		}
		if cfg.MoE.LatentSize != 16 || cfg.MoE.NumGroups != 2 || cfg.MoE.TopKGroup != 1 ||
			cfg.MoE.NormTopKProb || cfg.MoE.RoutedScalingFactor != 1.5 {
			t.Fatalf("unexpected MoE config: %+v", cfg.MoE)
		}
		if !cfg.Layers[0].IsMamba2 || !cfg.Layers[1].IsMoE || cfg.Layers[2].IsMamba2 || cfg.Layers[2].IsMoE || cfg.Layers[2].IsMLPOnly || !cfg.Layers[3].IsMLPOnly {
			t.Fatalf("unexpected layers for ME*-: %+v", cfg.Layers)
		}
	})

	rejectCases := []struct {
		name    string
		json    string
		wantSub string
	}{
		{
			name:    "unknown_pattern_char",
			json:    `{"model_type":"nemotron_h","vocab_size":64,"hidden_size":32,"num_attention_heads":2,"hybrid_override_pattern":"MX"}`,
			wantSub: "hybrid_override_pattern",
		},
		{
			name:    "unknown_mlp_hidden_act",
			json:    `{"model_type":"nemotron_h","vocab_size":64,"hidden_size":32,"num_attention_heads":2,"mlp_hidden_act":"silu"}`,
			wantSub: "mlp_hidden_act",
		},
		{
			name:    "hidden_act_rejected",
			json:    `{"model_type":"nemotron_h","vocab_size":64,"hidden_size":32,"num_attention_heads":2,"hidden_act":"silu"}`,
			wantSub: "hidden_act",
		},
		{
			name:    "unknown_mamba_hidden_act",
			json:    `{"model_type":"nemotron_h","vocab_size":64,"hidden_size":32,"num_attention_heads":2,"num_key_value_heads":2,"mamba_hidden_act":"gelu"}`,
			wantSub: "mamba_hidden_act",
		},
		{
			name:    "attention_bias_rejected",
			json:    `{"model_type":"nemotron_h","vocab_size":64,"hidden_size":32,"num_attention_heads":2,"num_key_value_heads":2,"attention_bias":true}`,
			wantSub: "attention_bias",
		},
		{
			name:    "rope_theta_rejected",
			json:    `{"model_type":"nemotron_h","vocab_size":64,"hidden_size":32,"num_attention_heads":2,"num_key_value_heads":2,"rope_theta":10000}`,
			wantSub: "rope_theta",
		},
		{
			name:    "sliding_window_rejected",
			json:    `{"model_type":"nemotron_h","vocab_size":64,"hidden_size":32,"num_attention_heads":2,"num_key_value_heads":2,"sliding_window":16}`,
			wantSub: "sliding_window",
		},
		{
			name:    "mamba_proj_bias_without_use_bias",
			json:    `{"model_type":"nemotron_h","vocab_size":64,"hidden_size":32,"num_attention_heads":2,"num_key_value_heads":2,"mamba_proj_bias":true}`,
			wantSub: "mamba_proj_bias",
		},
		{
			name:    "n_groups_not_dividing_mamba_num_heads",
			json:    `{"model_type":"nemotron_h","vocab_size":64,"hidden_size":32,"num_attention_heads":2,"num_key_value_heads":2,"mamba_num_heads":8,"n_groups":3}`,
			wantSub: "n_groups",
		},
		{
			name:    "conflicting_num_hidden_layers_and_pattern",
			json:    `{"model_type":"nemotron_h","vocab_size":64,"hidden_size":32,"num_attention_heads":2,"num_key_value_heads":2,"num_hidden_layers":5,"hybrid_override_pattern":"M*"}`,
			wantSub: "num_hidden_layers",
		},
		{
			name:    "n_shared_experts_not_one_on_moe",
			json:    `{"model_type":"nemotron_h","vocab_size":64,"hidden_size":32,"num_attention_heads":2,"num_key_value_heads":2,"hybrid_override_pattern":"ME","n_shared_experts":2}`,
			wantSub: "n_shared_experts",
		},
		{
			name:    "conflicting_layer_norm_epsilon_and_rms_norm_eps",
			json:    `{"model_type":"nemotron_h","vocab_size":64,"hidden_size":32,"num_attention_heads":2,"num_key_value_heads":2,"layer_norm_epsilon":1e-5,"rms_norm_eps":1e-6}`,
			wantSub: "conflicting layer_norm_epsilon",
		},
		{
			name:    "tie_word_embeddings_true_rejected",
			json:    `{"model_type":"nemotron_h","vocab_size":64,"hidden_size":32,"num_attention_heads":2,"tie_word_embeddings":true}`,
			wantSub: "tie_word_embeddings",
		},
		{
			name:    "llama_hybrid_override_pattern_rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"hybrid_override_pattern":"M"}`,
			wantSub: "hybrid_override_pattern",
		},
		{
			name:    "llama_mlp_hidden_act_rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"mlp_hidden_act":"relu2"}`,
			wantSub: "mlp_hidden_act",
		},
		{
			name:    "granite_moe_latent_size_rejected",
			json:    `{"model_type":"granitemoehybrid","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"mamba_n_heads":4,"moe_latent_size":16}`,
			wantSub: "moe_latent_size",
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

func TestNemotronHMambaDtMin(t *testing.T) {
	t.Parallel()
	cfg, err := config.Parse([]byte(`{
		"model_type": "nemotron_h",
		"vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
		"num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 16,
		"hybrid_override_pattern": "M*",
		"mamba_num_heads": 4, "mamba_head_dim": 8, "n_groups": 2, "ssm_state_size": 8,
		"mamba_dt_min": 0.02
	}`))
	if err != nil {
		t.Fatalf("Parse(mamba_dt_min): %v", err)
	}
	if cfg.Mamba2.TimeStepLimit[0] != 0.02 {
		t.Fatalf("TimeStepLimit[0] = %g, want 0.02", cfg.Mamba2.TimeStepLimit[0])
	}
	if _, err := config.Parse([]byte(`{
		"model_type": "nemotron_h",
		"vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
		"num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 16,
		"hybrid_override_pattern": "M*",
		"mamba_num_heads": 4, "mamba_head_dim": 8, "n_groups": 2, "ssm_state_size": 8,
		"time_step_min": 0.01, "mamba_dt_min": 0.02
	}`)); err == nil {
		t.Fatal("expected error on conflicting time_step_min and mamba_dt_min")
	}
	if _, err := config.Parse([]byte(`{
		"model_type": "llama",
		"vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
		"num_hidden_layers": 1, "num_attention_heads": 2,
		"mamba_dt_min": 0.02
	}`)); err == nil {
		t.Fatal("expected error on mamba_dt_min for llama")
	}
}
