package config_test

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/refforward/config"
)

func TestLoadC8GraniteMoeHybridFixture(t *testing.T) {
	t.Parallel()
	root := os.Getenv("REFFORWARD_GOINFER_DIR")
	if root == "" {
		root = filepath.Join("..", "..", "goinfer")
	}
	cfgPath := filepath.Join(root, "testdata", "granite-tiny", "config.json")
	if _, err := os.Stat(cfgPath); err != nil {
		t.Skipf("gitignored goinfer granite-tiny fixture not found at %s (set REFFORWARD_GOINFER_DIR): %v", cfgPath, err)
	}

	cfg, err := config.LoadFile(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.ModelType != "granitemoehybrid" {
		t.Fatalf("ModelType = %q, want granitemoehybrid", cfg.ModelType)
	}
	if cfg.VocabSize != 256 || cfg.HiddenSize != 64 || cfg.NumHiddenLayers != 4 ||
		cfg.NumAttentionHeads != 4 || cfg.NumKeyValueHeads != 2 || cfg.HeadDim != 16 {
		t.Fatalf("unexpected dims: %+v", cfg)
	}
	if cfg.EmbeddingMultiplier != 12.0 || cfg.AttentionScale != 0.5 ||
		cfg.ResidualMultiplier != 0.22 || cfg.LogitsScaling != 6.0 {
		t.Fatalf("unexpected Granite multipliers: emb=%g attn=%g resid=%g logits=%g",
			cfg.EmbeddingMultiplier, cfg.AttentionScale, cfg.ResidualMultiplier, cfg.LogitsScaling)
	}
	if cfg.Mamba2.NumHeads != 8 || cfg.Mamba2.HeadDim != 16 || cfg.Mamba2.StateSize != 16 ||
		cfg.Mamba2.NumGroups != 1 || cfg.Mamba2.ConvKernelSize != 4 ||
		!cfg.Mamba2.ConvBias || cfg.Mamba2.ProjBias || cfg.Mamba2.ChunkSize != 256 ||
		cfg.Mamba2.TimeStepLimit[0] != 0.0 || !math.IsInf(cfg.Mamba2.TimeStepLimit[1], 1) {
		t.Fatalf("unexpected Mamba2 config: %+v", cfg.Mamba2)
	}
	if cfg.MoE.NumExperts != 8 || cfg.MoE.NumExpertsPerTok != 2 ||
		cfg.MoE.IntermediateSize != 128 || cfg.MoE.SharedExpertIntermediate != 128 ||
		cfg.MoE.Router != config.RouterSoftmax || !cfg.MoE.TopKBeforeActivation {
		t.Fatalf("unexpected MoE config: %+v", cfg.MoE)
	}
	wantMamba := []bool{true, false, true, true}
	for i, want := range wantMamba {
		lc := cfg.Layers[i]
		if lc.IsMamba2 != want {
			t.Errorf("layer %d: IsMamba2 = %v, want %v", i, lc.IsMamba2, want)
		}
		if lc.UseRoPE {
			t.Errorf("layer %d: UseRoPE = true, want false (position_embedding_type=null)", i)
		}
		if !lc.IsMoE {
			t.Errorf("layer %d: IsMoE = false, want true", i)
		}
	}
}

func TestParseC8GraniteMoeHybridOptionsAndRejections(t *testing.T) {
	t.Parallel()

	t.Run("defaults_auto_dhead_and_all_mamba", func(t *testing.T) {
		t.Parallel()
		cfg, err := config.Parse([]byte(`{
			"model_type": "granitemoehybrid",
			"vocab_size": 128, "hidden_size": 64, "intermediate_size": 128,
			"num_hidden_layers": 2, "num_attention_heads": 4,
			"mamba_n_heads": 8, "mamba_d_head": "auto"
		}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.Mamba2.HeadDim != 16 || cfg.Mamba2.NumGroups != 1 || cfg.Mamba2.StateSize != 256 ||
			cfg.Mamba2.ConvKernelSize != 4 || !cfg.Mamba2.ConvBias || cfg.Mamba2.ProjBias {
			t.Fatalf("unexpected Mamba2 defaults: %+v", cfg.Mamba2)
		}
		if cfg.EmbeddingMultiplier != 1.0 || cfg.AttentionScale != 1.0 ||
			cfg.ResidualMultiplier != 1.0 || cfg.LogitsScaling != 1.0 {
			t.Fatalf("unexpected Granite defaults: emb=%g attn=%g resid=%g logits=%g",
				cfg.EmbeddingMultiplier, cfg.AttentionScale, cfg.ResidualMultiplier, cfg.LogitsScaling)
		}
		if cfg.MoE.NumExperts != 8 || cfg.MoE.NumExpertsPerTok != 2 || cfg.MoE.SharedExpertIntermediate != 1024 {
			t.Fatalf("unexpected MoE defaults: %+v", cfg.MoE)
		}
		for i, lc := range cfg.Layers {
			if !lc.IsMamba2 || lc.UseRoPE || !lc.IsMoE {
				t.Errorf("layer %d: unexpected default layer %+v", i, lc)
			}
		}
	})

	t.Run("rope_dense_and_finite_time_step_limit", func(t *testing.T) {
		t.Parallel()
		cfg, err := config.Parse([]byte(`{
			"model_type": "granitemoehybrid",
			"vocab_size": 64, "hidden_size": 32,
			"num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2,
			"num_local_experts": 0, "shared_intermediate_size": 48,
			"position_embedding_type": "rope",
			"layers_block_type": ["mamba", "attention", "linear_attention"],
			"mamba_n_heads": 4, "mamba_d_head": 16, "mamba_n_groups": 2, "mamba_d_state": 8,
			"mamba_d_conv": 5, "mamba_conv_bias": false, "mamba_proj_bias": true,
			"attention_bias": true,
			"time_step_limit": [0.05, 1.5],
			"rope_parameters": {"rope_type": "default", "rope_theta": 50000.0}
		}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.IntermediateSize != 48 || cfg.MoE.NumExperts != 0 {
			t.Fatalf("expected dense shared_intermediate_size=48, got inter=%d nExp=%d", cfg.IntermediateSize, cfg.MoE.NumExperts)
		}
		if !cfg.AttentionBias || cfg.Mamba2.ConvBias || !cfg.Mamba2.ProjBias {
			t.Fatalf("unexpected bias flags: attn=%v conv=%v proj=%v", cfg.AttentionBias, cfg.Mamba2.ConvBias, cfg.Mamba2.ProjBias)
		}
		if cfg.Mamba2.TimeStepLimit != [2]float64{0.05, 1.5} {
			t.Fatalf("TimeStepLimit = %v, want [0.05 1.5]", cfg.Mamba2.TimeStepLimit)
		}
		wantMamba := []bool{true, false, true}
		wantRoPE := []bool{false, true, false}
		for i := range cfg.Layers {
			lc := cfg.Layers[i]
			if lc.IsMamba2 != wantMamba[i] || lc.UseRoPE != wantRoPE[i] || lc.IsMoE {
				t.Errorf("layer %d: got Mamba2=%v UseRoPE=%v IsMoE=%v", i, lc.IsMamba2, lc.UseRoPE, lc.IsMoE)
			}
			if lc.IntermediateSize != 48 {
				t.Errorf("layer %d: IntermediateSize=%d, want 48", i, lc.IntermediateSize)
			}
		}
	})

	rejectCases := []struct {
		name    string
		json    string
		wantSub string
	}{
		{
			name:    "unknown_position_embedding_type",
			json:    `{"model_type":"granitemoehybrid","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"mamba_n_heads":4,"position_embedding_type":"alibi"}`,
			wantSub: "position_embedding_type",
		},
		{
			name:    "invalid_mamba_d_head_string",
			json:    `{"model_type":"granitemoehybrid","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"mamba_n_heads":4,"mamba_d_head":"bad"}`,
			wantSub: "mamba_d_head",
		},
		{
			name:    "mismatched_mamba_d_head",
			json:    `{"model_type":"granitemoehybrid","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"mamba_n_heads":4,"mamba_d_head":8,"mamba_expand":2}`,
			wantSub: "mamba_d_head",
		},
		{
			name:    "mamba_n_groups_not_dividing_heads",
			json:    `{"model_type":"granitemoehybrid","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"mamba_n_heads":4,"mamba_n_groups":3}`,
			wantSub: "mamba_n_groups",
		},
		{
			name:    "non_positive_mamba_d_conv",
			json:    `{"model_type":"granitemoehybrid","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"mamba_n_heads":4,"mamba_d_conv":0}`,
			wantSub: "mamba_d_conv",
		},
		{
			name:    "inverted_time_step_limit",
			json:    `{"model_type":"granitemoehybrid","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"mamba_n_heads":4,"time_step_limit":[2.0,1.0]}`,
			wantSub: "time_step_limit",
		},
		{
			name:    "unknown_layer_type",
			json:    `{"model_type":"granitemoehybrid","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"mamba_n_heads":4,"layer_types":["mamba","sliding_attention"]}`,
			wantSub: "sliding_attention",
		},
		{
			name:    "conflicting_layer_types_and_layers_block_type",
			json:    `{"model_type":"granitemoehybrid","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"mamba_n_heads":4,"layer_types":["mamba","attention"],"layers_block_type":["attention","mamba"]}`,
			wantSub: "conflicting layer_types",
		},
		{
			name:    "sliding_window_rejected",
			json:    `{"model_type":"granitemoehybrid","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"mamba_n_heads":4,"sliding_window":16}`,
			wantSub: "sliding_window",
		},
		{
			name:    "moe_intermediate_size_rejected",
			json:    `{"model_type":"granitemoehybrid","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"mamba_n_heads":4,"moe_intermediate_size":32}`,
			wantSub: "moe_intermediate_size",
		},
		{
			name:    "norm_topk_prob_rejected",
			json:    `{"model_type":"granitemoehybrid","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"mamba_n_heads":4,"norm_topk_prob":true}`,
			wantSub: "norm_topk_prob",
		},
		{
			name:    "llama_mamba_n_heads_rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"mamba_n_heads":4}`,
			wantSub: "mamba_n_heads",
		},
		{
			name:    "llama_position_embedding_type_rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"position_embedding_type":"rope"}`,
			wantSub: "position_embedding_type",
		},
		{
			name:    "llama_shared_intermediate_size_rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"shared_intermediate_size":64}`,
			wantSub: "shared_intermediate_size",
		},
		{
			name:    "llama_time_step_limit_rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"time_step_limit":[0.0,1.0]}`,
			wantSub: "time_step_limit",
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
