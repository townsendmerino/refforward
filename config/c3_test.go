package config

import (
	"path/filepath"
	"strings"
	"testing"
)

func TestLoadC3Fixtures(t *testing.T) {
	t.Parallel()

	t.Run("mixtral-tiny", func(t *testing.T) {
		cfg, err := LoadFile(filepath.Join("..", "testdata", "mixtral-tiny", "config.json"))
		if err != nil {
			t.Fatalf("LoadFile: %v", err)
		}
		if cfg.ModelType != "mixtral" || cfg.MoE.NumExperts != 8 || cfg.MoE.NumExpertsPerTok != 2 ||
			cfg.MoE.Router != RouterSoftmax || !cfg.MoE.NormTopKProb || cfg.MoE.IntermediateSize != 128 {
			t.Fatalf("unexpected mixtral cfg: %+v", cfg.MoE)
		}
		for i, lc := range cfg.Layers {
			if !lc.IsMoE || !lc.UseRoPE || lc.SlidingWindow != 0 {
				t.Errorf("layer %d: unexpected %+v", i, lc)
			}
		}
	})

	t.Run("qwen3moe-tiny", func(t *testing.T) {
		cfg, err := LoadFile(filepath.Join("..", "testdata", "qwen3moe-tiny", "config.json"))
		if err != nil {
			t.Fatalf("LoadFile: %v", err)
		}
		if cfg.ModelType != "qwen3_moe" || cfg.QKNorm != QKNormPerHead ||
			cfg.MoE.NumExperts != 8 || cfg.MoE.NumExpertsPerTok != 2 ||
			cfg.MoE.Router != RouterSoftmax || !cfg.MoE.NormTopKProb || cfg.MoE.IntermediateSize != 32 {
			t.Fatalf("unexpected qwen3_moe cfg: qk=%v moe=%+v", cfg.QKNorm, cfg.MoE)
		}
	})

	t.Run("qwen3moe-tiny-k3", func(t *testing.T) {
		cfg, err := LoadFile(filepath.Join("..", "testdata", "qwen3moe-tiny-k3", "config.json"))
		if err != nil {
			t.Fatalf("LoadFile: %v", err)
		}
		if cfg.MoE.NumExpertsPerTok != 3 {
			t.Fatalf("NumExpertsPerTok = %d, want 3", cfg.MoE.NumExpertsPerTok)
		}
	})

	t.Run("glm-tiny", func(t *testing.T) {
		cfg, err := LoadFile(filepath.Join("..", "testdata", "glm-tiny", "config.json"))
		if err != nil {
			t.Fatalf("LoadFile: %v", err)
		}
		if cfg.ModelType != "glm4_moe" || cfg.QKNorm != QKNormPerHead || cfg.AttentionBias ||
			cfg.MoE.Router != RouterSigmoid || !cfg.MoE.HasCorrectionBias ||
			cfg.MoE.SharedExpertIntermediate != 32 || cfg.MoE.NormTopKEps != 1e-20 {
			t.Fatalf("unexpected glm-tiny cfg: %+v", cfg)
		}
		if cfg.Layers[0].IsMoE || !cfg.Layers[1].IsMoE || !cfg.Layers[2].IsMoE {
			t.Errorf("expected dense prefix layer 0 and MoE layers 1..2, got %+v", cfg.Layers)
		}
		if cfg.Layers[0].RoPE.RotaryDim != 8 {
			t.Errorf("RotaryDim = %d, want 8 (0.5 * 16)", cfg.Layers[0].RoPE.RotaryDim)
		}
	})

	t.Run("glm-tiny-bias", func(t *testing.T) {
		cfg, err := LoadFile(filepath.Join("..", "testdata", "glm-tiny-bias", "config.json"))
		if err != nil {
			t.Fatalf("LoadFile: %v", err)
		}
		if cfg.QKNorm != QKNormNone || !cfg.AttentionBias {
			t.Fatalf("want QKNormNone + AttentionBias=true, got qk=%v bias=%v", cfg.QKNorm, cfg.AttentionBias)
		}
	})

	t.Run("flint-tiny", func(t *testing.T) {
		cfg, err := LoadFile(filepath.Join("..", "testdata", "flint-tiny", "config.json"))
		if err != nil {
			t.Fatalf("LoadFile: %v", err)
		}
		if cfg.ModelType != "flint" || !cfg.AttentionSinks || cfg.QKNorm != QKNormPerHead ||
			cfg.MoE.Router != RouterSigmoid || cfg.MoE.HasCorrectionBias || cfg.MoE.SharedExpertIntermediate != 32 {
			t.Fatalf("unexpected flint cfg: %+v", cfg)
		}
		wantMoE := []bool{false, false, true, true, true, true}
		wantRoPE := []bool{false, false, true, true, true, false}
		wantWin := []int{0, 0, 8, 8, 8, 0}
		for i, lc := range cfg.Layers {
			if lc.IsMoE != wantMoE[i] || lc.UseRoPE != wantRoPE[i] || lc.SlidingWindow != wantWin[i] {
				t.Errorf("flint layer %d = %+v, want moe=%v rope=%v win=%d", i, lc, wantMoE[i], wantRoPE[i], wantWin[i])
			}
		}
	})

	t.Run("llama4-tiny", func(t *testing.T) {
		cfg, err := LoadFile(filepath.Join("..", "testdata", "llama4-tiny", "config.json"))
		if err != nil {
			t.Fatalf("LoadFile: %v", err)
		}
		if cfg.ModelType != "llama4" || cfg.QKNorm != QKNormL2 || !cfg.AttnTempTuning ||
			cfg.AttnTempFloorScale != 4 || cfg.AttnTempScale != 0.1 ||
			!cfg.MoE.RouterWeightOnInput || !cfg.MoE.TopKBeforeActivation {
			t.Fatalf("unexpected llama4 cfg: %+v", cfg)
		}
		wantMoE := []bool{false, true, false, true}
		wantRoPE := []bool{true, true, false, true}
		wantChunk := []int{8192, 8192, 0, 8192}
		for i, lc := range cfg.Layers {
			if lc.IsMoE != wantMoE[i] || lc.UseRoPE != wantRoPE[i] || lc.ChunkSize != wantChunk[i] {
				t.Errorf("llama4 layer %d = %+v, want moe=%v rope=%v chunk=%d", i, lc, wantMoE[i], wantRoPE[i], wantChunk[i])
			}
			if lc.UseRoPE && lc.RoPE.MRoPELayout != MRoPEPairwise {
				t.Errorf("llama4 layer %d MRoPELayout = %v, want MRoPEPairwise", i, lc.RoPE.MRoPELayout)
			}
		}
	})

	t.Run("laguna-m1-tiny", func(t *testing.T) {
		cfg, err := LoadFile(filepath.Join("..", "testdata", "laguna-m1-tiny", "config.json"))
		if err != nil {
			t.Fatalf("LoadFile: %v", err)
		}
		if cfg.ModelType != "laguna" || cfg.AttnGateAct != AttnGateSoftplus ||
			cfg.MoE.RoutedScalingFactor != 1.0 || !cfg.MoE.HasCorrectionBias {
			t.Fatalf("unexpected laguna-m1 cfg: %+v", cfg)
		}
		if cfg.Layers[0].IsMoE || cfg.Layers[1].IsMoE || !cfg.Layers[2].IsMoE || !cfg.Layers[3].IsMoE {
			t.Errorf("unexpected laguna-m1 MoE mask: %+v", cfg.Layers)
		}
		if cfg.Layers[0].RoPE.Type != "yarn" || cfg.Layers[0].RoPE.RotaryDim != 16 {
			t.Errorf("laguna-m1 layer 0 RoPE = %+v", cfg.Layers[0].RoPE)
		}
	})

	t.Run("laguna-xs2-tiny", func(t *testing.T) {
		cfg, err := LoadFile(filepath.Join("..", "testdata", "laguna-xs2-tiny", "config.json"))
		if err != nil {
			t.Fatalf("LoadFile: %v", err)
		}
		wantHeads := []int{4, 8, 8, 8}
		wantWin := []int{0, 16, 16, 16}
		for i, lc := range cfg.Layers {
			if lc.NumAttentionHeads != wantHeads[i] || lc.SlidingWindow != wantWin[i] {
				t.Errorf("laguna-xs2 layer %d: heads=%d win=%d, want %d/%d", i, lc.NumAttentionHeads, lc.SlidingWindow, wantHeads[i], wantWin[i])
			}
		}
		if cfg.Layers[0].RoPE.Type != "yarn" || cfg.Layers[0].RoPE.RotaryDim != 8 ||
			cfg.Layers[1].RoPE.Type != "default" || cfg.Layers[1].RoPE.RotaryDim != 16 {
			t.Errorf("laguna-xs2 per-layer RoPE mismatch: L0=%+v L1=%+v", cfg.Layers[0].RoPE, cfg.Layers[1].RoPE)
		}
	})

	t.Run("laguna-xs21-tiny", func(t *testing.T) {
		cfg, err := LoadFile(filepath.Join("..", "testdata", "laguna-xs21-tiny", "config.json"))
		if err != nil {
			t.Fatalf("LoadFile: %v", err)
		}
		if cfg.MoE.RoutedScalingFactor != 2.5 || cfg.Layers[0].RoPE.Factor != 32.0 {
			t.Fatalf("unexpected laguna-xs21 cfg: scale=%g factor=%g", cfg.MoE.RoutedScalingFactor, cfg.Layers[0].RoPE.Factor)
		}
	})
}

func TestParseLlama4Wrapper(t *testing.T) {
	t.Parallel()
	raw := `{
		"model_type": "llama4",
		"tie_word_embeddings": true,
		"text_config": {
			"model_type": "llama4_text",
			"vocab_size": 128,
			"hidden_size": 32,
			"intermediate_size": 64,
			"intermediate_size_mlp": 96,
			"num_hidden_layers": 2,
			"num_attention_heads": 4,
			"num_key_value_heads": 2,
			"head_dim": 8,
			"num_local_experts": 4,
			"num_experts_per_tok": 1
		}
	}`
	cfg, err := Parse([]byte(raw))
	if err != nil {
		t.Fatalf("Parse(llama4 wrapper): %v", err)
	}
	if cfg.ModelType != "llama4" || !cfg.TieWordEmbeddings ||
		cfg.IntermediateSize != 96 || cfg.MoE.IntermediateSize != 64 || cfg.MoE.SharedExpertIntermediate != 64 {
		t.Fatalf("unexpected llama4 wrapper cfg: %+v", cfg)
	}
}

func TestC3ConfigRejections(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name    string
		json    string
		wantSub string
	}{
		{
			name:    "moe_field_on_llama",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":1,"num_attention_heads":2,"num_experts":4}`,
			wantSub: "num_experts",
		},
		{
			name:    "mixtral_norm_topk_false",
			json:    `{"model_type":"mixtral","vocab_size":64,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":1,"num_attention_heads":2,"num_local_experts":4,"num_experts_per_tok":2,"norm_topk_prob":false}`,
			wantSub: "norm_topk_prob=false",
		},
		{
			name:    "mixtral_attention_bias",
			json:    `{"model_type":"mixtral","vocab_size":64,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":1,"num_attention_heads":2,"attention_bias":true}`,
			wantSub: "attention_bias=true",
		},
		{
			name:    "glm4_bad_ngroup",
			json:    `{"model_type":"glm4_moe","vocab_size":64,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":2,"num_attention_heads":2,"n_routed_experts":6,"num_experts_per_tok":2,"n_group":4,"topk_group":1}`,
			wantSub: "n_group",
		},
		{
			name:    "glm4_topk_group_gt_ngroup",
			json:    `{"model_type":"glm4_moe","vocab_size":64,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":2,"num_attention_heads":2,"n_routed_experts":8,"num_experts_per_tok":2,"n_group":2,"topk_group":3}`,
			wantSub: "topk_group",
		},
		{
			name:    "flint_softmax_router",
			json:    `{"model_type":"flint","vocab_size":64,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":2,"num_attention_heads":2,"num_experts":4,"num_experts_per_tok":2,"router_score_function":"softmax"}`,
			wantSub: "router_score_function",
		},
		{
			name:    "flint_sink_disabled",
			json:    `{"model_type":"flint","vocab_size":64,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":2,"num_attention_heads":2,"num_experts":4,"num_experts_per_tok":2,"attention_sink":false}`,
			wantSub: "attention_sink=false",
		},
		{
			name:    "flint_no_rope_mismatch",
			json:    `{"model_type":"flint","vocab_size":64,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":2,"num_attention_heads":2,"num_experts":4,"num_experts_per_tok":2,"layer_types":["full_attention","sliding_attention"],"no_rope_layer_indices":[1]}`,
			wantSub: "no_rope_layer_indices",
		},
		{
			name:    "llama4_norm_topk_true",
			json:    `{"model_type":"llama4_text","vocab_size":64,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":2,"num_attention_heads":2,"num_local_experts":4,"num_experts_per_tok":1,"norm_topk_prob":true}`,
			wantSub: "norm_topk_prob=true",
		},
		{
			name:    "laguna_weight_on_input",
			json:    `{"model_type":"laguna","vocab_size":64,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":2,"num_attention_heads":2,"num_experts":4,"num_experts_per_tok":2,"moe_apply_router_weight_on_input":true}`,
			wantSub: "moe_apply_router_weight_on_input=true",
		},
		{
			name:    "laguna_swa_sink",
			json:    `{"model_type":"laguna","vocab_size":64,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":2,"num_attention_heads":2,"num_experts":4,"num_experts_per_tok":2,"swa_attention_sink_enabled":true}`,
			wantSub: "swa_attention_sink_enabled=true",
		},
		{
			name:    "laguna_bad_gating",
			json:    `{"model_type":"laguna","vocab_size":64,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":2,"num_attention_heads":2,"num_experts":4,"num_experts_per_tok":2,"gating":"mystery"}`,
			wantSub: "gating=",
		},
		{
			name:    "laguna_heads_not_divisible_by_kv",
			json:    `{"model_type":"laguna","vocab_size":64,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":4,"num_attention_heads_per_layer":[4,3],"num_experts":4,"num_experts_per_tok":2}`,
			wantSub: "num_attention_heads_per_layer",
		},
		{
			name:    "qwen2_moe_conflicting_bias",
			json:    `{"model_type":"qwen2_moe","vocab_size":64,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":1,"num_attention_heads":2,"num_experts":4,"num_experts_per_tok":2,"qkv_bias":true,"attention_bias":false}`,
			wantSub: "conflicting attention_bias",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := Parse([]byte(tc.json))
			if err == nil {
				t.Fatalf("expected error containing %q, got nil", tc.wantSub)
			}
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Errorf("error %q does not mention %q", err.Error(), tc.wantSub)
			}
		})
	}
}
