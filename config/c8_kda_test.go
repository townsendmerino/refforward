package config_test

import (
	"math"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/refforward/config"
)

func TestLoadC8BailingHybridFixture(t *testing.T) {
	t.Parallel()

	cfg, err := config.LoadFile(filepath.Join("..", "testdata", "bailing_hybrid-tiny", "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.ModelType != "bailing_hybrid" {
		t.Fatalf("ModelType = %q, want bailing_hybrid", cfg.ModelType)
	}
	if cfg.VocabSize != 256 || cfg.HiddenSize != 64 || cfg.NumHiddenLayers != 4 ||
		cfg.NumAttentionHeads != 8 || cfg.NumKeyValueHeads != 8 || cfg.IntermediateSize != 128 {
		t.Fatalf("unexpected base dims: %+v", cfg)
	}
	if cfg.MLA.QLoRARank != 32 || cfg.MLA.KVLoRARank != 48 ||
		cfg.MLA.QKNopeHeadDim != 16 || cfg.MLA.QKRopeHeadDim != 8 ||
		cfg.MLA.VHeadDim != 16 || !cfg.MLA.RopeInterleave {
		t.Fatalf("unexpected MLA config: %+v", cfg.MLA)
	}
	if cfg.KDA.HeadDim != 8 || cfg.KDA.ConvKernelSize != 4 || cfg.KDA.LowerBound != -5.0 {
		t.Fatalf("unexpected KDA config: %+v", cfg.KDA)
	}
	if !cfg.AttnOutputGate || cfg.AttnGateAct != config.AttnGateSigmoid {
		t.Fatalf("unexpected AttnOutputGate: enabled=%v act=%v", cfg.AttnOutputGate, cfg.AttnGateAct)
	}
	if cfg.RMSNormEps != 1e-6 || cfg.RopeTheta != 10000.0 || cfg.TieWordEmbeddings || cfg.AttentionBias {
		t.Fatalf("unexpected norm/rope/tie/bias: eps=%g theta=%g tie=%v bias=%v", cfg.RMSNormEps, cfg.RopeTheta, cfg.TieWordEmbeddings, cfg.AttentionBias)
	}
	if want := 1.0 / math.Sqrt(24); math.Abs(cfg.AttentionScale-want) > 1e-15 {
		t.Fatalf("AttentionScale = %.16g, want %.16g", cfg.AttentionScale, want)
	}
	if cfg.MoE.NumExperts != 8 || cfg.MoE.NumExpertsPerTok != 2 || cfg.MoE.IntermediateSize != 32 ||
		cfg.MoE.Router != config.RouterSigmoid || !cfg.MoE.NormTopKProb || cfg.MoE.NormTopKEps != 1e-20 ||
		cfg.MoE.RoutedScalingFactor != 2.5 || !cfg.MoE.HasCorrectionBias ||
		cfg.MoE.NumGroups != 2 || cfg.MoE.TopKGroup != 1 || cfg.MoE.GroupTopK != 2 ||
		cfg.MoE.SharedExpertIntermediate != 32 {
		t.Fatalf("unexpected MoE config: %+v", cfg.MoE)
	}

	wantKDA := []bool{true, true, true, false}
	wantMoE := []bool{false, true, true, true}
	for i := range cfg.NumHiddenLayers {
		lc := cfg.Layers[i]
		if lc.IsKDA != wantKDA[i] || lc.UseRoPE != !wantKDA[i] {
			t.Errorf("layer %d: IsKDA=%v UseRoPE=%v, want %v/%v", i, lc.IsKDA, lc.UseRoPE, wantKDA[i], !wantKDA[i])
		}
		if lc.IsMoE != wantMoE[i] {
			t.Errorf("layer %d: IsMoE=%v, want %v", i, lc.IsMoE, wantMoE[i])
		}
		if lc.HeadDim != 8 {
			t.Errorf("layer %d: HeadDim=%d, want 8 (qk_rope_head_dim)", i, lc.HeadDim)
		}
	}
}

func TestParseC8BailingHybridOptionsAndRejections(t *testing.T) {
	t.Parallel()

	t.Run("tail_mla_layers_and_decoupled_kda_head_dim", func(t *testing.T) {
		t.Parallel()
		// 6 layers with layer_group_size=4: tailStart=(6/4)*4=4, so layers 0..2 are KDA
		// and layers 3, 4, 5 are MLA. Also test head_dim (16) != qk_rope_head_dim (8),
		// q_lora_rank=null, gated_attention_proj_granularity_type="none", top_k=1 (no renorm),
		// and num_shared_experts=0.
		cfg, err := config.Parse([]byte(`{
			"model_type": "bailing_hybrid",
			"vocab_size": 128, "hidden_size": 64, "intermediate_size": 128,
			"num_hidden_layers": 6, "num_attention_heads": 4, "num_key_value_heads": 4,
			"layer_group_size": 4,
			"q_lora_rank": null, "kv_lora_rank": 32,
			"qk_nope_head_dim": 12, "qk_rope_head_dim": 8, "v_head_dim": 16,
			"head_dim": 16, "short_conv_kernel_size": 3, "kda_lower_bound": -3.5,
			"gated_attention_proj_granularity_type": "none",
			"rope_interleave": false,
			"num_experts": 4, "num_experts_per_tok": 1, "moe_intermediate_size": 24,
			"num_shared_experts": 0, "first_k_dense_replace": 2
		}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.KDA.HeadDim != 16 || cfg.KDA.ConvKernelSize != 3 || cfg.KDA.LowerBound != -3.5 {
			t.Fatalf("unexpected KDA config: %+v", cfg.KDA)
		}
		if cfg.MLA.QLoRARank != 0 || cfg.MLA.RopeInterleave || cfg.HeadDim != 8 {
			t.Fatalf("unexpected MLA/HeadDim: mla=%+v headDim=%d", cfg.MLA, cfg.HeadDim)
		}
		if cfg.AttnOutputGate || cfg.AttnGateAct != config.AttnGateNone {
			t.Fatalf("expected ungated MLA, got enabled=%v act=%v", cfg.AttnOutputGate, cfg.AttnGateAct)
		}
		if cfg.MoE.NormTopKProb || cfg.MoE.SharedExpertIntermediate != 0 {
			t.Fatalf("unexpected MoE topk=1 / no-shared config: %+v", cfg.MoE)
		}
		wantKDA := []bool{true, true, true, false, false, false}
		wantMoE := []bool{false, false, true, true, true, true}
		for i := range 6 {
			if cfg.Layers[i].IsKDA != wantKDA[i] || cfg.Layers[i].UseRoPE != !wantKDA[i] {
				t.Errorf("layer %d: IsKDA=%v UseRoPE=%v, want %v/%v", i, cfg.Layers[i].IsKDA, cfg.Layers[i].UseRoPE, wantKDA[i], !wantKDA[i])
			}
			if cfg.Layers[i].IsMoE != wantMoE[i] {
				t.Errorf("layer %d: IsMoE=%v, want %v", i, cfg.Layers[i].IsMoE, wantMoE[i])
			}
		}
	})

	t.Run("omitted_head_dim_defaults_to_hidden_over_heads", func(t *testing.T) {
		t.Parallel()
		cfg, err := config.Parse([]byte(`{
			"model_type": "bailing_hybrid",
			"vocab_size": 64, "hidden_size": 48, "intermediate_size": 64,
			"num_hidden_layers": 2, "num_attention_heads": 4,
			"layer_group_size": 2,
			"q_lora_rank": 16, "kv_lora_rank": 24,
			"qk_nope_head_dim": 8, "qk_rope_head_dim": 4, "v_head_dim": 8,
			"num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 16
		}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.KDA.HeadDim != 12 {
			t.Fatalf("KDA.HeadDim = %d, want 12 (48/4)", cfg.KDA.HeadDim)
		}
		if cfg.MoE.SharedExpertIntermediate != 16 {
			t.Fatalf("SharedExpertIntermediate = %d, want 16 (defaults to moe_intermediate_size)", cfg.MoE.SharedExpertIntermediate)
		}
		if !cfg.Layers[0].IsKDA || cfg.Layers[1].IsKDA {
			t.Fatalf("unexpected layer pattern: %+v", cfg.Layers)
		}
	})

	const baseBailing = `"model_type":"bailing_hybrid","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"q_lora_rank":16,"kv_lora_rank":16,"qk_nope_head_dim":8,"qk_rope_head_dim":4,"v_head_dim":8,"num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":16`

	rejectCases := []struct {
		name    string
		json    string
		wantSub string
	}{
		{
			name:    "no_kda_lora_false",
			json:    `{` + baseBailing + `,"no_kda_lora":false}`,
			wantSub: "no_kda_lora",
		},
		{
			name:    "kda_safe_gate_false",
			json:    `{` + baseBailing + `,"kda_safe_gate":false}`,
			wantSub: "kda_safe_gate",
		},
		{
			name:    "kda_lower_bound_non_negative",
			json:    `{` + baseBailing + `,"kda_lower_bound":0.0}`,
			wantSub: "kda_lower_bound",
		},
		{
			name:    "short_conv_kernel_size_zero",
			json:    `{` + baseBailing + `,"short_conv_kernel_size":0}`,
			wantSub: "short_conv_kernel_size",
		},
		{
			name:    "layer_group_size_zero",
			json:    `{` + baseBailing + `,"layer_group_size":0}`,
			wantSub: "layer_group_size",
		},
		{
			name:    "gated_attn_element_wise_rejected",
			json:    `{` + baseBailing + `,"gated_attention_proj_granularity_type":"element_wise"}`,
			wantSub: "gated_attention_proj_granularity_type",
		},
		{
			name:    "attention_bias_rejected",
			json:    `{` + baseBailing + `,"attention_bias":true}`,
			wantSub: "attention_bias",
		},
		{
			name:    "sliding_window_rejected",
			json:    `{` + baseBailing + `,"sliding_window":16}`,
			wantSub: "sliding_window",
		},
		{
			name:    "layer_types_rejected",
			json:    `{` + baseBailing + `,"layer_types":["kda","full_attention"]}`,
			wantSub: "layer_types",
		},
		{
			name:    "shared_expert_intermediate_size_rejected",
			json:    `{` + baseBailing + `,"shared_expert_intermediate_size":16}`,
			wantSub: "shared_expert_intermediate_size",
		},
		{
			name:    "scoring_func_softmax_rejected",
			json:    `{` + baseBailing + `,"scoring_func":"softmax"}`,
			wantSub: "scoring_func",
		},
		{
			name:    "topk_method_greedy_rejected",
			json:    `{` + baseBailing + `,"topk_method":"greedy"}`,
			wantSub: "topk_method",
		},
		{
			name:    "conflicting_shared_expert_counts",
			json:    `{` + baseBailing + `,"num_shared_experts":1,"n_shared_experts":2}`,
			wantSub: "conflicting expert counts",
		},
		{
			name:    "llama_layer_group_size_rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"layer_group_size":4}`,
			wantSub: "layer_group_size",
		},
		{
			name:    "llama_short_conv_kernel_size_rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"short_conv_kernel_size":4}`,
			wantSub: "short_conv_kernel_size",
		},
		{
			name:    "llama_no_kda_lora_rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"no_kda_lora":true}`,
			wantSub: "no_kda_lora",
		},
		{
			name:    "llama_kda_safe_gate_rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"kda_safe_gate":true}`,
			wantSub: "kda_safe_gate",
		},
		{
			name:    "llama_kda_lower_bound_rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"kda_lower_bound":-5.0}`,
			wantSub: "kda_lower_bound",
		},
		{
			name:    "llama_gated_attn_granularity_rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"gated_attention_proj_granularity_type":"head_wise"}`,
			wantSub: "gated_attention_proj_granularity_type",
		},
		{
			name:    "llama_num_shared_experts_rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_shared_experts":1}`,
			wantSub: "num_shared_experts",
		},
		{
			name:    "llama_moe_shared_expert_intermediate_size_rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"moe_shared_expert_intermediate_size":32}`,
			wantSub: "moe_shared_expert_intermediate_size",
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
