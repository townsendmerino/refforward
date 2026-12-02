package config_test

import (
	"math"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/refforward/config"
)

func TestLoadC7Fixtures(t *testing.T) {
	t.Parallel()

	t.Run("deepseek-tiny", func(t *testing.T) {
		t.Parallel()
		cfg, err := config.LoadFile(filepath.Join("..", "testdata", "deepseek-tiny", "config.json"))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.ModelType != "deepseek_v3" || !cfg.MLA.Enabled() {
			t.Fatalf("unexpected model type / MLA: %+v", cfg)
		}
		if cfg.MLA.QLoRARank != 24 || cfg.MLA.KVLoRARank != 16 || cfg.MLA.QKNopeHeadDim != 16 || cfg.MLA.QKRopeHeadDim != 8 || cfg.MLA.VHeadDim != 16 || !cfg.MLA.RopeInterleave {
			t.Fatalf("unexpected MLA config: %+v", cfg.MLA)
		}
		if want := 1.0 / math.Sqrt(24); math.Abs(cfg.AttentionScale-want) > 1e-15 {
			t.Fatalf("AttentionScale = %.16g, want %.16g", cfg.AttentionScale, want)
		}
		if cfg.MoE.Router != config.RouterSigmoid || !cfg.MoE.HasCorrectionBias || !cfg.MoE.NormTopKProb || cfg.MoE.NormTopKEps != 1e-20 {
			t.Fatalf("unexpected MoE router: %+v", cfg.MoE)
		}
		if cfg.MoE.NumExperts != 8 || cfg.MoE.NumExpertsPerTok != 2 || cfg.MoE.NumGroups != 2 || cfg.MoE.TopKGroup != 1 || cfg.MoE.GroupTopK != 2 {
			t.Fatalf("unexpected MoE counts: %+v", cfg.MoE)
		}
		if cfg.MoE.RoutedScalingFactor != 2.5 || cfg.MoE.SharedExpertIntermediate != 32 || cfg.MoE.SharedExpertGated {
			t.Fatalf("unexpected MoE scaling/shared: %+v", cfg.MoE)
		}
		if cfg.Layers[0].IsMoE || !cfg.Layers[1].IsMoE || !cfg.Layers[2].IsMoE || !cfg.Layers[3].IsMoE {
			t.Fatalf("unexpected first_k_dense_replace mask: %v %v %v %v", cfg.Layers[0].IsMoE, cfg.Layers[1].IsMoE, cfg.Layers[2].IsMoE, cfg.Layers[3].IsMoE)
		}
	})

	t.Run("kimi-tiny", func(t *testing.T) {
		t.Parallel()
		dir := goinferTestdataDir(t, "kimi-tiny")
		cfg, err := config.LoadFile(filepath.Join(dir, "config.json"))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.ModelType != "kimi_k2" || !cfg.MLA.Enabled() {
			t.Fatalf("unexpected kimi_k2 config: %+v", cfg)
		}
		if cfg.NumAttentionHeads != 64 || cfg.HiddenSize != 256 || cfg.HeadDim != 8 {
			t.Fatalf("unexpected kimi_k2 dims: heads=%d hidden=%d headDim=%d", cfg.NumAttentionHeads, cfg.HiddenSize, cfg.HeadDim)
		}
		if cfg.MoE.NumExperts != 16 || cfg.MoE.NumExpertsPerTok != 4 || cfg.MoE.NumGroups != 1 || cfg.MoE.RoutedScalingFactor != 2.827 {
			t.Fatalf("unexpected kimi_k2 MoE: %+v", cfg.MoE)
		}
		if cfg.RopeTheta != 50000.0 {
			t.Fatalf("RopeTheta = %g, want 50000", cfg.RopeTheta)
		}
	})
}

func TestParseC7DefaultsAndRejections(t *testing.T) {
	t.Parallel()

	t.Run("deepseek_v2_direct_q_yarn_and_group_limited", func(t *testing.T) {
		t.Parallel()
		cfg, err := config.Parse([]byte(`{
			"model_type": "deepseek_v2",
			"vocab_size": 128, "hidden_size": 64, "intermediate_size": 128,
			"num_hidden_layers": 2, "num_attention_heads": 4,
			"q_lora_rank": null, "kv_lora_rank": 16,
			"qk_nope_head_dim": 12, "qk_rope_head_dim": 4, "v_head_dim": 10,
			"n_routed_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
			"topk_method": "group_limited_greedy", "n_group": 4, "topk_group": 2,
			"norm_topk_prob": true, "routed_scaling_factor": 1.5,
			"max_position_embeddings": 163840,
			"rope_scaling": {
				"type": "yarn",
				"factor": 40.0,
				"original_max_position_embeddings": 4096,
				"beta_fast": 32,
				"beta_slow": 1,
				"mscale": 0.707,
				"mscale_all_dim": 0.707
			}
		}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.MLA.QLoRARank != 0 || cfg.MLA.QKHeadDim() != 16 || cfg.MLA.VHeadDim != 10 || cfg.MLA.RopeInterleave {
			t.Fatalf("unexpected V2 MLA: %+v", cfg.MLA)
		}
		if cfg.Layers[0].RoPE.MRoPELayout != config.MRoPEPairwise || cfg.Layers[0].RoPE.Type != "yarn" || cfg.Layers[0].RoPE.RotaryDim != 4 {
			t.Fatalf("unexpected V2 RoPE: %+v", cfg.Layers[0].RoPE)
		}
		// HF's DeepseekV2TopkRouter ignores norm_topk_prob even when set to true.
		if cfg.MoE.Router != config.RouterSoftmax || cfg.MoE.NormTopKProb || cfg.MoE.HasCorrectionBias {
			t.Fatalf("unexpected V2 MoE flags: %+v", cfg.MoE)
		}
		if cfg.MoE.NumGroups != 4 || cfg.MoE.TopKGroup != 2 || cfg.MoE.GroupTopK != 1 || cfg.MoE.SharedExpertIntermediate != 64 {
			t.Fatalf("unexpected V2 MoE group/shared: %+v", cfg.MoE)
		}
		if !cfg.Layers[0].IsMoE || !cfg.Layers[1].IsMoE {
			t.Fatalf("V2 default first_k_dense_replace should be 0, got IsMoE=%v,%v", cfg.Layers[0].IsMoE, cfg.Layers[1].IsMoE)
		}
		mscale := 0.1*0.707*math.Log(40.0) + 1.0
		wantScale := (1.0 / math.Sqrt(16.0)) * mscale * mscale
		if math.Abs(cfg.AttentionScale-wantScale) > 1e-12 {
			t.Fatalf("AttentionScale = %.15g, want %.15g", cfg.AttentionScale, wantScale)
		}
	})

	t.Run("deepseek_v2_omitted_q_lora_defaults_to_1536", func(t *testing.T) {
		t.Parallel()
		cfg, err := config.Parse([]byte(`{
			"model_type": "deepseek_v2",
			"vocab_size": 128, "hidden_size": 64, "intermediate_size": 128,
			"num_hidden_layers": 1, "num_attention_heads": 4,
			"num_experts_per_tok": 2
		}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.MLA.QLoRARank != 1536 || cfg.MLA.KVLoRARank != 512 || cfg.MLA.QKNopeHeadDim != 128 || cfg.MLA.QKRopeHeadDim != 64 || cfg.MLA.VHeadDim != 128 {
			t.Fatalf("unexpected V2 defaults: %+v", cfg.MLA)
		}
	})

	t.Run("deepseek_v3_non_interleave_and_mtp_accepted", func(t *testing.T) {
		t.Parallel()
		cfg, err := config.Parse([]byte(`{
			"model_type": "deepseek_v3",
			"vocab_size": 128, "hidden_size": 64, "intermediate_size": 128,
			"num_hidden_layers": 4, "num_attention_heads": 4,
			"q_lora_rank": null, "rope_interleave": false,
			"topk_method": "noaux_tc", "scoring_func": "sigmoid",
			"moe_layer_freq": 1, "num_nextn_predict_layers": 1,
			"norm_topk_prob": false
		}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.MLA.QLoRARank != 0 || cfg.MLA.RopeInterleave || cfg.MoE.NormTopKProb {
			t.Fatalf("unexpected V3 config: MLA=%+v MoE=%+v", cfg.MLA, cfg.MoE)
		}
		if cfg.Layers[2].IsMoE || !cfg.Layers[3].IsMoE {
			t.Fatalf("V3 default first_k_dense_replace should be 3")
		}
	})

	rejectCases := []struct {
		name    string
		json    string
		wantSub string
	}{
		{
			name:    "deepseek_v2_missing_num_experts_per_tok",
			json:    `{"model_type":"deepseek_v2","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2}`,
			wantSub: "num_experts_per_tok",
		},
		{
			name:    "deepseek_v2_rope_interleave_rejected",
			json:    `{"model_type":"deepseek_v2","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_experts_per_tok":2,"rope_interleave":true}`,
			wantSub: "rope_interleave",
		},
		{
			name:    "deepseek_v2_bad_topk_method",
			json:    `{"model_type":"deepseek_v2","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_experts_per_tok":2,"topk_method":"noaux_tc"}`,
			wantSub: "topk_method",
		},
		{
			name:    "deepseek_v2_bad_scoring_func",
			json:    `{"model_type":"deepseek_v2","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_experts_per_tok":2,"scoring_func":"sigmoid"}`,
			wantSub: "scoring_func",
		},
		{
			name:    "deepseek_v2_group_limited_missing_n_group",
			json:    `{"model_type":"deepseek_v2","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_experts_per_tok":2,"topk_method":"group_limited_greedy"}`,
			wantSub: "n_group",
		},
		{
			name:    "deepseek_v2_mtp_rejected",
			json:    `{"model_type":"deepseek_v2","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_experts_per_tok":2,"num_mtp_layers":1}`,
			wantSub: "num_mtp_layers",
		},
		{
			name:    "deepseek_v3_moe_layer_freq_not_1",
			json:    `{"model_type":"deepseek_v3","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":4,"num_attention_heads":2,"moe_layer_freq":2}`,
			wantSub: "moe_layer_freq",
		},
		{
			name:    "deepseek_v3_bad_scoring_func",
			json:    `{"model_type":"deepseek_v3","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":4,"num_attention_heads":2,"scoring_func":"softmax"}`,
			wantSub: "scoring_func",
		},
		{
			name:    "deepseek_v3_bad_topk_method",
			json:    `{"model_type":"deepseek_v3","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":4,"num_attention_heads":2,"topk_method":"greedy"}`,
			wantSub: "topk_method",
		},
		{
			name:    "deepseek_v3_gqa_mismatch",
			json:    `{"model_type":"deepseek_v3","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2}`,
			wantSub: "num_key_value_heads",
		},
		{
			name:    "deepseek_v3_sliding_window_rejected",
			json:    `{"model_type":"deepseek_v3","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":4,"num_attention_heads":4,"sliding_window":16}`,
			wantSub: "sliding_window",
		},
		{
			name:    "deepseek_v3_qk_head_dim_mismatch",
			json:    `{"model_type":"deepseek_v3","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":4,"num_attention_heads":4,"qk_nope_head_dim":16,"qk_rope_head_dim":8,"qk_head_dim":32}`,
			wantSub: "qk_head_dim",
		},
		{
			name:    "kimi_k2_head_dim_mismatch",
			json:    `{"model_type":"kimi_k2","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":4,"num_attention_heads":4,"qk_rope_head_dim":8,"head_dim":16}`,
			wantSub: "head_dim",
		},
		{
			name:    "llama_mla_field_rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"kv_lora_rank":16}`,
			wantSub: "kv_lora_rank",
		},
		{
			name:    "llama_q_lora_rank_null_rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"q_lora_rank":null}`,
			wantSub: "q_lora_rank",
		},
		{
			name:    "deepseek_v3_partial_rotary_rejected",
			json:    `{"model_type":"deepseek_v3","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":4,"num_attention_heads":4,"partial_rotary_factor":0.5}`,
			wantSub: "partial_rotary_factor",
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
