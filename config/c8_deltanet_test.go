package config_test

import (
	"math"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/refforward/config"
)

func TestLoadC8Qwen3NextFixture(t *testing.T) {
	t.Parallel()

	cfg, err := config.LoadFile(filepath.Join("..", "testdata", "qwen3next-tiny", "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.ModelType != "qwen3_next" {
		t.Fatalf("ModelType = %q, want qwen3_next", cfg.ModelType)
	}
	if cfg.VocabSize != 256 || cfg.HiddenSize != 64 || cfg.NumHiddenLayers != 6 ||
		cfg.NumAttentionHeads != 4 || cfg.NumKeyValueHeads != 2 || cfg.HeadDim != 16 {
		t.Fatalf("unexpected dims: %+v", cfg)
	}
	if cfg.NormKind != config.NormRMSAddOne || cfg.RMSNormEps != 1e-6 || cfg.NormPlacement != config.NormPre {
		t.Fatalf("unexpected norm: kind=%v eps=%g placement=%v", cfg.NormKind, cfg.RMSNormEps, cfg.NormPlacement)
	}
	if cfg.QKNorm != config.QKNormPerHead {
		t.Fatalf("QKNorm = %v, want QKNormPerHead", cfg.QKNorm)
	}
	if !cfg.AttnOutputGate || cfg.AttnGateAct != config.AttnGateSigmoid || !cfg.AttnGateFusedInQ {
		t.Fatalf("unexpected attn gate: gate=%v act=%v fused=%v", cfg.AttnOutputGate, cfg.AttnGateAct, cfg.AttnGateFusedInQ)
	}
	if cfg.TieWordEmbeddings || cfg.AttentionBias {
		t.Fatalf("unexpected tie/bias: tie=%v bias=%v", cfg.TieWordEmbeddings, cfg.AttentionBias)
	}
	if cfg.RopeTheta != 1000000.0 || cfg.RopeType != "default" {
		t.Fatalf("unexpected RoPE: theta=%g type=%q", cfg.RopeTheta, cfg.RopeType)
	}
	if want := 1.0 / math.Sqrt(16); math.Abs(cfg.AttentionScale-want) > 1e-15 {
		t.Fatalf("AttentionScale = %.16g, want %.16g", cfg.AttentionScale, want)
	}
	wantDN := config.DeltaNetConfig{
		ConvKernelDim: 4,
		KeyHeadDim:    8,
		ValueHeadDim:  8,
		NumKeyHeads:   2,
		NumValueHeads: 4,
		NormEps:       1e-6,
	}
	if cfg.DeltaNet != wantDN {
		t.Fatalf("DeltaNet = %+v, want %+v", cfg.DeltaNet, wantDN)
	}
	if cfg.MoE.NumExperts != 4 || cfg.MoE.NumExpertsPerTok != 2 || cfg.MoE.IntermediateSize != 32 ||
		cfg.MoE.SharedExpertIntermediate != 32 || !cfg.MoE.SharedExpertGated || !cfg.MoE.NormTopKProb ||
		cfg.MoE.Router != config.RouterSoftmax {
		t.Fatalf("unexpected MoE: %+v", cfg.MoE)
	}
	// full_attention_interval=4 over 6 layers -> linear, linear, linear, full, linear, linear.
	wantDelta := []bool{true, true, true, false, true, true}
	for i, want := range wantDelta {
		lc := cfg.Layers[i]
		if lc.IsDeltaNet != want {
			t.Errorf("layer %d: IsDeltaNet = %v, want %v", i, lc.IsDeltaNet, want)
		}
		if lc.UseRoPE != !want {
			t.Errorf("layer %d: UseRoPE = %v, want %v", i, lc.UseRoPE, !want)
		}
		if !lc.IsMoE {
			t.Errorf("layer %d: expected IsMoE=true", i)
		}
		if lc.RoPE.RotaryDim != 4 {
			t.Errorf("layer %d: RotaryDim = %d, want 4 (0.25 * 16)", i, lc.RoPE.RotaryDim)
		}
	}
}

func TestParseC8Qwen3NextOptionsAndRejections(t *testing.T) {
	t.Parallel()

	t.Run("defaults_and_sparse_step_and_mlp_only", func(t *testing.T) {
		t.Parallel()
		cfg, err := config.Parse([]byte(`{
			"model_type": "qwen3_next",
			"vocab_size": 128, "hidden_size": 64, "intermediate_size": 96,
			"num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
			"head_dim": 16,
			"decoder_sparse_step": 2, "mlp_only_layers": [3],
			"norm_topk_prob": false, "attention_bias": true
		}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.DeltaNet.ConvKernelDim != 4 || cfg.DeltaNet.KeyHeadDim != 128 || cfg.DeltaNet.ValueHeadDim != 128 ||
			cfg.DeltaNet.NumKeyHeads != 16 || cfg.DeltaNet.NumValueHeads != 32 {
			t.Fatalf("unexpected DeltaNet defaults: %+v", cfg.DeltaNet)
		}
		if cfg.MoE.NormTopKProb || !cfg.AttentionBias {
			t.Fatalf("unexpected flags: normTopK=%v attnBias=%v", cfg.MoE.NormTopKProb, cfg.AttentionBias)
		}
		wantMoE := []bool{false, true, false, false}
		wantDelta := []bool{true, true, true, false}
		for i := range 4 {
			if cfg.Layers[i].IsMoE != wantMoE[i] {
				t.Errorf("layer %d: IsMoE=%v, want %v", i, cfg.Layers[i].IsMoE, wantMoE[i])
			}
			if cfg.Layers[i].IsDeltaNet != wantDelta[i] {
				t.Errorf("layer %d: IsDeltaNet=%v, want %v", i, cfg.Layers[i].IsDeltaNet, wantDelta[i])
			}
			if cfg.Layers[i].RoPE.RotaryDim != 4 {
				t.Errorf("layer %d: default partial_rotary_factor=0.25 -> RotaryDim=%d, want 4", i, cfg.Layers[i].RoPE.RotaryDim)
			}
		}
	})

	t.Run("explicit_layer_types_and_no_intermediate_size_when_all_moe", func(t *testing.T) {
		t.Parallel()
		cfg, err := config.Parse([]byte(`{
			"model_type": "qwen3_next",
			"vocab_size": 128, "hidden_size": 64,
			"num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
			"head_dim": 16,
			"layer_types": ["full_attention", "linear_attention"],
			"num_experts": 4, "num_experts_per_tok": 2,
			"moe_intermediate_size": 32, "shared_expert_intermediate_size": 32
		}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.Layers[0].IsDeltaNet || !cfg.Layers[0].UseRoPE || !cfg.Layers[1].IsDeltaNet || cfg.Layers[1].UseRoPE {
			t.Fatalf("unexpected layer types: %+v", cfg.Layers)
		}
	})

	rejectCases := []struct {
		name    string
		json    string
		wantSub string
	}{
		{
			name:    "qwen3_next_sliding_window_rejected",
			json:    `{"model_type":"qwen3_next","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"head_dim":16,"sliding_window":8}`,
			wantSub: "sliding_window",
		},
		{
			name:    "qwen3_next_bad_layer_type",
			json:    `{"model_type":"qwen3_next","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"head_dim":16,"layer_types":["linear_attention","sliding_attention"]}`,
			wantSub: "sliding_attention",
		},
		{
			name:    "qwen3_next_empty_layer_types",
			json:    `{"model_type":"qwen3_next","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"head_dim":16,"layer_types":[]}`,
			wantSub: "layer_types",
		},
		{
			name:    "qwen3_next_non_positive_full_attention_interval",
			json:    `{"model_type":"qwen3_next","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"head_dim":16,"full_attention_interval":0}`,
			wantSub: "full_attention_interval",
		},
		{
			name:    "qwen3_next_non_positive_conv_kernel",
			json:    `{"model_type":"qwen3_next","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"head_dim":16,"linear_conv_kernel_dim":0}`,
			wantSub: "linear_conv_kernel_dim",
		},
		{
			name:    "qwen3_next_bad_v_k_head_divisibility",
			json:    `{"model_type":"qwen3_next","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"head_dim":16,"linear_num_key_heads":3,"linear_num_value_heads":4}`,
			wantSub: "linear_num_value_heads",
		},
		{
			name:    "qwen3_next_missing_intermediate_size_with_dense_layer",
			json:    `{"model_type":"qwen3_next","vocab_size":64,"hidden_size":32,"num_hidden_layers":2,"num_attention_heads":2,"head_dim":16,"mlp_only_layers":[0]}`,
			wantSub: "intermediate_size",
		},
		{
			name:    "qwen3_next_hidden_act_gelu_rejected",
			json:    `{"model_type":"qwen3_next","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"head_dim":16,"hidden_act":"gelu"}`,
			wantSub: "hidden_act",
		},
		{
			name:    "llama_linear_conv_kernel_rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"linear_conv_kernel_dim":4}`,
			wantSub: "linear_conv_kernel_dim",
		},
		{
			name:    "llama_full_attention_interval_rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"full_attention_interval":4}`,
			wantSub: "full_attention_interval",
		},
		{
			name:    "llama_linear_num_value_heads_rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"linear_num_value_heads":4}`,
			wantSub: "linear_num_value_heads",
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

func TestLoadC8Qwen35Fixtures(t *testing.T) {
	t.Parallel()

	t.Run("qwen35_moe_no_intermediate_size", func(t *testing.T) {
		t.Parallel()
		cfg, err := config.LoadFile(filepath.Join("..", "testdata", "qwen35-tiny", "config.json"))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.ModelType != "qwen3_5_moe" {
			t.Fatalf("ModelType = %q, want qwen3_5_moe", cfg.ModelType)
		}
		if cfg.NormKind != config.NormRMSAddOne || cfg.QKNorm != config.QKNormPerHead || !cfg.AttnGateFusedInQ {
			t.Fatalf("unexpected norm/gate: %v %v %v", cfg.NormKind, cfg.QKNorm, cfg.AttnGateFusedInQ)
		}
		if cfg.DeltaNet.KeyHeadDim != 16 || cfg.DeltaNet.ValueHeadDim != 16 || cfg.DeltaNet.NumKeyHeads != 2 || cfg.DeltaNet.NumValueHeads != 4 {
			t.Fatalf("unexpected DeltaNet: %+v", cfg.DeltaNet)
		}
		if cfg.Layers[3].RoPE.RotaryDim != 4 || cfg.Layers[3].RoPE.MRoPELayout != config.MRoPEInterleaved || cfg.Layers[3].RoPE.MRoPESection != [3]int{11, 11, 10} {
			t.Fatalf("unexpected RoPE: %+v", cfg.Layers[3].RoPE)
		}
	})

	t.Run("qwen3_5_dense", func(t *testing.T) {
		t.Parallel()
		cfg, err := config.LoadFile(filepath.Join("..", "testdata", "qwen3_5-tiny", "config.json"))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.ModelType != "qwen3_5" || cfg.HeadDim != 32 || cfg.IntermediateSize != 128 {
			t.Fatalf("unexpected qwen3_5 config: %+v", cfg)
		}
		if cfg.MoE.Router != config.RouterNone {
			t.Fatalf("expected dense qwen3_5, got MoE=%+v", cfg.MoE)
		}
		if cfg.Layers[3].RoPE.RotaryDim != 8 || cfg.Layers[3].RoPE.MRoPESection != [3]int{3, 3, 2} {
			t.Fatalf("unexpected RoPE: %+v", cfg.Layers[3].RoPE)
		}
	})

	t.Run("qwen3_5_moe_with_mrope", func(t *testing.T) {
		t.Parallel()
		cfg, err := config.LoadFile(filepath.Join("..", "testdata", "qwen3_5_moe-tiny", "config.json"))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.ModelType != "qwen3_5_moe" || cfg.HeadDim != 32 || cfg.MoE.IntermediateSize != 64 || cfg.MoE.SharedExpertIntermediate != 64 {
			t.Fatalf("unexpected qwen3_5_moe config: %+v", cfg)
		}
		for i, lc := range cfg.Layers {
			if !lc.IsMoE || lc.IsDeltaNet != (i < 3) {
				t.Errorf("layer %d: IsMoE=%v IsDeltaNet=%v", i, lc.IsMoE, lc.IsDeltaNet)
			}
		}
	})

	t.Run("multimodal_wrapper_unwrap", func(t *testing.T) {
		t.Parallel()
		cfg, err := config.Parse([]byte(`{
			"model_type": "qwen3_5",
			"tie_word_embeddings": true,
			"vision_config": {"model_type": "qwen3_5_vision", "depth": 2},
			"text_config": {
				"model_type": "qwen3_5_text",
				"vocab_size": 128, "hidden_size": 32, "intermediate_size": 64,
				"num_hidden_layers": 4, "num_attention_heads": 2, "num_key_value_heads": 1,
				"head_dim": 16, "tie_word_embeddings": false
			}
		}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.ModelType != "qwen3_5" || !cfg.TieWordEmbeddings || !cfg.Layers[0].IsDeltaNet || cfg.Layers[3].IsDeltaNet {
			t.Fatalf("unexpected unwrapped qwen3_5: %+v", cfg)
		}
	})

	rejectCases := []struct {
		name    string
		json    string
		wantSub string
	}{
		{
			name:    "qwen3_5_attn_output_gate_false",
			json:    `{"model_type":"qwen3_5_text","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"head_dim":16,"attn_output_gate":false}`,
			wantSub: "attn_output_gate",
		},
		{
			name:    "qwen3_5_dense_rejects_num_experts",
			json:    `{"model_type":"qwen3_5_text","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":16,"num_experts":4}`,
			wantSub: "num_experts",
		},
		{
			name:    "qwen3_5_moe_rejects_norm_topk_false",
			json:    `{"model_type":"qwen3_5_moe_text","vocab_size":64,"hidden_size":32,"num_hidden_layers":2,"num_attention_heads":2,"head_dim":16,"norm_topk_prob":false}`,
			wantSub: "norm_topk_prob",
		},
		{
			name:    "qwen3_5_moe_rejects_decoder_sparse_step_2",
			json:    `{"model_type":"qwen3_5_moe_text","vocab_size":64,"hidden_size":32,"num_hidden_layers":2,"num_attention_heads":2,"head_dim":16,"decoder_sparse_step":2}`,
			wantSub: "decoder_sparse_step",
		},
		{
			name:    "qwen3_5_moe_rejects_mlp_only_layers",
			json:    `{"model_type":"qwen3_5_moe_text","vocab_size":64,"hidden_size":32,"num_hidden_layers":2,"num_attention_heads":2,"head_dim":16,"mlp_only_layers":[0]}`,
			wantSub: "mlp_only_layers",
		},
		{
			name:    "qwen3_5_wrapper_missing_text_config",
			json:    `{"model_type":"qwen3_5","vocab_size":64}`,
			wantSub: "text_config",
		},
		{
			name:    "llama_rejects_attn_output_gate",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"attn_output_gate":true}`,
			wantSub: "attn_output_gate",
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

func TestLoadC8OlmoHybridFixtureAndOptions(t *testing.T) {
	t.Parallel()

	t.Run("olmo_hybrid_tiny_fixture", func(t *testing.T) {
		t.Parallel()
		cfg, err := config.LoadFile(filepath.Join("..", "testdata", "olmo_hybrid-tiny", "config.json"))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.ModelType != "olmo_hybrid" {
			t.Fatalf("ModelType = %q, want olmo_hybrid", cfg.ModelType)
		}
		if cfg.NormKind != config.NormRMS || cfg.RMSNormEps != 1e-6 || cfg.QKNorm != config.QKNormWhole {
			t.Fatalf("unexpected norm: kind=%v eps=%g qk=%v", cfg.NormKind, cfg.RMSNormEps, cfg.QKNorm)
		}
		if cfg.AttnOutputGate || cfg.AttnGateFusedInQ {
			t.Fatalf("unexpected attn gate on olmo_hybrid: gate=%v fused=%v", cfg.AttnOutputGate, cfg.AttnGateFusedInQ)
		}
		wantDN := config.DeltaNetConfig{
			ConvKernelDim:  4,
			KeyHeadDim:     8,
			ValueHeadDim:   16,
			NumKeyHeads:    4,
			NumValueHeads:  4,
			AllowNegEigval: true,
			NormEps:        1e-5,
		}
		if cfg.DeltaNet != wantDN {
			t.Fatalf("DeltaNet = %+v, want %+v", cfg.DeltaNet, wantDN)
		}
		for i, lc := range cfg.Layers {
			if lc.UseRoPE {
				t.Errorf("layer %d: expected NoPE (rope_theta: null), got UseRoPE=true", i)
			}
			wantDelta := i < 3
			wantPlace := config.NormPre
			if !wantDelta {
				wantPlace = config.NormPostOnly
			}
			if lc.IsDeltaNet != wantDelta || lc.NormPlacement != wantPlace {
				t.Errorf("layer %d: IsDeltaNet=%v NormPlacement=%v, want %v/%v", i, lc.IsDeltaNet, lc.NormPlacement, wantDelta, wantPlace)
			}
		}
	})

	t.Run("defaults_and_rope_enabled", func(t *testing.T) {
		t.Parallel()
		// Default layer_types for 3 layers: linear, linear, full (last forced full).
		// Default linear heads = num_attention_heads=4, key_head_dim = int(0.75*64/4)=12,
		// value_head_dim = 24, allow_neg_eigval = true, RoPE enabled on full_attention.
		cfg, err := config.Parse([]byte(`{
			"model_type": "olmo_hybrid",
			"vocab_size": 128, "hidden_size": 64, "intermediate_size": 128,
			"num_hidden_layers": 3, "num_attention_heads": 4,
			"linear_allow_neg_eigval": false,
			"rope_parameters": {"rope_type": "default", "rope_theta": 500000.0}
		}`))
		if err != nil {
			t.Fatal(err)
		}
		if cfg.DeltaNet.NumKeyHeads != 4 || cfg.DeltaNet.NumValueHeads != 4 ||
			cfg.DeltaNet.KeyHeadDim != 12 || cfg.DeltaNet.ValueHeadDim != 24 ||
			cfg.DeltaNet.AllowNegEigval || cfg.DeltaNet.NormEps != 1e-5 {
			t.Fatalf("unexpected DeltaNet: %+v", cfg.DeltaNet)
		}
		if cfg.Layers[0].UseRoPE || cfg.Layers[1].UseRoPE || !cfg.Layers[2].UseRoPE {
			t.Fatalf("expected RoPE only on layer 2, got %+v", cfg.Layers)
		}
		if cfg.Layers[2].RoPE.Theta != 500000.0 {
			t.Fatalf("layer 2 RoPE theta = %g, want 500000", cfg.Layers[2].RoPE.Theta)
		}
	})

	rejectCases := []struct {
		name    string
		json    string
		wantSub string
	}{
		{
			name:    "olmo_hybrid_all_linear_rejected",
			json:    `{"model_type":"olmo_hybrid","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"layer_types":["linear_attention","linear_attention"]}`,
			wantSub: "olmo_hybrid requires at least one",
		},
		{
			name:    "olmo_hybrid_all_full_rejected",
			json:    `{"model_type":"olmo_hybrid","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"layer_types":["full_attention","full_attention"]}`,
			wantSub: "olmo_hybrid requires at least one",
		},
		{
			name:    "olmo_hybrid_full_attention_interval_rejected",
			json:    `{"model_type":"olmo_hybrid","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"full_attention_interval":2}`,
			wantSub: "full_attention_interval",
		},
		{
			name:    "olmo_hybrid_sliding_window_rejected",
			json:    `{"model_type":"olmo_hybrid","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"sliding_window":16}`,
			wantSub: "sliding_window",
		},
		{
			name:    "olmo_hybrid_partial_rotary_rejected",
			json:    `{"model_type":"olmo_hybrid","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"partial_rotary_factor":0.5}`,
			wantSub: "partial_rotary_factor",
		},
		{
			name:    "olmo_hybrid_conflicting_rope_theta_null",
			json:    `{"model_type":"olmo_hybrid","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"rope_theta":10000,"rope_parameters":{"rope_theta":null,"rope_type":"default"}}`,
			wantSub: "conflicting rope_theta",
		},
		{
			name:    "qwen3_next_rejects_linear_allow_neg_eigval",
			json:    `{"model_type":"qwen3_next","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"head_dim":16,"linear_allow_neg_eigval":true}`,
			wantSub: "linear_allow_neg_eigval",
		},
		{
			name:    "llama_rejects_linear_allow_neg_eigval",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"linear_allow_neg_eigval":true}`,
			wantSub: "linear_allow_neg_eigval",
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

func TestHFHeadDimAndKVHeadDefaults(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name     string
		json     string
		wantKV   int
		wantHDim int
	}{
		{
			name:     "qwen3_next_defaults",
			json:     `{"model_type":"qwen3_next","vocab_size":128,"hidden_size":2048,"intermediate_size":4096,"num_hidden_layers":4,"num_attention_heads":16}`,
			wantKV:   2,
			wantHDim: 256,
		},
		{
			name:     "qwen3_5_defaults",
			json:     `{"model_type":"qwen3_5_text","vocab_size":128,"hidden_size":2048,"intermediate_size":4096,"num_hidden_layers":4,"num_attention_heads":16}`,
			wantKV:   4,
			wantHDim: 256,
		},
		{
			name:     "qwen3_5_moe_defaults",
			json:     `{"model_type":"qwen3_5_moe_text","vocab_size":128,"hidden_size":2048,"num_hidden_layers":4,"num_attention_heads":16}`,
			wantKV:   2,
			wantHDim: 256,
		},
		{
			name:     "nemotron_h_omitted_defaults",
			json:     `{"model_type":"nemotron_h","vocab_size":128,"hidden_size":2048,"num_attention_heads":32,"hybrid_override_pattern":"M*"}`,
			wantKV:   8,
			wantHDim: 128,
		},
		{
			name:     "nemotron_h_explicit_null_kv_heads_falls_back_to_num_attention_heads",
			json:     `{"model_type":"nemotron_h","vocab_size":128,"hidden_size":2048,"num_attention_heads":4,"num_key_value_heads":null,"hybrid_override_pattern":"M*"}`,
			wantKV:   4,
			wantHDim: 128,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			cfg, err := config.Parse([]byte(tc.json))
			if err != nil {
				t.Fatalf("Parse: %v", err)
			}
			if cfg.NumKeyValueHeads != tc.wantKV {
				t.Errorf("NumKeyValueHeads = %d, want %d", cfg.NumKeyValueHeads, tc.wantKV)
			}
			if cfg.HeadDim != tc.wantHDim {
				t.Errorf("HeadDim = %d, want %d", cfg.HeadDim, tc.wantHDim)
			}
		})
	}
}

func TestB12AttnOutputGateAndMoEErrorMessages(t *testing.T) {
	t.Parallel()

	t.Run("qwen3_next_attn_output_gate_true_accepted", func(t *testing.T) {
		t.Parallel()
		cfg, err := config.Parse([]byte(`{
			"model_type": "qwen3_next",
			"vocab_size": 128, "hidden_size": 64, "intermediate_size": 96,
			"num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
			"head_dim": 16, "attn_output_gate": true
		}`))
		if err != nil {
			t.Fatalf("Parse(qwen3_next attn_output_gate=true): %v", err)
		}
		if !cfg.AttnOutputGate {
			t.Fatal("expected AttnOutputGate=true")
		}
	})

	t.Run("qwen3_next_attn_output_gate_false_specific_error", func(t *testing.T) {
		t.Parallel()
		_, err := config.Parse([]byte(`{
			"model_type": "qwen3_next",
			"vocab_size": 128, "hidden_size": 64, "intermediate_size": 96,
			"num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
			"head_dim": 16, "attn_output_gate": false
		}`))
		if err == nil || !strings.Contains(err.Error(), "attn_output_gate=false is not implemented for qwen3_next") {
			t.Fatalf("err = %v, want substring %q", err, "attn_output_gate=false is not implemented for qwen3_next")
		}
	})

	t.Run("moe_validate_errors_list_bailing_hybrid", func(t *testing.T) {
		t.Parallel()
		fields := []string{
			`"first_k_dense_replace": 1`,
			`"n_shared_experts": 1`,
			`"n_routed_experts": 4`,
			`"n_group": 2`,
			`"topk_group": 1`,
			`"routed_scaling_factor": 1.5`,
			`"num_mtp_layers": 1`,
			`"num_nextn_predict_layers": 1`,
		}
		for _, field := range fields {
			raw := `{"model_type":"mixtral","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_local_experts":4,"num_experts_per_tok":2,` + field + `}`
			_, err := config.Parse([]byte(raw))
			if err == nil || !strings.Contains(err.Error(), "bailing_hybrid") {
				t.Errorf("Parse(%s): err = %v, want error mentioning bailing_hybrid", field, err)
			}
		}
	})
}
