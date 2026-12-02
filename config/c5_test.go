package config

import (
	"path/filepath"
	"strings"
	"testing"
)

func TestLoadC5Fixtures(t *testing.T) {
	t.Parallel()

	cohere, err := LoadFile(filepath.Join("..", "testdata", "cohere-tiny", "config.json"))
	if err != nil {
		t.Fatalf("LoadFile(cohere-tiny): %v", err)
	}
	if cohere.ModelType != "cohere" || cohere.VocabSize != 256 || cohere.HiddenSize != 64 ||
		cohere.NumHiddenLayers != 4 || cohere.NumAttentionHeads != 4 || cohere.NumKeyValueHeads != 2 ||
		cohere.HeadDim != 16 || cohere.IntermediateSize != 128 || cohere.NormKind != NormLayerNoBias ||
		cohere.LayerNormEps != 1e-5 || cohere.RMSNormEps != 0 || cohere.LogitScale != 0.125 ||
		cohere.LogitsScaling != 1.0 || cohere.NormPlacement != NormParallel || !cohere.TieWordEmbeddings ||
		cohere.AttentionBias || cohere.HiddenAct != ActSiLU || cohere.LearnedPosEmbed || cohere.NonGatedMLP {
		t.Fatalf("unexpected cohere-tiny config: %+v", cohere)
	}
	for i, lc := range cohere.Layers {
		if lc.SlidingWindow != 0 || !lc.UseRoPE || lc.RoPE.Type != "default" ||
			lc.RoPE.Theta != 10000.0 || lc.RoPE.RotaryDim != 16 ||
			lc.RoPE.MRoPELayout != MRoPEPairwise || lc.RoPE.MRoPESection != [3]int{} {
			t.Fatalf("cohere layer %d = %+v", i, lc)
		}
	}

	cohere2, err := LoadFile(filepath.Join("..", "testdata", "cohere2-tiny", "config.json"))
	if err != nil {
		t.Fatalf("LoadFile(cohere2-tiny): %v", err)
	}
	if cohere2.ModelType != "cohere2" || cohere2.VocabSize != 256 || cohere2.HiddenSize != 64 ||
		cohere2.NumHiddenLayers != 4 || cohere2.NumAttentionHeads != 4 || cohere2.NumKeyValueHeads != 2 ||
		cohere2.HeadDim != 16 || cohere2.IntermediateSize != 128 || cohere2.NormKind != NormLayerNoBias ||
		cohere2.LayerNormEps != 1e-5 || cohere2.LogitScale != 0.25 || cohere2.NormPlacement != NormParallel ||
		!cohere2.TieWordEmbeddings || cohere2.AttentionBias || cohere2.HiddenAct != ActSiLU {
		t.Fatalf("unexpected cohere2-tiny config: %+v", cohere2)
	}
	for i := range 3 {
		lc := cohere2.Layers[i]
		if lc.SlidingWindow != 8 || !lc.UseRoPE || lc.RoPE.MRoPELayout != MRoPEPairwise || lc.RoPE.MRoPESection != [3]int{} {
			t.Fatalf("cohere2 sliding layer %d = %+v", i, lc)
		}
	}
	full := cohere2.Layers[3]
	if full.SlidingWindow != 0 || full.UseRoPE {
		t.Fatalf("cohere2 full layer 3 = %+v", full)
	}
}

func TestParseC5DefaultsAndVariants(t *testing.T) {
	t.Parallel()

	// Minimal Cohere config exercises HF defaults: theta=500000, logit_scale=0.0625,
	// layer_norm_eps=1e-5, tie_word_embeddings=true.
	c1, err := Parse([]byte(`{
		"model_type": "cohere",
		"vocab_size": 256,
		"hidden_size": 64,
		"intermediate_size": 128,
		"num_hidden_layers": 2,
		"num_attention_heads": 4
	}`))
	if err != nil {
		t.Fatalf("Parse(cohere defaults): %v", err)
	}
	if c1.RopeTheta != 500000.0 || c1.LogitScale != 0.0625 || c1.LayerNormEps != 1e-5 ||
		!c1.TieWordEmbeddings || c1.NumKeyValueHeads != 4 || c1.NormKind != NormLayerNoBias ||
		c1.NormPlacement != NormParallel {
		t.Fatalf("unexpected cohere defaults: %+v", c1)
	}

	// Minimal Cohere2 config exercises HF defaults: theta=10000, logit_scale=0.0625,
	// sliding_window=4096, sliding_window_pattern=4 (layers 0-2 sliding+RoPE, 3 full+NoPE, 4 sliding+RoPE).
	c2, err := Parse([]byte(`{
		"model_type": "cohere2",
		"vocab_size": 256,
		"hidden_size": 64,
		"intermediate_size": 128,
		"num_hidden_layers": 5,
		"num_attention_heads": 4,
		"num_key_value_heads": 2
	}`))
	if err != nil {
		t.Fatalf("Parse(cohere2 defaults): %v", err)
	}
	if c2.RopeTheta != 10000.0 || c2.LogitScale != 0.0625 || c2.LayerNormEps != 1e-5 || !c2.TieWordEmbeddings {
		t.Fatalf("unexpected cohere2 defaults: %+v", c2)
	}
	for i, wantFull := range []bool{false, false, false, true, false} {
		lc := c2.Layers[i]
		if wantFull {
			if lc.SlidingWindow != 0 || lc.UseRoPE {
				t.Fatalf("cohere2 default layer %d = %+v, want full+NoPE", i, lc)
			}
		} else {
			if lc.SlidingWindow != 4096 || !lc.UseRoPE || lc.RoPE.MRoPELayout != MRoPEPairwise {
				t.Fatalf("cohere2 default layer %d = %+v, want sliding(4096)+RoPE", i, lc)
			}
		}
	}

	// Cohere2 with explicit sliding_window_pattern=2 (alternating sliding, full).
	c2Pat, err := Parse([]byte(`{
		"model_type": "cohere2",
		"vocab_size": 256,
		"hidden_size": 64,
		"intermediate_size": 128,
		"num_hidden_layers": 4,
		"num_attention_heads": 4,
		"sliding_window": 16,
		"sliding_window_pattern": 2
	}`))
	if err != nil {
		t.Fatalf("Parse(cohere2 pattern=2): %v", err)
	}
	for i, wantSliding := range []bool{true, false, true, false} {
		lc := c2Pat.Layers[i]
		if wantSliding && (lc.SlidingWindow != 16 || !lc.UseRoPE) {
			t.Fatalf("cohere2 pattern=2 layer %d = %+v, want sliding(16)+RoPE", i, lc)
		}
		if !wantSliding && (lc.SlidingWindow != 0 || lc.UseRoPE) {
			t.Fatalf("cohere2 pattern=2 layer %d = %+v, want full+NoPE", i, lc)
		}
	}

	// Real GPT-2 small shape: n_inner omitted -> 4*n_embd, gelu_new, tied head, LayerNorm with bias.
	gpt2, err := Parse([]byte(`{
		"model_type": "gpt2",
		"vocab_size": 50257,
		"n_embd": 768,
		"n_layer": 12,
		"n_head": 12,
		"n_positions": 1024,
		"layer_norm_epsilon": 1e-5,
		"activation_function": "gelu_new"
	}`))
	if err != nil {
		t.Fatalf("Parse(gpt2): %v", err)
	}
	if gpt2.ModelType != "gpt2" || gpt2.VocabSize != 50257 || gpt2.HiddenSize != 768 ||
		gpt2.NumHiddenLayers != 12 || gpt2.NumAttentionHeads != 12 || gpt2.NumKeyValueHeads != 12 ||
		gpt2.HeadDim != 64 || gpt2.IntermediateSize != 3072 || gpt2.MaxPositionEmbeddings != 1024 ||
		gpt2.NormKind != NormLayer || gpt2.LayerNormEps != 1e-5 || gpt2.RMSNormEps != 0 ||
		gpt2.HiddenAct != ActGELUNew || !gpt2.TieWordEmbeddings || !gpt2.AttentionBias ||
		!gpt2.LearnedPosEmbed || !gpt2.NonGatedMLP || gpt2.NormPlacement != NormPre ||
		gpt2.LogitScale != 1.0 || gpt2.RopeTheta != 0 || gpt2.RopeType != "" {
		t.Fatalf("unexpected gpt2 config: %+v", gpt2)
	}
	for i, lc := range gpt2.Layers {
		if lc.SlidingWindow != 0 || lc.UseRoPE {
			t.Fatalf("gpt2 layer %d = %+v, want full+NoPE", i, lc)
		}
	}

	// GPT-2 with custom n_inner, exact-erf gelu, and untied head.
	gpt2Var, err := Parse([]byte(`{
		"model_type": "gpt2",
		"vocab_size": 128,
		"n_embd": 32,
		"n_layer": 2,
		"n_head": 4,
		"n_positions": 64,
		"n_inner": 96,
		"activation_function": "gelu",
		"tie_word_embeddings": false
	}`))
	if err != nil {
		t.Fatalf("Parse(gpt2 variant): %v", err)
	}
	if gpt2Var.IntermediateSize != 96 || gpt2Var.HiddenAct != ActGELU || gpt2Var.TieWordEmbeddings {
		t.Fatalf("unexpected gpt2 variant: %+v", gpt2Var)
	}
}

func TestParseC5Rejections(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name    string
		json    string
		wantSub string
	}{
		{
			name:    "cohere use_qk_norm true",
			json:    `{"model_type":"cohere","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"use_qk_norm":true}`,
			wantSub: "use_qk_norm",
		},
		{
			name:    "cohere sliding_window",
			json:    `{"model_type":"cohere","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"sliding_window":8}`,
			wantSub: "sliding_window",
		},
		{
			name:    "cohere layer_types",
			json:    `{"model_type":"cohere","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"layer_types":["full_attention","full_attention"]}`,
			wantSub: "layer_types",
		},
		{
			name:    "cohere sliding_window_pattern",
			json:    `{"model_type":"cohere","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"sliding_window_pattern":4}`,
			wantSub: "sliding_window_pattern",
		},
		{
			name:    "cohere rms_norm_eps",
			json:    `{"model_type":"cohere","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"rms_norm_eps":1e-5}`,
			wantSub: "rms_norm_eps",
		},
		{
			name:    "cohere bad logit_scale",
			json:    `{"model_type":"cohere","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"logit_scale":0}`,
			wantSub: "logit_scale",
		},
		{
			name:    "cohere mrope_section rejected",
			json:    `{"model_type":"cohere","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"rope_parameters":{"rope_type":"default","mrope_section":[1,1,2]}}`,
			wantSub: "mrope_section",
		},
		{
			name:    "cohere2 use_qk_norm rejected",
			json:    `{"model_type":"cohere2","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"use_qk_norm":true}`,
			wantSub: "use_qk_norm",
		},
		{
			name:    "cohere2 bad sliding_window_pattern",
			json:    `{"model_type":"cohere2","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"sliding_window_pattern":0}`,
			wantSub: "sliding_window_pattern",
		},
		{
			name:    "cohere2 no_rope_layers rejected",
			json:    `{"model_type":"cohere2","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"no_rope_layers":[1,0]}`,
			wantSub: "no_rope_layers",
		},
		{
			name:    "gpt2 scale_attn_weights false",
			json:    `{"model_type":"gpt2","vocab_size":64,"n_embd":32,"n_layer":2,"n_head":4,"n_positions":64,"scale_attn_weights":false}`,
			wantSub: "scale_attn_weights",
		},
		{
			name:    "gpt2 scale_attn_by_inverse_layer_idx true",
			json:    `{"model_type":"gpt2","vocab_size":64,"n_embd":32,"n_layer":2,"n_head":4,"n_positions":64,"scale_attn_by_inverse_layer_idx":true}`,
			wantSub: "scale_attn_by_inverse_layer_idx",
		},
		{
			name:    "gpt2 reorder_and_upcast_attn true",
			json:    `{"model_type":"gpt2","vocab_size":64,"n_embd":32,"n_layer":2,"n_head":4,"n_positions":64,"reorder_and_upcast_attn":true}`,
			wantSub: "reorder_and_upcast_attn",
		},
		{
			name:    "gpt2 add_cross_attention true",
			json:    `{"model_type":"gpt2","vocab_size":64,"n_embd":32,"n_layer":2,"n_head":4,"n_positions":64,"add_cross_attention":true}`,
			wantSub: "add_cross_attention",
		},
		{
			name:    "gpt2 unsupported activation_function",
			json:    `{"model_type":"gpt2","vocab_size":64,"n_embd":32,"n_layer":2,"n_head":4,"n_positions":64,"activation_function":"relu"}`,
			wantSub: "activation_function",
		},
		{
			name:    "gpt2 hidden_act rejected",
			json:    `{"model_type":"gpt2","vocab_size":64,"n_embd":32,"n_layer":2,"n_head":4,"n_positions":64,"hidden_act":"silu"}`,
			wantSub: "hidden_act",
		},
		{
			name:    "gpt2 rms_norm_eps rejected",
			json:    `{"model_type":"gpt2","vocab_size":64,"n_embd":32,"n_layer":2,"n_head":4,"n_positions":64,"rms_norm_eps":1e-5}`,
			wantSub: "rms_norm_eps",
		},
		{
			name:    "gpt2 rope_theta rejected",
			json:    `{"model_type":"gpt2","vocab_size":64,"n_embd":32,"n_layer":2,"n_head":4,"n_positions":64,"rope_theta":10000}`,
			wantSub: "rope_theta",
		},
		{
			name:    "gpt2 attention_bias false rejected",
			json:    `{"model_type":"gpt2","vocab_size":64,"n_embd":32,"n_layer":2,"n_head":4,"n_positions":64,"attention_bias":false}`,
			wantSub: "attention_bias",
		},
		{
			name:    "gpt2 missing n_positions",
			json:    `{"model_type":"gpt2","vocab_size":64,"n_embd":32,"n_layer":2,"n_head":4}`,
			wantSub: "n_positions",
		},
		{
			name:    "gpt2 gqa rejected",
			json:    `{"model_type":"gpt2","vocab_size":64,"n_embd":32,"n_layer":2,"n_head":4,"num_key_value_heads":2,"n_positions":64}`,
			wantSub: "num_key_value_heads",
		},
		{
			name:    "gpt2 conflicting n_embd and hidden_size",
			json:    `{"model_type":"gpt2","vocab_size":64,"n_embd":32,"hidden_size":64,"n_layer":2,"n_head":4,"n_positions":64}`,
			wantSub: "n_embd",
		},
		{
			name:    "llama logit_scale rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"logit_scale":0.125}`,
			wantSub: "logit_scale",
		},
		{
			name:    "llama layer_norm_eps rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"layer_norm_eps":1e-5}`,
			wantSub: "layer_norm_eps",
		},
		{
			name:    "llama n_embd rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"n_embd":32}`,
			wantSub: "n_embd",
		},
		{
			name:    "llama activation_function rejected",
			json:    `{"model_type":"llama","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"activation_function":"gelu_new"}`,
			wantSub: "activation_function",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := Parse([]byte(tc.json))
			if err == nil {
				t.Fatalf("Parse succeeded, want error containing %q", tc.wantSub)
			}
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("Parse error = %q, want substring %q", err.Error(), tc.wantSub)
			}
		})
	}
}
