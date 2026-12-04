package config

import (
	"math"
	"path/filepath"
	"strings"
	"testing"
)

func TestLoadLlamaTinyFixture(t *testing.T) {
	t.Parallel()
	cfg, err := LoadFile(filepath.Join("..", "testdata", "llama-tiny", "config.json"))
	if err != nil {
		t.Fatalf("LoadFile(llama-tiny): %v", err)
	}
	if cfg.ModelType != "llama" || cfg.VocabSize != 256 || cfg.HiddenSize != 64 ||
		cfg.NumHiddenLayers != 4 || cfg.NumAttentionHeads != 4 || cfg.NumKeyValueHeads != 2 ||
		cfg.HeadDim != 16 || cfg.IntermediateSize != 128 || cfg.RMSNormEps != 1e-5 ||
		cfg.RopeTheta != 500000.0 || cfg.TieWordEmbeddings || cfg.AttentionBias {
		t.Fatalf("unexpected parsed config: %+v", cfg)
	}
}

func TestParseLlamaClusterVariants(t *testing.T) {
	t.Parallel()

	// Qwen2 defaults: attention_bias=true, tie_word_embeddings=false (HF's Qwen2Config
	// default), derived head_dim.
	qwen2JSON := `{
		"model_type": "qwen2",
		"vocab_size": 1000,
		"hidden_size": 128,
		"intermediate_size": 256,
		"num_hidden_layers": 2,
		"num_attention_heads": 8,
		"num_key_value_heads": 2,
		"rms_norm_eps": 1e-6,
		"rope_theta": 1000000.0
	}`
	q2, err := Parse([]byte(qwen2JSON))
	if err != nil {
		t.Fatalf("Parse(qwen2): %v", err)
	}
	if q2.HeadDim != 16 || !q2.AttentionBias || q2.TieWordEmbeddings || q2.RopeTheta != 1000000.0 {
		t.Fatalf("qwen2 = %+v", q2)
	}

	// Mistral without sliding window (sliding_window: null), untied default.
	mistralJSON := `{
		"model_type": "mistral",
		"vocab_size": 512,
		"hidden_size": 64,
		"intermediate_size": 128,
		"num_hidden_layers": 2,
		"num_attention_heads": 4,
		"sliding_window": null
	}`
	m, err := Parse([]byte(mistralJSON))
	if err != nil {
		t.Fatalf("Parse(mistral): %v", err)
	}
	if m.NumKeyValueHeads != 4 || m.HeadDim != 16 || m.TieWordEmbeddings || m.AttentionBias || m.RopeTheta != 10000.0 {
		t.Fatalf("mistral = %+v", m)
	}
}

func TestLoadC1Fixtures(t *testing.T) {
	t.Parallel()

	phi3, err := LoadFile(filepath.Join("..", "testdata", "phi3-tiny", "config.json"))
	if err != nil {
		t.Fatalf("LoadFile(phi3-tiny): %v", err)
	}
	if phi3.ModelType != "phi3" || phi3.VocabSize != 128 || phi3.HiddenSize != 64 ||
		phi3.NumHiddenLayers != 3 || phi3.NumAttentionHeads != 4 || phi3.NumKeyValueHeads != 2 ||
		phi3.HeadDim != 16 || phi3.IntermediateSize != 128 || phi3.RMSNormEps != 1e-5 ||
		phi3.RopeTheta != 10000.0 || phi3.RopeType != "default" || phi3.TieWordEmbeddings ||
		phi3.AttentionBias || phi3.AttentionScale != 1.0/math.Sqrt(float64(phi3.HeadDim)) {
		t.Fatalf("unexpected phi3 config: %+v", phi3)
	}

	ilm2, err := LoadFile(filepath.Join("..", "testdata", "internlm2-tiny", "config.json"))
	if err != nil {
		t.Fatalf("LoadFile(internlm2-tiny): %v", err)
	}
	if ilm2.ModelType != "internlm2" || ilm2.VocabSize != 256 || ilm2.HiddenSize != 64 ||
		ilm2.NumHiddenLayers != 3 || ilm2.NumAttentionHeads != 8 || ilm2.NumKeyValueHeads != 2 ||
		ilm2.HeadDim != 8 || ilm2.IntermediateSize != 128 || ilm2.MaxPositionEmbeddings != 128 ||
		ilm2.RMSNormEps != 1e-5 || ilm2.RopeTheta != 1000000.0 || ilm2.RopeType != "dynamic" ||
		ilm2.TieWordEmbeddings || ilm2.AttentionBias {
		t.Fatalf("unexpected internlm2 config: %+v", ilm2)
	}

	ilm3, err := LoadFile(filepath.Join("..", "testdata", "internlm3-tiny", "config.json"))
	if err != nil {
		t.Fatalf("LoadFile(internlm3-tiny): %v", err)
	}
	if ilm3.ModelType != "internlm3" || ilm3.VocabSize != 256 || ilm3.HiddenSize != 64 ||
		ilm3.NumHiddenLayers != 3 || ilm3.NumAttentionHeads != 4 || ilm3.NumKeyValueHeads != 2 ||
		ilm3.HeadDim != 16 || ilm3.IntermediateSize != 128 || ilm3.MaxPositionEmbeddings != 128 ||
		ilm3.RMSNormEps != 1e-5 || ilm3.RopeTheta != 50000000.0 || ilm3.RopeType != "dynamic" ||
		ilm3.TieWordEmbeddings || ilm3.AttentionBias {
		t.Fatalf("unexpected internlm3 config: %+v", ilm3)
	}

	granite, err := LoadFile(filepath.Join("..", "testdata", "granite-dense-tiny", "config.json"))
	if err != nil {
		t.Fatalf("LoadFile(granite-dense-tiny): %v", err)
	}
	if granite.ModelType != "granite" || granite.VocabSize != 512 || granite.HiddenSize != 64 ||
		granite.NumHiddenLayers != 4 || granite.NumAttentionHeads != 8 || granite.NumKeyValueHeads != 2 ||
		granite.HeadDim != 8 || granite.IntermediateSize != 128 || granite.RMSNormEps != 1e-6 ||
		granite.RopeTheta != 10000000.0 || granite.RopeType != "default" || granite.TieWordEmbeddings ||
		granite.AttentionBias || granite.EmbeddingMultiplier != 12.0 || granite.AttentionScale != 0.5 ||
		granite.ResidualMultiplier != 1.0 || granite.LogitsScaling != 6.0 {
		t.Fatalf("unexpected granite config: %+v", granite)
	}

	// Granite defaults when multipliers are omitted: all four default to 1.0, untied.
	graniteDefault, err := Parse([]byte(`{
		"model_type": "granite",
		"vocab_size": 128,
		"hidden_size": 32,
		"intermediate_size": 64,
		"num_hidden_layers": 1,
		"num_attention_heads": 4
	}`))
	if err != nil {
		t.Fatalf("Parse(granite defaults): %v", err)
	}
	if graniteDefault.TieWordEmbeddings || graniteDefault.EmbeddingMultiplier != 1.0 ||
		graniteDefault.AttentionScale != 1.0 || graniteDefault.ResidualMultiplier != 1.0 ||
		graniteDefault.LogitsScaling != 1.0 {
		t.Fatalf("unexpected granite defaults: %+v", graniteDefault)
	}
}

func TestParseRejectsUnsupported(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name    string
		json    string
		wantSub string
	}{
		{
			name:    "unsupported_model_type",
			json:    `{"model_type":"gemma3","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2}`,
			wantSub: "gemma3",
		},
		{
			name:    "qwen2_use_sliding_window",
			json:    `{"model_type":"qwen2","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"sliding_window":4096,"use_sliding_window":true}`,
			wantSub: "sliding_window",
		},
		{
			name:    "phi3_nonpositive_sliding_window",
			json:    `{"model_type":"phi3","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"sliding_window":0}`,
			wantSub: "sliding_window",
		},
		{
			name:    "mistral_nonpositive_sliding_window",
			json:    `{"model_type":"mistral","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"sliding_window":0}`,
			wantSub: "sliding_window",
		},
		{
			name:    "mistral_attention_bias",
			json:    `{"model_type":"mistral","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"attention_bias":true}`,
			wantSub: "attention_bias",
		},
		{
			name:    "ministral3_attention_bias",
			json:    `{"model_type":"ministral3","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"attention_bias":true}`,
			wantSub: "attention_bias",
		},
		{
			name:    "phi3_rope_scaling_longrope",
			json:    `{"model_type":"phi3","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"rope_scaling":{"type":"longrope","short_factor":[1.0,1.0],"long_factor":[2.0,2.0]}}`,
			wantSub: "longrope",
		},
		{
			name:    "phi3_rope_scaling_su",
			json:    `{"model_type":"phi3","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"rope_scaling":{"type":"su"}}`,
			wantSub: "su",
		},
		{
			name:    "phi3_partial_rotary",
			json:    `{"model_type":"phi3","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"rope_parameters":{"rope_type":"default","partial_rotary_factor":0.5}}`,
			wantSub: "partial_rotary_factor",
		},
		{
			name:    "phi3_attention_bias",
			json:    `{"model_type":"phi3","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"attention_bias":true}`,
			wantSub: "attention_bias",
		},
		{
			name:    "internlm2_bias",
			json:    `{"model_type":"internlm2","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"bias":true}`,
			wantSub: "bias",
		},
		{
			name:    "rope_scaling_llama3",
			json:    `{"model_type":"llama","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"rope_scaling":{"rope_type":"llama3","factor":8.0}}`,
			wantSub: "llama3",
		},
		{
			name:    "rope_scaling_legacy_type_longrope",
			json:    `{"model_type":"llama","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"rope_scaling":{"type":"longrope","factor":4.0}}`,
			wantSub: "longrope",
		},
		{
			name:    "rope_scaling_linear_missing_factor",
			json:    `{"model_type":"llama","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"rope_scaling":{"rope_type":"linear"}}`,
			wantSub: "factor",
		},
		{
			name:    "yarn_missing_orig_max_pos",
			json:    `{"model_type":"ministral3","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"rope_parameters":{"rope_type":"yarn","factor":4.0}}`,
			wantSub: "original_max_position_embeddings",
		},
		{
			name:    "llama4_scaling_beta_on_llama",
			json:    `{"model_type":"llama","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"rope_parameters":{"rope_type":"default","llama_4_scaling_beta":0.2}}`,
			wantSub: "llama_4_scaling_beta",
		},
		{
			name:    "no_rope_layers_on_llama",
			json:    `{"model_type":"llama","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":2,"num_attention_heads":2,"no_rope_layers":[1,0]}`,
			wantSub: "no_rope_layers",
		},
		{
			name:    "smollm3_no_rope_layers_bad_value",
			json:    `{"model_type":"smollm3","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":2,"num_attention_heads":2,"no_rope_layers":[1,2]}`,
			wantSub: "no_rope_layers",
		},
		{
			name:    "smollm3_no_rope_layers_wrong_len",
			json:    `{"model_type":"smollm3","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":2,"num_attention_heads":2,"no_rope_layers":[1]}`,
			wantSub: "no_rope_layers",
		},
		{
			name:    "layer_types_on_mistral",
			json:    `{"model_type":"mistral","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"layer_types":["full_attention"]}`,
			wantSub: "layer_types",
		},
		{
			name:    "olmo3_unknown_layer_type",
			json:    `{"model_type":"olmo3","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"layer_types":["linear_attention"]}`,
			wantSub: "linear_attention",
		},
		{
			name:    "olmo3_unknown_rope_parameters_key",
			json:    `{"model_type":"olmo3","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"layer_types":["full_attention"],"rope_parameters":{"full_attention":{"rope_type":"default"},"linear_attention":{"rope_type":"default"}}}`,
			wantSub: "linear_attention",
		},
		{
			name:    "olmo3_sliding_without_window",
			json:    `{"model_type":"olmo3","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":2,"num_attention_heads":2,"layer_types":["sliding_attention","full_attention"]}`,
			wantSub: "sliding_window",
		},
		{
			name:    "per_layer_rope_parameters_on_llama",
			json:    `{"model_type":"llama","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"rope_parameters":{"full_attention":{"rope_type":"default"}}}`,
			wantSub: "rope_parameters",
		},
		{
			name:    "rope_parameters_longrope",
			json:    `{"model_type":"phi3","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"rope_parameters":{"rope_type":"longrope","rope_theta":10000.0}}`,
			wantSub: "longrope",
		},
		{
			name:    "rope_dynamic_missing_max_pos",
			json:    `{"model_type":"internlm3","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"rope_parameters":{"rope_type":"dynamic","factor":6.0,"rope_theta":500000.0}}`,
			wantSub: "max_position_embeddings",
		},
		{
			name:    "rope_dynamic_missing_factor",
			json:    `{"model_type":"internlm3","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"max_position_embeddings":128,"rope_parameters":{"rope_type":"dynamic","rope_theta":500000.0}}`,
			wantSub: "factor",
		},
		{
			name:    "partial_rotary",
			json:    `{"model_type":"llama","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"partial_rotary_factor":0.5}`,
			wantSub: "partial_rotary_factor",
		},
		{
			name:    "unsupported_act",
			json:    `{"model_type":"llama","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"hidden_act":"gelu"}`,
			wantSub: "gelu",
		},
		{
			name:    "granite_scalar_on_llama",
			json:    `{"model_type":"llama","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"logits_scaling":2.0}`,
			wantSub: "logits_scaling",
		},
		{
			name:    "granite_zero_logits_scaling",
			json:    `{"model_type":"granite","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"logits_scaling":0}`,
			wantSub: "logits_scaling",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Parse([]byte(tc.json))
			if err == nil {
				t.Fatalf("Parse(%s) succeeded, want error containing %q", tc.name, tc.wantSub)
			}
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("Parse(%s) error = %q, want substring %q", tc.name, err.Error(), tc.wantSub)
			}
		})
	}
}

// Qwen2.5 checkpoints ship sliding_window alongside use_sliding_window=false.
func TestParseQwen2SlidingWindowOff(t *testing.T) {
	t.Parallel()
	m, err := Parse([]byte(`{"model_type":"qwen2","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"sliding_window":32768,"use_sliding_window":false}`))
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if m.ModelType != "qwen2" {
		t.Fatalf("ModelType = %q", m.ModelType)
	}
}

func TestLoadC2aFixtures(t *testing.T) {
	t.Parallel()

	mistral, err := LoadFile(filepath.Join("..", "testdata", "mistral-tiny-window", "config.json"))
	if err != nil {
		t.Fatalf("LoadFile(mistral-tiny-window): %v", err)
	}
	if mistral.ModelType != "mistral" || mistral.NumHiddenLayers != 3 || mistral.HeadDim != 32 ||
		mistral.NormPlacement != NormPre || mistral.QKNorm != QKNormNone {
		t.Fatalf("unexpected mistral-tiny-window config: %+v", mistral)
	}
	for i, lc := range mistral.Layers {
		if lc.SlidingWindow != 16 || !lc.UseRoPE || lc.RoPE.Type != "default" || lc.RoPE.Theta != 10000.0 {
			t.Fatalf("mistral layer %d = %+v", i, lc)
		}
	}

	smol, err := LoadFile(filepath.Join("..", "testdata", "smollm3-tiny", "config.json"))
	if err != nil {
		t.Fatalf("LoadFile(smollm3-tiny): %v", err)
	}
	if smol.ModelType != "smollm3" || !smol.TieWordEmbeddings || smol.NormPlacement != NormPre || smol.QKNorm != QKNormNone {
		t.Fatalf("unexpected smollm3-tiny config: %+v", smol)
	}
	wantUseRoPE := []bool{true, true, true, false}
	for i, lc := range smol.Layers {
		if lc.SlidingWindow != 0 || lc.UseRoPE != wantUseRoPE[i] || lc.RoPE.Type != "default" || lc.RoPE.Theta != 5000000.0 {
			t.Fatalf("smollm3 layer %d = %+v, want UseRoPE=%v", i, lc, wantUseRoPE[i])
		}
	}

	min3, err := LoadFile(filepath.Join("..", "testdata", "ministral3-tiny", "config.json"))
	if err != nil {
		t.Fatalf("LoadFile(ministral3-tiny): %v", err)
	}
	if min3.ModelType != "ministral3" || min3.HeadDim != 8 || min3.TieWordEmbeddings ||
		min3.AttnQueryBeta != 0.2 || min3.AttnQueryOrigPos != 8 || min3.QKNorm != QKNormNone {
		t.Fatalf("unexpected ministral3-tiny config: %+v", min3)
	}
	for i, lc := range min3.Layers {
		r := lc.RoPE
		if lc.SlidingWindow != 0 || !lc.UseRoPE || r.Type != "yarn" || r.Theta != 1000000.0 ||
			r.Factor != 4.0 || r.OrigMaxPos != 8 || r.BetaFast != 32.0 || r.BetaSlow != 1.0 ||
			r.MScale != 0.5 || r.MScaleAllDim != 0.8 || r.AttentionFactor != 0 || !r.Truncate {
			t.Fatalf("ministral3 layer %d = %+v", i, lc)
		}
	}

	olmo, err := LoadFile(filepath.Join("..", "testdata", "olmo3-tiny", "config.json"))
	if err != nil {
		t.Fatalf("LoadFile(olmo3-tiny): %v", err)
	}
	if olmo.ModelType != "olmo3" || olmo.NormPlacement != NormPostOnly || olmo.QKNorm != QKNormWhole ||
		olmo.NumAttentionHeads != 8 || olmo.NumKeyValueHeads != 8 || olmo.HeadDim != 8 {
		t.Fatalf("unexpected olmo3-tiny config: %+v", olmo)
	}
	for i := range 3 {
		lc := olmo.Layers[i]
		if lc.SlidingWindow != 8 || !lc.UseRoPE || lc.RoPE.Type != "default" || lc.RoPE.Theta != 500000.0 {
			t.Fatalf("olmo3 sliding layer %d = %+v", i, lc)
		}
	}
	full := olmo.Layers[3]
	if full.SlidingWindow != 0 || !full.UseRoPE || full.RoPE.Type != "yarn" ||
		full.RoPE.Theta != 500000.0 || full.RoPE.Factor != 4.0 || full.RoPE.OrigMaxPos != 8 ||
		full.RoPE.AttentionFactor != 1.1 || full.RoPE.BetaFast != 32.0 || full.RoPE.BetaSlow != 1.0 || !full.RoPE.Truncate {
		t.Fatalf("olmo3 full layer 3 = %+v", full)
	}
}

func TestParseC2aVariants(t *testing.T) {
	t.Parallel()

	// Qwen3: per-head QK-norm, explicit head_dim != hidden_size/num_heads, sliding off by default.
	q3, err := Parse([]byte(`{
		"model_type": "qwen3",
		"vocab_size": 151936,
		"hidden_size": 1024,
		"intermediate_size": 3072,
		"num_hidden_layers": 2,
		"num_attention_heads": 16,
		"num_key_value_heads": 8,
		"head_dim": 128,
		"rms_norm_eps": 1e-6,
		"rope_theta": 1000000,
		"tie_word_embeddings": true,
		"sliding_window": 4096,
		"use_sliding_window": false
	}`))
	if err != nil {
		t.Fatalf("Parse(qwen3): %v", err)
	}
	if q3.QKNorm != QKNormPerHead || q3.NormPlacement != NormPre || q3.HeadDim != 128 ||
		!q3.TieWordEmbeddings || q3.AttentionBias || q3.Layers[0].SlidingWindow != 0 {
		t.Fatalf("unexpected qwen3 config: %+v", q3)
	}

	// SmolLM3: omitted no_rope_layers derives from no_rope_layer_interval (default 4); tie_word_embeddings defaults true.
	smol, err := Parse([]byte(`{
		"model_type": "smollm3",
		"vocab_size": 128,
		"hidden_size": 32,
		"intermediate_size": 64,
		"num_hidden_layers": 5,
		"num_attention_heads": 4,
		"num_key_value_heads": 2
	}`))
	if err != nil {
		t.Fatalf("Parse(smollm3 defaults): %v", err)
	}
	if !smol.TieWordEmbeddings || smol.RopeTheta != 2000000.0 {
		t.Fatalf("unexpected smollm3 defaults: %+v", smol)
	}
	wantUse := []bool{true, true, true, false, true}
	for i, w := range wantUse {
		if smol.Layers[i].UseRoPE != w {
			t.Fatalf("smollm3 default layer %d UseRoPE=%v, want %v", i, smol.Layers[i].UseRoPE, w)
		}
	}

	// Olmo3 legacy rope_scaling format applies YaRN to full_attention only, keeping sliding_attention default.
	olmoLegacy, err := Parse([]byte(`{
		"model_type": "olmo3",
		"vocab_size": 128,
		"hidden_size": 32,
		"intermediate_size": 64,
		"num_hidden_layers": 4,
		"num_attention_heads": 4,
		"sliding_window": 8,
		"rope_theta": 500000.0,
		"rope_scaling": {
			"rope_type": "yarn",
			"factor": 4.0,
			"original_max_position_embeddings": 8,
			"attention_factor": 1.1
		}
	}`))
	if err != nil {
		t.Fatalf("Parse(olmo3 legacy): %v", err)
	}
	if olmoLegacy.Layers[0].SlidingWindow != 8 || olmoLegacy.Layers[0].RoPE.Type != "default" ||
		olmoLegacy.Layers[3].SlidingWindow != 0 || olmoLegacy.Layers[3].RoPE.Type != "yarn" ||
		olmoLegacy.Layers[3].RoPE.AttentionFactor != 1.1 {
		t.Fatalf("unexpected olmo3 legacy layers: %+v", olmoLegacy.Layers)
	}
}
