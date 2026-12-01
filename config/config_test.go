package config

import (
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

	// Qwen2 defaults: attention_bias=true, tie_word_embeddings=true, derived head_dim.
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
	if q2.HeadDim != 16 || !q2.AttentionBias || !q2.TieWordEmbeddings || q2.RopeTheta != 1000000.0 {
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
			name:    "mistral_sliding_window",
			json:    `{"model_type":"mistral","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"sliding_window":4096}`,
			wantSub: "sliding_window",
		},
		{
			name:    "rope_scaling_llama3",
			json:    `{"model_type":"llama","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"rope_scaling":{"rope_type":"llama3","factor":8.0}}`,
			wantSub: "llama3",
		},
		{
			name:    "rope_scaling_legacy_type_yarn",
			json:    `{"model_type":"llama","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"rope_scaling":{"type":"yarn","factor":4.0}}`,
			wantSub: "yarn",
		},
		{
			name:    "rope_parameters_dynamic",
			json:    `{"model_type":"llama","vocab_size":10,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"rope_parameters":{"rope_type":"dynamic","rope_theta":500000.0}}`,
			wantSub: "dynamic",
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
