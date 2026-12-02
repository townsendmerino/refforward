package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestParseEncoderFamilies(t *testing.T) {
	t.Parallel()

	t.Run("bert defaults", func(t *testing.T) {
		t.Parallel()
		cfg, err := ParseEncoder([]byte(`{
			"model_type": "bert",
			"vocab_size": 30522,
			"hidden_size": 384,
			"num_hidden_layers": 6,
			"num_attention_heads": 12,
			"intermediate_size": 1536,
			"max_position_embeddings": 512
		}`))
		if err != nil {
			t.Fatalf("ParseEncoder(bert): %v", err)
		}
		if cfg.HeadDim != 32 || cfg.TypeVocabSize != 2 || cfg.LayerNormEps != 1e-12 ||
			cfg.PadTokenID != 0 || cfg.PositionOffset != 0 || !cfg.TieWordEmbeddings ||
			cfg.HiddenAct != ActGELU || cfg.NumLabels != 2 {
			t.Fatalf("unexpected bert defaults: %+v", cfg)
		}
	})

	t.Run("roberta position offset", func(t *testing.T) {
		t.Parallel()
		cfg, err := ParseEncoder([]byte(`{
			"model_type": "roberta",
			"vocab_size": 50265,
			"hidden_size": 768,
			"num_hidden_layers": 12,
			"num_attention_heads": 12,
			"intermediate_size": 3072,
			"max_position_embeddings": 514,
			"type_vocab_size": 1,
			"layer_norm_eps": 1e-5,
			"pad_token_id": 1,
			"position_embedding_type": "absolute",
			"hidden_act": "gelu"
		}`))
		if err != nil {
			t.Fatalf("ParseEncoder(roberta): %v", err)
		}
		if cfg.PadTokenID != 1 || cfg.PositionOffset != 2 || cfg.TypeVocabSize != 1 || cfg.LayerNormEps != 1e-5 || cfg.HeadDim != 64 {
			t.Fatalf("unexpected roberta cfg: %+v", cfg)
		}
	})

	t.Run("xlm-roberta default pad_token_id=1", func(t *testing.T) {
		t.Parallel()
		cfg, err := ParseEncoder([]byte(`{
			"model_type": "xlm-roberta",
			"vocab_size": 250002,
			"hidden_size": 768,
			"num_hidden_layers": 12,
			"num_attention_heads": 12,
			"intermediate_size": 3072,
			"max_position_embeddings": 514,
			"type_vocab_size": 1,
			"id2label": {"0": "LABEL_0"}
		}`))
		if err != nil {
			t.Fatalf("ParseEncoder(xlm-roberta): %v", err)
		}
		if cfg.PadTokenID != 1 || cfg.PositionOffset != 2 || cfg.NumLabels != 1 {
			t.Fatalf("unexpected xlm-roberta cfg: %+v", cfg)
		}
	})
}

func TestParseEncoderRejections(t *testing.T) {
	t.Parallel()

	base := `{
		"model_type": "bert",
		"vocab_size": 100,
		"hidden_size": 16,
		"num_hidden_layers": 2,
		"num_attention_heads": 4,
		"intermediate_size": 32,
		"max_position_embeddings": 64`

	cases := []struct {
		name    string
		json    string
		wantSub string
	}{
		{
			name:    "unsupported model_type",
			json:    `{"model_type":"albert","vocab_size":100,"hidden_size":16,"num_hidden_layers":2,"num_attention_heads":4,"intermediate_size":32,"max_position_embeddings":64}`,
			wantSub: "albert",
		},
		{
			name:    "relative position_embedding_type",
			json:    base + `, "position_embedding_type": "relative_key"}`,
			wantSub: "position_embedding_type",
		},
		{
			name:    "unsupported hidden_act",
			json:    base + `, "hidden_act": "gelu_new"}`,
			wantSub: "gelu_new",
		},
		{
			name:    "is_decoder true",
			json:    base + `, "is_decoder": true}`,
			wantSub: "is_decoder",
		},
		{
			name:    "add_cross_attention true",
			json:    base + `, "add_cross_attention": true}`,
			wantSub: "add_cross_attention",
		},
		{
			name:    "non-divisible heads",
			json:    `{"model_type":"bert","vocab_size":100,"hidden_size":18,"num_hidden_layers":2,"num_attention_heads":4,"intermediate_size":32,"max_position_embeddings":64}`,
			wantSub: "divisible",
		},
		{
			name:    "negative pad_token_id",
			json:    base + `, "pad_token_id": -1}`,
			wantSub: "pad_token_id",
		},
		{
			name:    "roberta offset >= max_pos",
			json:    `{"model_type":"roberta","vocab_size":100,"hidden_size":16,"num_hidden_layers":2,"num_attention_heads":4,"intermediate_size":32,"max_position_embeddings":4,"pad_token_id":3}`,
			wantSub: "position offset",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := ParseEncoder([]byte(tc.json))
			if err == nil {
				t.Fatalf("ParseEncoder succeeded, want error containing %q", tc.wantSub)
			}
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("error = %q, want substring %q", err.Error(), tc.wantSub)
			}
		})
	}
}

func TestParsePoolingConfig(t *testing.T) {
	t.Parallel()

	mode, err := ParsePoolingConfig([]byte(`{
		"word_embedding_dimension": 384,
		"pooling_mode_cls_token": false,
		"pooling_mode_mean_tokens": true,
		"pooling_mode_max_tokens": false,
		"pooling_mode_mean_sqrt_len_tokens": false
	}`), 384)
	if err != nil || mode != PoolMean {
		t.Fatalf("mean pooling: got (%v, %v), want (mean, nil)", mode, err)
	}

	mode, err = ParsePoolingConfig([]byte(`{
		"word_embedding_dimension": 768,
		"pooling_mode_cls_token": true,
		"pooling_mode_mean_tokens": false
	}`), 768)
	if err != nil || mode != PoolCLS {
		t.Fatalf("cls pooling: got (%v, %v), want (cls, nil)", mode, err)
	}

	rejects := []struct {
		name    string
		json    string
		wantSub string
	}{
		{"max pooling", `{"pooling_mode_max_tokens": true}`, "pooling_mode_max_tokens"},
		{"mean_sqrt_len", `{"pooling_mode_mean_sqrt_len_tokens": true}`, "pooling_mode_mean_sqrt_len_tokens"},
		{"weightedmean", `{"pooling_mode_weightedmean_tokens": true}`, "pooling_mode_weightedmean_tokens"},
		{"lasttoken", `{"pooling_mode_lasttoken": true}`, "pooling_mode_lasttoken"},
		{"include_prompt false", `{"pooling_mode_mean_tokens": true, "include_prompt": false}`, "include_prompt"},
		{"cls and mean", `{"pooling_mode_cls_token": true, "pooling_mode_mean_tokens": true}`, "multiple pooling modes"},
		{"none enabled", `{"pooling_mode_cls_token": false, "pooling_mode_mean_tokens": false}`, "no supported pooling mode"},
		{"dim mismatch", `{"word_embedding_dimension": 512, "pooling_mode_cls_token": true}`, "word_embedding_dimension"},
	}
	for _, tc := range rejects {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := ParsePoolingConfig([]byte(tc.json), 384)
			if err == nil {
				t.Fatalf("ParsePoolingConfig succeeded, want error containing %q", tc.wantSub)
			}
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("error = %q, want substring %q", err.Error(), tc.wantSub)
			}
		})
	}
}

func TestLoadEncoderDirModules(t *testing.T) {
	t.Parallel()

	baseCfg := `{
		"model_type": "bert",
		"vocab_size": 100,
		"hidden_size": 16,
		"num_hidden_layers": 1,
		"num_attention_heads": 4,
		"intermediate_size": 32,
		"max_position_embeddings": 64
	}`

	t.Run("mean + normalize", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(baseCfg), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "modules.json"), []byte(`[
			{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
			{"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
			{"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"}
		]`), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.MkdirAll(filepath.Join(dir, "1_Pooling"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "1_Pooling", "config.json"), []byte(`{
			"word_embedding_dimension": 16,
			"pooling_mode_mean_tokens": true
		}`), 0o644); err != nil {
			t.Fatal(err)
		}
		cfg, err := LoadEncoderDir(dir)
		if err != nil {
			t.Fatalf("LoadEncoderDir: %v", err)
		}
		if cfg.Pooling != PoolMean || !cfg.Normalize {
			t.Fatalf("got pooling=%v normalize=%v, want mean, true", cfg.Pooling, cfg.Normalize)
		}
	})

	t.Run("splade without pooling subdir", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(baseCfg), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "modules.json"), []byte(`[
			{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.sparse_encoder.models.MLMTransformer"},
			{"idx": 1, "name": "1", "path": "1_SpladePooling", "type": "sentence_transformers.sparse_encoder.models.SpladePooling"}
		]`), 0o644); err != nil {
			t.Fatal(err)
		}
		cfg, err := LoadEncoderDir(dir)
		if err != nil {
			t.Fatalf("LoadEncoderDir(splade): %v", err)
		}
		if cfg.Pooling != PoolSpladeMax || cfg.Normalize {
			t.Fatalf("got pooling=%v normalize=%v, want splade_max, false", cfg.Pooling, cfg.Normalize)
		}
	})

	t.Run("rejects unsupported Dense module by name", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(baseCfg), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "modules.json"), []byte(`[
			{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
			{"idx": 1, "name": "1", "path": "2_Dense", "type": "sentence_transformers.models.Dense"}
		]`), 0o644); err != nil {
			t.Fatal(err)
		}
		_, err := LoadEncoderDir(dir)
		if err == nil || !strings.Contains(err.Error(), "sentence_transformers.models.Dense") {
			t.Fatalf("got err=%v, want mention of sentence_transformers.models.Dense", err)
		}
	})
}

func TestParseEncoderNomicAndGTE(t *testing.T) {
	t.Parallel()

	t.Run("nomic_bert swiglu rope", func(t *testing.T) {
		t.Parallel()
		cfg, err := ParseEncoder([]byte(`{
			"model_type": "nomic_bert",
			"vocab_size": 30522,
			"pad_vocab_size_multiple": 64,
			"n_embd": 768,
			"n_layer": 12,
			"n_head": 12,
			"n_inner": 3072,
			"n_positions": 8192,
			"type_vocab_size": 2,
			"layer_norm_epsilon": 1e-12,
			"activation_function": "swiglu",
			"qkv_proj_bias": false,
			"mlp_fc1_bias": false,
			"mlp_fc2_bias": false,
			"rotary_emb_base": 1000,
			"rotary_emb_fraction": 1.0,
			"rotary_emb_interleaved": false
		}`))
		if err != nil {
			t.Fatalf("ParseEncoder(nomic_bert): %v", err)
		}
		if cfg.VocabSize != 30528 || cfg.HiddenSize != 768 || cfg.HeadDim != 64 ||
			cfg.PosType != EncPosRoPE || cfg.RopeTheta != 1000 || cfg.RotaryDim != 64 ||
			cfg.MLPType != EncMLPGated || cfg.HiddenAct != ActSiLU ||
			cfg.QKVProjBias || cfg.MLPFC1Bias || cfg.MLPFC2Bias || !cfg.PackQKV {
			t.Fatalf("unexpected nomic_bert cfg: %+v", cfg)
		}
	})

	t.Run("nomic_bert moe odd layers", func(t *testing.T) {
		t.Parallel()
		cfg, err := ParseEncoder([]byte(`{
			"model_type": "nomic_bert",
			"vocab_size": 250048,
			"n_embd": 768,
			"n_layer": 12,
			"n_head": 12,
			"n_inner": 3072,
			"n_positions": 2048,
			"type_vocab_size": 1,
			"layer_norm_epsilon": 1e-5,
			"activation_function": "gelu",
			"qkv_proj_bias": true,
			"mlp_fc1_bias": true,
			"mlp_fc2_bias": true,
			"rotary_emb_base": 10000,
			"rotary_emb_fraction": 1.0,
			"num_experts": 8,
			"moe_top_k": 2,
			"moe_every_n_layers": 2,
			"moe_normalize_expert_weights": false,
			"use_rms_norm": null
		}`))
		if err != nil {
			t.Fatalf("ParseEncoder(nomic_bert moe): %v", err)
		}
		if cfg.NumExperts != 8 || cfg.MoETopK != 2 || cfg.MoEEveryNLayers != 2 ||
			cfg.MoENormalizeExpertWeights != 0 || cfg.MLPType != EncMLPDense ||
			cfg.IsMoELayer(0) || !cfg.IsMoELayer(1) || cfg.IsMoELayer(2) || !cfg.IsMoELayer(3) {
			t.Fatalf("unexpected nomic_bert moe cfg: %+v", cfg)
		}
	})

	t.Run("gte rope geglu packed qkv", func(t *testing.T) {
		t.Parallel()
		cfg, err := ParseEncoder([]byte(`{
			"model_type": "gte",
			"vocab_size": 250048,
			"hidden_size": 768,
			"num_hidden_layers": 12,
			"num_attention_heads": 12,
			"intermediate_size": 3072,
			"max_position_embeddings": 8192,
			"type_vocab_size": 1,
			"layer_norm_eps": 1e-12,
			"layer_norm_type": "layer_norm",
			"hidden_act": "gelu",
			"position_embedding_type": "rope",
			"rope_theta": 160000,
			"pack_qkv": true
		}`))
		if err != nil {
			t.Fatalf("ParseEncoder(gte): %v", err)
		}
		if cfg.PosType != EncPosRoPE || cfg.RopeTheta != 160000 || cfg.RotaryDim != 64 ||
			cfg.MLPType != EncMLPGated || cfg.HiddenAct != ActGELU ||
			!cfg.PackQKV || !cfg.QKVProjBias || cfg.MLPFC1Bias || !cfg.MLPFC2Bias {
			t.Fatalf("unexpected gte cfg: %+v", cfg)
		}
	})

	rejects := []struct {
		name    string
		json    string
		wantSub string
	}{
		{
			name:    "nomic prenorm true",
			json:    `{"model_type":"nomic_bert","vocab_size":64,"n_embd":16,"n_layer":1,"n_head":2,"n_inner":32,"n_positions":64,"prenorm":true}`,
			wantSub: "prenorm",
		},
		{
			name:    "nomic causal true",
			json:    `{"model_type":"nomic_bert","vocab_size":64,"n_embd":16,"n_layer":1,"n_head":2,"n_inner":32,"n_positions":64,"causal":true}`,
			wantSub: "causal",
		},
		{
			name:    "nomic unsupported act",
			json:    `{"model_type":"nomic_bert","vocab_size":64,"n_embd":16,"n_layer":1,"n_head":2,"n_inner":32,"n_positions":64,"activation_function":"glu"}`,
			wantSub: "glu",
		},
		{
			name:    "nomic shared experts",
			json:    `{"model_type":"nomic_bert","vocab_size":64,"n_embd":16,"n_layer":1,"n_head":2,"n_inner":32,"n_positions":64,"num_shared_experts":1}`,
			wantSub: "num_shared_experts",
		},
		{
			name:    "gte rope_scaling",
			json:    `{"model_type":"gte","vocab_size":64,"hidden_size":16,"num_hidden_layers":1,"num_attention_heads":2,"intermediate_size":32,"max_position_embeddings":64,"rope_scaling":{"type":"ntk","factor":2}}`,
			wantSub: "rope_scaling",
		},
		{
			name:    "gte logn_attention_scale",
			json:    `{"model_type":"gte","vocab_size":64,"hidden_size":16,"num_hidden_layers":1,"num_attention_heads":2,"intermediate_size":32,"max_position_embeddings":64,"logn_attention_scale":true}`,
			wantSub: "logn_attention_scale",
		},
	}
	for _, tc := range rejects {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := ParseEncoder([]byte(tc.json))
			if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("got err=%v, want substring %q", err, tc.wantSub)
			}
		})
	}
}

func TestParseAndLoadModel2Vec(t *testing.T) {
	t.Parallel()

	t.Run("quantized potion-code config without model_type", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{
			"normalize": true,
			"embedding_dtype": "float32",
			"vocabulary_quantization": 61826
		}`), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "modules.json"), []byte(`[
			{"idx": 0, "name": "0", "path": ".", "type": "sentence_transformers.models.StaticEmbedding"},
			{"idx": 1, "name": "1", "path": "1_Normalize", "type": "sentence_transformers.models.Normalize"}
		]`), 0o644); err != nil {
			t.Fatal(err)
		}
		cfg, err := LoadModel2VecDir(dir)
		if err != nil {
			t.Fatalf("LoadModel2VecDir: %v", err)
		}
		if !cfg.Normalize || cfg.VocabQuantization != 61826 {
			t.Fatalf("unexpected model2vec cfg: %+v", cfg)
		}
	})

	t.Run("unquantized potion-retrieval config", func(t *testing.T) {
		t.Parallel()
		cfg, err := ParseModel2Vec([]byte(`{"model_type": "model2vec", "hidden_dim": 512, "normalize": true}`))
		if err != nil {
			t.Fatalf("ParseModel2Vec: %v", err)
		}
		if !cfg.Normalize || cfg.HiddenDim != 512 {
			t.Fatalf("unexpected cfg: %+v", cfg)
		}
	})

	t.Run("rejects wrong model_type", func(t *testing.T) {
		t.Parallel()
		if _, err := ParseModel2Vec([]byte(`{"model_type": "bert"}`)); err == nil {
			t.Fatal("expected error for model_type=bert")
		}
	})
}
