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
