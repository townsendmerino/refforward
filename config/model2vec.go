// Model2Vec static-embedding checkpoint config.json / modules.json parsing.

package config

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
)

// Model2Vec holds the resolved configuration for a Model2Vec StaticModel
// checkpoint (e.g. potion-code-16M, potion-retrieval-32M).
type Model2Vec struct {
	ModelType         string
	Normalize         bool
	HiddenDim         int // 0 when omitted in config.json (resolved from embeddings tensor shape)
	VocabQuantization int // > 0 when vocabulary_quantization is set in config.json
}

type rawModel2VecConfig struct {
	ModelType         string `json:"model_type"`
	Normalize         *bool  `json:"normalize"`
	HiddenDim         int    `json:"hidden_dim"`
	VocabQuantization int    `json:"vocabulary_quantization"`
}

// ParseModel2Vec decodes and validates a Model2Vec config.json. Model2Vec
// checkpoints either set model_type="model2vec" (e.g. potion-retrieval-32M) or
// omit model_type altogether (e.g. potion-code-16M). Any other explicit
// model_type is rejected.
func ParseModel2Vec(data []byte) (Model2Vec, error) {
	var raw rawModel2VecConfig
	if err := json.Unmarshal(data, &raw); err != nil {
		return Model2Vec{}, fmt.Errorf("parse model2vec config JSON: %w", err)
	}
	if raw.ModelType != "" && raw.ModelType != "model2vec" {
		return Model2Vec{}, fmt.Errorf("unsupported model2vec model_type %q (expected \"model2vec\" or empty)", raw.ModelType)
	}
	if raw.HiddenDim < 0 {
		return Model2Vec{}, fmt.Errorf("hidden_dim must be non-negative, got %d", raw.HiddenDim)
	}
	if raw.VocabQuantization < 0 {
		return Model2Vec{}, fmt.Errorf("vocabulary_quantization must be non-negative, got %d", raw.VocabQuantization)
	}
	norm := false
	if raw.Normalize != nil {
		norm = *raw.Normalize
	}
	return Model2Vec{
		ModelType:         raw.ModelType,
		Normalize:         norm,
		HiddenDim:         raw.HiddenDim,
		VocabQuantization: raw.VocabQuantization,
	}, nil
}

// LoadModel2VecDir reads config.json and optional modules.json from dir.
func LoadModel2VecDir(dir string) (Model2Vec, error) {
	cfgPath := filepath.Join(dir, "config.json")
	raw, err := os.ReadFile(cfgPath)
	if err != nil {
		return Model2Vec{}, fmt.Errorf("read model2vec config %s: %w", cfgPath, err)
	}
	cfg, err := ParseModel2Vec(raw)
	if err != nil {
		return Model2Vec{}, fmt.Errorf("%s: %w", cfgPath, err)
	}

	modulesPath := filepath.Join(dir, "modules.json")
	rawMods, err := os.ReadFile(modulesPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return cfg, nil
		}
		return Model2Vec{}, fmt.Errorf("read %s: %w", modulesPath, err)
	}
	var mods []rawSTModule
	if err := json.Unmarshal(rawMods, &mods); err != nil {
		return Model2Vec{}, fmt.Errorf("parse %s: %w", modulesPath, err)
	}
	if len(mods) == 0 {
		return Model2Vec{}, fmt.Errorf("%s: empty modules list", modulesPath)
	}
	if mods[0].Type != "sentence_transformers.models.StaticEmbedding" {
		return Model2Vec{}, fmt.Errorf("%s: unsupported module[0] type %q (want sentence_transformers.models.StaticEmbedding)", modulesPath, mods[0].Type)
	}
	for i := 1; i < len(mods); i++ {
		switch mods[i].Type {
		case "sentence_transformers.models.Normalize":
			cfg.Normalize = true
		default:
			return Model2Vec{}, fmt.Errorf("%s: unsupported module %q", modulesPath, mods[i].Type)
		}
	}
	return cfg, nil
}
