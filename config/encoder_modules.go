// Sentence-transformers modules.json and pooling config parsing for encoders.

package config

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
)

type rawSTModule struct {
	Idx  int    `json:"idx"`
	Name string `json:"name"`
	Path string `json:"path"`
	Type string `json:"type"`
}

type rawPoolingConfig struct {
	WordEmbeddingDimension       int    `json:"word_embedding_dimension"`
	EmbeddingDimension           int    `json:"embedding_dimension"`
	PoolingMode                  string `json:"pooling_mode"`
	PoolingModeCLSToken          bool   `json:"pooling_mode_cls_token"`
	PoolingModeMeanTokens        bool   `json:"pooling_mode_mean_tokens"`
	PoolingModeMaxTokens         bool   `json:"pooling_mode_max_tokens"`
	PoolingModeMeanSqrtLenTokens bool   `json:"pooling_mode_mean_sqrt_len_tokens"`
	PoolingModeWeightedMean      bool   `json:"pooling_mode_weightedmean_tokens"`
	PoolingModeLastToken         bool   `json:"pooling_mode_lasttoken"`
	IncludePrompt                *bool  `json:"include_prompt"`
}

type rawSpladePoolingConfig struct {
	PoolingStrategy    string `json:"pooling_strategy"`
	ActivationFunction string `json:"activation_function"`
}

// ParsePoolingConfig decodes and validates a sentence-transformers
// 1_Pooling/config.json file, rejecting unimplemented pooling modes by name.
func ParsePoolingConfig(data []byte, hiddenSize int) (PoolingMode, error) {
	var raw rawPoolingConfig
	if err := json.Unmarshal(data, &raw); err != nil {
		return PoolNone, fmt.Errorf("parse pooling config JSON: %w", err)
	}
	dim := raw.WordEmbeddingDimension
	if dim == 0 {
		dim = raw.EmbeddingDimension
	}
	if dim > 0 && hiddenSize > 0 && dim != hiddenSize {
		return PoolNone, fmt.Errorf("pooling word_embedding_dimension (%d) != hidden_size (%d)", dim, hiddenSize)
	}
	if raw.PoolingMode != "" {
		switch raw.PoolingMode {
		case "mean":
			raw.PoolingModeMeanTokens = true
		case "cls":
			raw.PoolingModeCLSToken = true
		default:
			return PoolNone, fmt.Errorf("pooling_mode=%q is not implemented (only mean and cls)", raw.PoolingMode)
		}
	}
	if raw.PoolingModeMaxTokens {
		return PoolNone, fmt.Errorf("pooling_mode_max_tokens=true is not implemented")
	}
	if raw.PoolingModeMeanSqrtLenTokens {
		return PoolNone, fmt.Errorf("pooling_mode_mean_sqrt_len_tokens=true is not implemented")
	}
	if raw.PoolingModeWeightedMean {
		return PoolNone, fmt.Errorf("pooling_mode_weightedmean_tokens=true is not implemented")
	}
	if raw.PoolingModeLastToken {
		return PoolNone, fmt.Errorf("pooling_mode_lasttoken=true is not implemented")
	}
	if raw.IncludePrompt != nil && !*raw.IncludePrompt {
		return PoolNone, fmt.Errorf("include_prompt=false is not implemented")
	}
	if raw.PoolingModeCLSToken && raw.PoolingModeMeanTokens {
		return PoolNone, fmt.Errorf("multiple pooling modes enabled simultaneously (cls and mean) is not implemented")
	}
	switch {
	case raw.PoolingModeMeanTokens:
		return PoolMean, nil
	case raw.PoolingModeCLSToken:
		return PoolCLS, nil
	default:
		return PoolNone, fmt.Errorf("no supported pooling mode enabled in pooling config")
	}
}

func parseModulesDir(dir string, data []byte, hiddenSize int) (PoolingMode, bool, error) {
	var mods []rawSTModule
	if err := json.Unmarshal(data, &mods); err != nil {
		return PoolNone, false, fmt.Errorf("parse modules.json: %w", err)
	}
	if len(mods) == 0 {
		return PoolNone, false, fmt.Errorf("modules.json is empty")
	}

	switch mods[0].Type {
	case "sentence_transformers.models.Transformer",
		"sentence_transformers.base.modules.transformer.Transformer",
		"sentence_transformers.sparse_encoder.models.MLMTransformer":
		if mods[0].Path != "" && mods[0].Path != "." {
			return PoolNone, false, fmt.Errorf("transformer module path=%q is not implemented (expected root)", mods[0].Path)
		}
	default:
		return PoolNone, false, fmt.Errorf("unsupported sentence-transformers module[0] type %q", mods[0].Type)
	}

	pooling := PoolNone
	normalize := false
	for i := 1; i < len(mods); i++ {
		m := mods[i]
		switch m.Type {
		case "sentence_transformers.models.Pooling",
			"sentence_transformers.sentence_transformer.modules.pooling.Pooling":
			if pooling != PoolNone {
				return PoolNone, false, fmt.Errorf("duplicate pooling module %q", m.Type)
			}
			if m.Path == "" {
				return PoolNone, false, fmt.Errorf("pooling module missing path")
			}
			cfgPath := filepath.Join(dir, m.Path, "config.json")
			raw, err := os.ReadFile(cfgPath)
			if err != nil {
				return PoolNone, false, fmt.Errorf("read pooling config %s: %w", cfgPath, err)
			}
			mode, err := ParsePoolingConfig(raw, hiddenSize)
			if err != nil {
				return PoolNone, false, fmt.Errorf("%s: %w", cfgPath, err)
			}
			pooling = mode

		case "sentence_transformers.models.Normalize",
			"sentence_transformers.base.modules.normalize.Normalize":
			if pooling == PoolNone {
				return PoolNone, false, fmt.Errorf("sentence-transformers Normalize module before Pooling is not implemented")
			}
			if pooling == PoolSpladeMax {
				return PoolNone, false, fmt.Errorf("sentence-transformers Normalize module after SpladePooling is not implemented")
			}
			normalize = true

		case "sentence_transformers.sparse_encoder.models.SpladePooling":
			if pooling != PoolNone {
				return PoolNone, false, fmt.Errorf("duplicate pooling module %q", m.Type)
			}
			// Some SPLADE checkpoints (e.g. splade-cocondenser-ensembledistil) list
			// 1_SpladePooling in modules.json without shipping a subdir config.json;
			// when present, validate strategy and activation.
			if m.Path != "" {
				cfgPath := filepath.Join(dir, m.Path, "config.json")
				raw, err := os.ReadFile(cfgPath)
				if err == nil {
					var sc rawSpladePoolingConfig
					if err := json.Unmarshal(raw, &sc); err != nil {
						return PoolNone, false, fmt.Errorf("parse %s: %w", cfgPath, err)
					}
					if sc.PoolingStrategy != "" && sc.PoolingStrategy != "max" {
						return PoolNone, false, fmt.Errorf("SpladePooling pooling_strategy=%q is not implemented (only max)", sc.PoolingStrategy)
					}
					if sc.ActivationFunction != "" && sc.ActivationFunction != "relu" {
						return PoolNone, false, fmt.Errorf("SpladePooling activation_function=%q is not implemented (only relu)", sc.ActivationFunction)
					}
				} else if !errors.Is(err, os.ErrNotExist) {
					return PoolNone, false, fmt.Errorf("read %s: %w", cfgPath, err)
				}
			}
			pooling = PoolSpladeMax

		default:
			return PoolNone, false, fmt.Errorf("unsupported sentence-transformers module %q", m.Type)
		}
	}
	return pooling, normalize, nil
}
