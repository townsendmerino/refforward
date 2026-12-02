// Hugging Face config.json and sentence-transformers module/pooling parsing for
// BERT-style bidirectional encoders (bert, roberta, xlm-roberta).

package config

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
)

// PoolingMode identifies how a sentence-transformers encoder reduces per-token
// hidden states (or MLM logits for SPLADE) into a single representation.
type PoolingMode int

const (
	// PoolNone indicates no sentence-transformers pooling module is configured.
	PoolNone PoolingMode = iota
	// PoolMean averages last_hidden_state across all non-padded tokens.
	PoolMean
	// PoolCLS selects the first token's hidden state (index 0) directly.
	PoolCLS
	// PoolSpladeMax applies log(1 + ReLU(mlm_logits)) and max-pools over tokens.
	PoolSpladeMax
)

// String returns a human-readable name for m.
func (m PoolingMode) String() string {
	switch m {
	case PoolNone:
		return "none"
	case PoolMean:
		return "mean"
	case PoolCLS:
		return "cls"
	case PoolSpladeMax:
		return "splade_max"
	default:
		return fmt.Sprintf("PoolingMode(%d)", int(m))
	}
}

// Encoder holds the resolved hyperparameters for a bidirectional BERT-style
// encoder (bert, roberta, xlm-roberta) and any sentence-transformers pooling /
// normalization modules declared alongside config.json.
type Encoder struct {
	ModelType             string
	Architectures         []string
	VocabSize             int
	HiddenSize            int
	NumHiddenLayers       int
	NumAttentionHeads     int
	HeadDim               int
	IntermediateSize      int
	MaxPositionEmbeddings int
	TypeVocabSize         int
	LayerNormEps          float64
	HiddenAct             Activation
	PadTokenID            int
	// PositionOffset is 0 for bert (position IDs 0..L-1) and PadTokenID+1 for
	// roberta / xlm-roberta (where non-pad tokens start at pad_token_id+1).
	PositionOffset    int
	TieWordEmbeddings bool
	NumLabels         int
	Pooling           PoolingMode
	Normalize         bool
}

type rawEncoderConfig struct {
	ModelType             string            `json:"model_type"`
	Architectures         []string          `json:"architectures"`
	VocabSize             int               `json:"vocab_size"`
	HiddenSize            int               `json:"hidden_size"`
	NumHiddenLayers       int               `json:"num_hidden_layers"`
	NumAttentionHeads     int               `json:"num_attention_heads"`
	IntermediateSize      int               `json:"intermediate_size"`
	MaxPositionEmbeddings int               `json:"max_position_embeddings"`
	TypeVocabSize         *int              `json:"type_vocab_size"`
	LayerNormEps          *float64          `json:"layer_norm_eps"`
	HiddenAct             string            `json:"hidden_act"`
	PadTokenID            *int              `json:"pad_token_id"`
	PositionEmbeddingType string            `json:"position_embedding_type"`
	IsDecoder             *bool             `json:"is_decoder"`
	AddCrossAttention     *bool             `json:"add_cross_attention"`
	TieWordEmbeddings     *bool             `json:"tie_word_embeddings"`
	NumLabels             *int              `json:"num_labels"`
	ID2Label              map[string]string `json:"id2label"`
}

// LoadEncoderFile reads and parses a Hugging Face encoder config.json from disk.
func LoadEncoderFile(path string) (Encoder, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Encoder{}, fmt.Errorf("read encoder config %s: %w", path, err)
	}
	cfg, err := ParseEncoder(data)
	if err != nil {
		return Encoder{}, fmt.Errorf("%s: %w", path, err)
	}
	return cfg, nil
}

// LoadEncoderDir loads config.json from dir and, when modules.json is present,
// resolves the sentence-transformers pooling and normalization configuration
// (e.g. 1_Pooling/config.json, 2_Normalize, 1_SpladePooling).
func LoadEncoderDir(dir string) (Encoder, error) {
	cfg, err := LoadEncoderFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return Encoder{}, err
	}
	modulesPath := filepath.Join(dir, "modules.json")
	rawModules, err := os.ReadFile(modulesPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return cfg, nil
		}
		return Encoder{}, fmt.Errorf("read %s: %w", modulesPath, err)
	}
	pooling, normalize, err := parseModulesDir(dir, rawModules, cfg.HiddenSize)
	if err != nil {
		return Encoder{}, fmt.Errorf("%s: %w", modulesPath, err)
	}
	cfg.Pooling = pooling
	cfg.Normalize = normalize
	return cfg, nil
}

// ParseEncoder decodes and validates a Hugging Face config.json for supported
// BERT-style encoder families (bert, roberta, xlm-roberta).
func ParseEncoder(data []byte) (Encoder, error) {
	var raw rawEncoderConfig
	if err := json.Unmarshal(data, &raw); err != nil {
		return Encoder{}, fmt.Errorf("parse encoder config JSON: %w", err)
	}

	switch raw.ModelType {
	case "bert", "roberta", "xlm-roberta":
	default:
		return Encoder{}, fmt.Errorf("unsupported encoder model_type %q (supported: bert, roberta, xlm-roberta)", raw.ModelType)
	}

	if raw.IsDecoder != nil && *raw.IsDecoder {
		return Encoder{}, fmt.Errorf("is_decoder=true is not implemented for encoder %q", raw.ModelType)
	}
	if raw.AddCrossAttention != nil && *raw.AddCrossAttention {
		return Encoder{}, fmt.Errorf("add_cross_attention=true is not implemented for encoder %q", raw.ModelType)
	}
	if raw.PositionEmbeddingType != "" && raw.PositionEmbeddingType != "absolute" {
		return Encoder{}, fmt.Errorf("position_embedding_type=%q is not implemented (only absolute)", raw.PositionEmbeddingType)
	}
	if raw.HiddenAct != "" && raw.HiddenAct != "gelu" {
		return Encoder{}, fmt.Errorf("hidden_act=%q is not implemented for encoder %q (only gelu)", raw.HiddenAct, raw.ModelType)
	}

	if raw.VocabSize <= 0 {
		return Encoder{}, fmt.Errorf("vocab_size must be positive, got %d", raw.VocabSize)
	}
	if raw.HiddenSize <= 0 {
		return Encoder{}, fmt.Errorf("hidden_size must be positive, got %d", raw.HiddenSize)
	}
	if raw.NumHiddenLayers <= 0 {
		return Encoder{}, fmt.Errorf("num_hidden_layers must be positive, got %d", raw.NumHiddenLayers)
	}
	if raw.NumAttentionHeads <= 0 {
		return Encoder{}, fmt.Errorf("num_attention_heads must be positive, got %d", raw.NumAttentionHeads)
	}
	if raw.HiddenSize%raw.NumAttentionHeads != 0 {
		return Encoder{}, fmt.Errorf("hidden_size (%d) must be divisible by num_attention_heads (%d)", raw.HiddenSize, raw.NumAttentionHeads)
	}
	headDim := raw.HiddenSize / raw.NumAttentionHeads

	if raw.IntermediateSize <= 0 {
		return Encoder{}, fmt.Errorf("intermediate_size must be positive, got %d", raw.IntermediateSize)
	}
	if raw.MaxPositionEmbeddings <= 0 {
		return Encoder{}, fmt.Errorf("max_position_embeddings must be positive, got %d", raw.MaxPositionEmbeddings)
	}

	// HF's BertConfig, RobertaConfig, and XLMRobertaConfig all default
	// type_vocab_size to 2 and layer_norm_eps to 1e-12.
	typeVocabSize := 2
	if raw.TypeVocabSize != nil {
		typeVocabSize = *raw.TypeVocabSize
	}
	if typeVocabSize <= 0 {
		return Encoder{}, fmt.Errorf("type_vocab_size must be positive, got %d", typeVocabSize)
	}

	eps := 1e-12
	if raw.LayerNormEps != nil {
		eps = *raw.LayerNormEps
	}
	if math.IsNaN(eps) || math.IsInf(eps, 0) || eps <= 0 {
		return Encoder{}, fmt.Errorf("layer_norm_eps must be positive, got %g", eps)
	}

	// HF defaults: pad_token_id=0 for BERT; pad_token_id=1 for RoBERTa/XLM-R.
	// RoBERTa and XLM-R offset non-padding position IDs by pad_token_id + 1
	// (matching RobertaEmbeddings.create_position_ids_from_input_ids).
	padTokenID := 0
	if raw.ModelType == "roberta" || raw.ModelType == "xlm-roberta" {
		padTokenID = 1
	}
	if raw.PadTokenID != nil {
		padTokenID = *raw.PadTokenID
	}
	if padTokenID < 0 {
		return Encoder{}, fmt.Errorf("pad_token_id must be non-negative, got %d", padTokenID)
	}
	posOffset := 0
	if raw.ModelType == "roberta" || raw.ModelType == "xlm-roberta" {
		posOffset = padTokenID + 1
		if posOffset >= raw.MaxPositionEmbeddings {
			return Encoder{}, fmt.Errorf("position offset (%d) >= max_position_embeddings (%d)", posOffset, raw.MaxPositionEmbeddings)
		}
	}

	tieEmbed := true
	if raw.TieWordEmbeddings != nil {
		tieEmbed = *raw.TieWordEmbeddings
	}

	// HF PreTrainedConfig derives num_labels from len(id2label) when omitted,
	// falling back to 2.
	numLabels := 2
	if len(raw.ID2Label) > 0 {
		numLabels = len(raw.ID2Label)
	}
	if raw.NumLabels != nil {
		numLabels = *raw.NumLabels
	}
	if numLabels <= 0 {
		return Encoder{}, fmt.Errorf("num_labels must be positive, got %d", numLabels)
	}

	return Encoder{
		ModelType:             raw.ModelType,
		Architectures:         raw.Architectures,
		VocabSize:             raw.VocabSize,
		HiddenSize:            raw.HiddenSize,
		NumHiddenLayers:       raw.NumHiddenLayers,
		NumAttentionHeads:     raw.NumAttentionHeads,
		HeadDim:               headDim,
		IntermediateSize:      raw.IntermediateSize,
		MaxPositionEmbeddings: raw.MaxPositionEmbeddings,
		TypeVocabSize:         typeVocabSize,
		LayerNormEps:          eps,
		HiddenAct:             ActGELU,
		PadTokenID:            padTokenID,
		PositionOffset:        posOffset,
		TieWordEmbeddings:     tieEmbed,
		NumLabels:             numLabels,
	}, nil
}

type rawSTModule struct {
	Idx  int    `json:"idx"`
	Name string `json:"name"`
	Path string `json:"path"`
	Type string `json:"type"`
}

type rawPoolingConfig struct {
	WordEmbeddingDimension       int   `json:"word_embedding_dimension"`
	PoolingModeCLSToken          bool  `json:"pooling_mode_cls_token"`
	PoolingModeMeanTokens        bool  `json:"pooling_mode_mean_tokens"`
	PoolingModeMaxTokens         bool  `json:"pooling_mode_max_tokens"`
	PoolingModeMeanSqrtLenTokens bool  `json:"pooling_mode_mean_sqrt_len_tokens"`
	PoolingModeWeightedMean      bool  `json:"pooling_mode_weightedmean_tokens"`
	PoolingModeLastToken         bool  `json:"pooling_mode_lasttoken"`
	IncludePrompt                *bool `json:"include_prompt"`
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
	if raw.WordEmbeddingDimension > 0 && hiddenSize > 0 && raw.WordEmbeddingDimension != hiddenSize {
		return PoolNone, fmt.Errorf("pooling word_embedding_dimension (%d) != hidden_size (%d)", raw.WordEmbeddingDimension, hiddenSize)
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
		case "sentence_transformers.models.Pooling":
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

		case "sentence_transformers.models.Normalize":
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
