// Multimodal wrapper config unwrapping and M-RoPE parameter resolution for
// text decoders inside vision-language checkpoints (glm_ocr, qwen2_5_vl, qwen3_vl).

package config

import (
	"bytes"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
)

type rawWrapperConfig struct {
	ModelType         string          `json:"model_type"`
	TieWordEmbeddings *bool           `json:"tie_word_embeddings"`
	TextConfig        json.RawMessage `json:"text_config"`
	ThinkerConfig     json.RawMessage `json:"thinker_config"`
}

// gemma3TextDefaults returns the HF Gemma3TextConfig dimension defaults so
// VL checkpoints whose text_config omits default-valued fields (e.g.
// vocab_size, head counts, head_dim) match HF's Gemma3TextConfig(**text_config).
func gemma3TextDefaults() rawLlamaConfig {
	kvHeads := 4
	return rawLlamaConfig{
		VocabSize:             262208,
		HiddenSize:            2304,
		IntermediateSize:      9216,
		NumHiddenLayers:       26,
		NumAttentionHeads:     8,
		NumKeyValueHeads:      optNullableInt{Set: true, Val: &kvHeads},
		HeadDim:               256,
		MaxPositionEmbeddings: 131072,
	}
}

// parseRawConfig decodes data into a rawLlamaConfig. For multimodal wrapper
// configs (glm_ocr, qwen2_5_vl, qwen3_vl, mistral3, gemma3, gemma4, ...), it
// unwraps text_config and ignores vision_config so the text decoder can be
// loaded directly; standalone *_text configs are normalized to their parent
// family name.
func parseRawConfig(data []byte) (rawLlamaConfig, error) {
	var wrap rawWrapperConfig
	if err := json.Unmarshal(data, &wrap); err != nil {
		return rawLlamaConfig{}, fmt.Errorf("parse config JSON: %w", err)
	}

	switch wrap.ModelType {
	case "glm_ocr", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe", "sensenova_loop", "llama4", "gemma3", "gemma4", "muse_glimmer":
		trimmed := bytes.TrimSpace(wrap.TextConfig)
		if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
			// Qwen2.5-VL Hub configs may be saved as flat dicts without text_config.
			if wrap.ModelType == "qwen2_5_vl" {
				var raw rawLlamaConfig
				if err := json.Unmarshal(data, &raw); err != nil {
					return rawLlamaConfig{}, fmt.Errorf("parse config JSON: %w", err)
				}
				return raw, nil
			}
			return rawLlamaConfig{}, fmt.Errorf("%s config requires text_config", wrap.ModelType)
		}

		var raw rawLlamaConfig
		if wrap.ModelType == "gemma3" {
			raw = gemma3TextDefaults()
		}
		if err := json.Unmarshal(trimmed, &raw); err != nil {
			return rawLlamaConfig{}, fmt.Errorf("parse %s text_config: %w", wrap.ModelType, err)
		}
		wantInner := wrap.ModelType + "_text"
		if wrap.ModelType == "sensenova_loop" {
			wantInner = "qwen3_5_text"
		}
		if raw.ModelType != "" && raw.ModelType != wantInner {
			return rawLlamaConfig{}, fmt.Errorf("%s text_config.model_type = %q, want %q", wrap.ModelType, raw.ModelType, wantInner)
		}
		raw.ModelType = wrap.ModelType

		// Merge wrapper and inner tie_word_embeddings matching HF's config classes:
		// glm_ocr and qwen2_5_vl forward an inner true value when the wrapper leaves
		// it false/unset; qwen3_vl and llama4 use the wrapper value when explicitly set.
		if wrap.ModelType == "qwen3_vl" || wrap.ModelType == "qwen3_vl_moe" || wrap.ModelType == "qwen3_5" || wrap.ModelType == "qwen3_5_moe" || wrap.ModelType == "sensenova_loop" || wrap.ModelType == "llama4" || wrap.ModelType == "gemma3" || wrap.ModelType == "gemma4" || wrap.ModelType == "muse_glimmer" {
			if wrap.TieWordEmbeddings != nil {
				raw.TieWordEmbeddings = wrap.TieWordEmbeddings
			}
		} else {
			tied := (wrap.TieWordEmbeddings != nil && *wrap.TieWordEmbeddings) ||
				(raw.TieWordEmbeddings != nil && *raw.TieWordEmbeddings)
			raw.TieWordEmbeddings = &tied
		}
		return raw, nil

	case "qwen3_asr", "qwen3_asr_thinker":
		tcRaw := bytes.TrimSpace(wrap.TextConfig)
		tie := wrap.TieWordEmbeddings
		if len(tcRaw) == 0 || bytes.Equal(tcRaw, []byte("null")) {
			tkRaw := bytes.TrimSpace(wrap.ThinkerConfig)
			if len(tkRaw) == 0 || bytes.Equal(tkRaw, []byte("null")) {
				return rawLlamaConfig{}, fmt.Errorf("%s config requires text_config or thinker_config.text_config", wrap.ModelType)
			}
			var tk rawWrapperConfig
			if err := json.Unmarshal(tkRaw, &tk); err != nil {
				return rawLlamaConfig{}, fmt.Errorf("parse %s thinker_config: %w", wrap.ModelType, err)
			}
			tcRaw = bytes.TrimSpace(tk.TextConfig)
			if tie == nil {
				tie = tk.TieWordEmbeddings
			}
		}
		if len(tcRaw) == 0 || bytes.Equal(tcRaw, []byte("null")) {
			return rawLlamaConfig{}, fmt.Errorf("%s config requires text_config", wrap.ModelType)
		}
		var raw rawLlamaConfig
		if err := json.Unmarshal(tcRaw, &raw); err != nil {
			return rawLlamaConfig{}, fmt.Errorf("parse %s text_config: %w", wrap.ModelType, err)
		}
		if raw.ModelType != "" && raw.ModelType != "qwen3" && raw.ModelType != "qwen3_asr_text" {
			return rawLlamaConfig{}, fmt.Errorf("%s text_config.model_type = %q, want \"qwen3\"", wrap.ModelType, raw.ModelType)
		}
		raw.ModelType = "qwen3_asr"
		if tie != nil {
			raw.TieWordEmbeddings = tie
		}
		return raw, nil

	case "voxtral":
		trimmed := bytes.TrimSpace(wrap.TextConfig)
		if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
			return rawLlamaConfig{}, fmt.Errorf("voxtral config requires text_config")
		}
		var raw rawLlamaConfig
		if wrap.ModelType == "gemma3" {
			raw = gemma3TextDefaults()
		}
		if err := json.Unmarshal(trimmed, &raw); err != nil {
			return rawLlamaConfig{}, fmt.Errorf("parse voxtral text_config: %w", err)
		}
		if raw.ModelType != "" && raw.ModelType != "llama" {
			return rawLlamaConfig{}, fmt.Errorf("voxtral text_config.model_type = %q, want \"llama\"", raw.ModelType)
		}
		raw.ModelType = "voxtral"
		if wrap.TieWordEmbeddings != nil {
			raw.TieWordEmbeddings = wrap.TieWordEmbeddings
		}
		return raw, nil

	case "mistral3":
		trimmed := bytes.TrimSpace(wrap.TextConfig)
		if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
			return rawLlamaConfig{}, fmt.Errorf("mistral3 config requires text_config")
		}
		var raw rawLlamaConfig
		if err := json.Unmarshal(trimmed, &raw); err != nil {
			return rawLlamaConfig{}, fmt.Errorf("parse mistral3 text_config: %w", err)
		}
		if raw.ModelType == "" {
			raw.ModelType = "mistral"
		}
		if raw.ModelType != "ministral3" && raw.ModelType != "mistral" {
			return rawLlamaConfig{}, fmt.Errorf("mistral3 text_config.model_type = %q, want \"ministral3\" or \"mistral\"", raw.ModelType)
		}
		if wrap.TieWordEmbeddings != nil {
			raw.TieWordEmbeddings = wrap.TieWordEmbeddings
		}
		return raw, nil

	case "glm_ocr_text", "qwen2_5_vl_text", "qwen3_vl_text", "qwen3_vl_moe_text", "qwen3_5_text", "qwen3_5_moe_text", "llama4_text", "gemma3_text", "gemma4_text", "muse_glimmer_text":
		var raw rawLlamaConfig
		if wrap.ModelType == "gemma3_text" {
			raw = gemma3TextDefaults()
		}
		if err := json.Unmarshal(data, &raw); err != nil {
			return rawLlamaConfig{}, fmt.Errorf("parse config JSON: %w", err)
		}
		raw.ModelType = strings.TrimSuffix(raw.ModelType, "_text")
		return raw, nil

	case "qwen4_moe_text":
		// Qwen4MoeTextConfig resolves in qwen4.go from the config bytes; only the
		// family name is needed here.
		return rawLlamaConfig{ModelType: "qwen4_moe"}, nil

	case "qwen4_moe":
		return rawLlamaConfig{}, fmt.Errorf("the qwen4_moe multimodal wrapper config is not implemented (only its text decoder, model_type \"qwen4_moe_text\")")

	case "inkling2_loop", "inkling2_loop_text":
		// Inkling2LoopConfig / Inkling2LoopTextConfig resolve in inkling2_loop.go
		// from the raw config bytes; only the family name is needed here.
		return rawLlamaConfig{ModelType: "inkling2_loop"}, nil

	default:
		var raw rawLlamaConfig
		if err := json.Unmarshal(data, &raw); err != nil {
			return rawLlamaConfig{}, fmt.Errorf("parse config JSON: %w", err)
		}
		return raw, nil
	}
}

// mropeLayoutFor returns the fixed M-RoPE layout for multimodal decoder families,
// or MRoPENone for 1D-RoPE families.
func mropeLayoutFor(modelType string) MRoPELayout {
	switch modelType {
	case "qwen2_5_vl":
		return MRoPEChunked
	case "qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe", "sensenova_loop", "qwen3_asr":
		return MRoPEInterleaved
	case "glm_ocr":
		return MRoPEPairwise
	default:
		return MRoPENone
	}
}

// resolveMRoPE validates and resolves M-RoPE section sizes and layout for a RoPE
// block, rejecting M-RoPE fields on 1D-RoPE families and mismatched flags on
// M-RoPE families.
func resolveMRoPE(modelType, primaryField string, primary, legacy *rawRopeCfg, rotaryDim int) (MRoPELayout, [3]int, error) {
	layout := mropeLayoutFor(modelType)

	var pSec, lSec []int
	if primary != nil {
		pSec = primary.MRoPESection
	}
	if legacy != nil {
		lSec = legacy.MRoPESection
	}

	var pInter, lInter *bool
	if primary != nil {
		pInter = primary.MRoPEInterleaved
	}
	if legacy != nil {
		lInter = legacy.MRoPEInterleaved
	}

	if layout == MRoPENone {
		if len(pSec) > 0 {
			return MRoPENone, [3]int{}, fmt.Errorf("%s.mrope_section is not implemented for %q", primaryField, modelType)
		}
		if len(lSec) > 0 {
			return MRoPENone, [3]int{}, fmt.Errorf("rope_scaling.mrope_section is not implemented for %q", modelType)
		}
		if pInter != nil {
			return MRoPENone, [3]int{}, fmt.Errorf("%s.mrope_interleaved is not implemented for %q", primaryField, modelType)
		}
		if lInter != nil {
			return MRoPENone, [3]int{}, fmt.Errorf("rope_scaling.mrope_interleaved is not implemented for %q", modelType)
		}
		return MRoPENone, [3]int{}, nil
	}

	if pInter != nil && lInter != nil && *pInter != *lInter {
		return MRoPENone, [3]int{}, fmt.Errorf("conflicting mrope_interleaved (%v vs %v)", *pInter, *lInter)
	}
	inter := pInter
	if inter == nil {
		inter = lInter
	}
	if inter != nil {
		if layout == MRoPEInterleaved && !*inter {
			return MRoPENone, [3]int{}, fmt.Errorf("mrope_interleaved=false is not implemented for %q", modelType)
		}
		if layout != MRoPEInterleaved && *inter {
			return MRoPENone, [3]int{}, fmt.Errorf("mrope_interleaved=true is not implemented for %q", modelType)
		}
	}

	if len(pSec) > 0 && len(lSec) > 0 && !slices.Equal(pSec, lSec) {
		return MRoPENone, [3]int{}, fmt.Errorf("conflicting mrope_section (%v vs %v)", pSec, lSec)
	}
	sec := pSec
	if len(sec) == 0 {
		sec = lSec
	}
	if len(sec) == 0 {
		switch modelType {
		case "qwen3_vl", "qwen3_vl_moe":
			sec = []int{24, 20, 20}
		case "qwen3_5", "qwen3_5_moe", "sensenova_loop":
			sec = []int{11, 11, 10}
		case "glm_ocr":
			sec = []int{8, 12, 12}
		case "qwen3_asr":
			return MRoPENone, [3]int{}, nil
		default:
			return MRoPENone, [3]int{}, fmt.Errorf("%s requires mrope_section for %q", primaryField, modelType)
		}
	}
	if len(sec) != 3 {
		return MRoPENone, [3]int{}, fmt.Errorf("mrope_section must have 3 entries (T, H, W), got %v", sec)
	}
	half := rotaryDim / 2
	sum := 0
	for i, n := range sec {
		if n < 0 {
			return MRoPENone, [3]int{}, fmt.Errorf("mrope_section[%d] must be non-negative, got %d", i, n)
		}
		sum += n
	}
	// Qwen3.5's apply_interleaved_mrope slices [offset : 3*sec[dim] : 3] on a
	// length-half frequency tensor without requiring sum(mrope_section) == half
	// (e.g. tiny partial-RoPE configs keep [11, 11, 10] or [3, 3, 2]).
	if sum != half && modelType != "qwen3_5" && modelType != "qwen3_5_moe" && modelType != "sensenova_loop" {
		return MRoPENone, [3]int{}, fmt.Errorf("mrope_section %v sums to %d, want rotary_dim/2 = %d", sec, sum, half)
	}
	return layout, [3]int{sec[0], sec[1], sec[2]}, nil
}
