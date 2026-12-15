// Config resolution and validation for C6 Gemma causal decoder families:
// gemma (Gemma 1), gemma2 (Gemma 2), gemma3 / gemma3_text (Gemma 3),
// and gemma4 / gemma4_text (Gemma 4 dense, MoE, K=V, and E-model PLE/KV-sharing).

package config

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
)

// optNullableFloat distinguishes an omitted JSON key (Set=false) from an
// explicit JSON null (Set=true, Val=nil) or numeric value (Set=true, Val!=nil).
// Gemma 2 defaults attn_logit_softcapping=50.0 and final_logit_softcapping=30.0
// when omitted, while explicit null disables softcapping.
type optNullableFloat struct {
	Set bool
	Val *float64
}

func (o *optNullableFloat) UnmarshalJSON(data []byte) error {
	o.Set = true
	trimmed := bytes.TrimSpace(data)
	if bytes.Equal(trimmed, []byte("null")) {
		o.Val = nil
		return nil
	}
	var v float64
	if err := json.Unmarshal(trimmed, &v); err != nil {
		return err
	}
	o.Val = &v
	return nil
}

type rawPerLayerOverride struct {
	HeadDim          *int `json:"head_dim"`
	NumKeyValueHeads *int `json:"num_key_value_heads"`
}

func isGemmaModelType(modelType string) bool {
	switch modelType {
	case "gemma", "gemma2", "gemma3", "gemma4":
		return true
	default:
		return false
	}
}

// gemmaResolved holds Gemma-specific hyperparameters resolved by resolveGemmaFields.
type gemmaResolved struct {
	attnScale               float64 // 0 means fall back to standard 1/sqrt(headDim)
	attnLogitSoftcap        float64
	finalLogitSoftcap       float64
	vNorm                   bool
	hasLayerScalar          bool
	parallelMoEDense        bool
	hiddenSizePerLayerInput int
	vocabSizePerLayerInput  int
	bidirectionalVision     bool
}

// resolveGemmaFields validates Gemma-family config fields, rejecting Gemma-only
// options on non-Gemma families and unimplemented options on Gemma families by name.
func resolveGemmaFields(raw *rawLlamaConfig) (gemmaResolved, error) {
	if !isGemmaModelType(raw.ModelType) {
		return gemmaResolved{}, rejectGemmaOnlyFields(raw)
	}

	var out gemmaResolved

	bidirVision, err := validateGemmaBidirectional(raw)
	if err != nil {
		return gemmaResolved{}, err
	}
	out.bidirectionalVision = bidirVision

	// query_pre_attn_scalar: Gemma 2 and Gemma 3 only (default 256).
	switch raw.ModelType {
	case "gemma2", "gemma3":
		scalar := 256.0
		if raw.QueryPreAttnScalar != nil {
			scalar = *raw.QueryPreAttnScalar
		}
		if math.IsNaN(scalar) || math.IsInf(scalar, 0) || scalar <= 0 {
			return gemmaResolved{}, fmt.Errorf("query_pre_attn_scalar must be positive and finite, got %g", scalar)
		}
		out.attnScale = 1.0 / math.Sqrt(scalar)
	default:
		if raw.QueryPreAttnScalar != nil {
			return gemmaResolved{}, fmt.Errorf("query_pre_attn_scalar is only implemented for gemma2 and gemma3, not %q", raw.ModelType)
		}
		if raw.ModelType == "gemma4" {
			// Gemma4TextAttention normalizes Q, K, and V per head and uses scaling = 1.0.
			out.attnScale = 1.0
		}
	}

	// Softcaps: Gemma 2 defaults attn=50.0, final=30.0 (explicit null disables);
	// Gemma 3 supports final_logit_softcapping (default disabled) and ignores
	// attn_logit_softcapping in HF eager attention; Gemma 4 supports final_logit_softcapping.
	if err := resolveGemmaSoftcaps(raw, &out); err != nil {
		return gemmaResolved{}, err
	}

	// Reject fields that belong only to Gemma 3 / Gemma 4 on earlier Gemma versions.
	if raw.ModelType != "gemma3" && raw.SlidingWindowPatternLegacy != nil {
		return gemmaResolved{}, fmt.Errorf("_sliding_window_pattern is only used by gemma3, not %q", raw.ModelType)
	}
	if raw.ModelType != "gemma3" && raw.ModelType != "gemma4" && raw.RopeLocalBaseFreq != nil {
		return gemmaResolved{}, fmt.Errorf("rope_local_base_freq is only implemented for gemma3 and gemma4, not %q", raw.ModelType)
	}
	if raw.ModelType != "gemma4" {
		if err := rejectGemma4OnlyFields(raw); err != nil {
			return gemmaResolved{}, err
		}
		return out, nil
	}

	// Gemma 4 specific fields.
	out.vNorm = true
	out.hasLayerScalar = true
	out.parallelMoEDense = raw.EnableMoEBlock != nil && *raw.EnableMoEBlock

	// Gemma4TextConfig defaults hidden_size_per_layer_input=256 and
	// vocab_size_per_layer_input=262144; PLE-free checkpoints set it to 0.
	pleDim := optInt(raw.HiddenSizePerLayerInput, 256)
	if pleDim < 0 {
		return gemmaResolved{}, fmt.Errorf("hidden_size_per_layer_input must be non-negative, got %d", pleDim)
	}
	if pleDim > 0 {
		pleVocab := optInt(raw.VocabSizePerLayerInput, 262144)
		if pleVocab <= 0 {
			return gemmaResolved{}, fmt.Errorf("vocab_size_per_layer_input must be positive when hidden_size_per_layer_input=%d, got %d", pleDim, pleVocab)
		}
		out.hiddenSizePerLayerInput = pleDim
		out.vocabSizePerLayerInput = pleVocab
	}

	return out, nil
}

func resolveGemmaSoftcaps(raw *rawLlamaConfig, out *gemmaResolved) error {
	switch raw.ModelType {
	case "gemma":
		if raw.AttnLogitSoftcapping.Set && raw.AttnLogitSoftcapping.Val != nil {
			return fmt.Errorf("attn_logit_softcapping is not implemented for gemma")
		}
		if raw.FinalLogitSoftcapping.Set && raw.FinalLogitSoftcapping.Val != nil {
			return fmt.Errorf("final_logit_softcapping is not implemented for gemma")
		}
	case "gemma2":
		if !raw.AttnLogitSoftcapping.Set {
			out.attnLogitSoftcap = 50.0
		} else if raw.AttnLogitSoftcapping.Val != nil {
			out.attnLogitSoftcap = *raw.AttnLogitSoftcapping.Val
			if math.IsNaN(out.attnLogitSoftcap) || math.IsInf(out.attnLogitSoftcap, 0) || out.attnLogitSoftcap <= 0 {
				return fmt.Errorf("attn_logit_softcapping must be positive and finite, got %g", out.attnLogitSoftcap)
			}
		}
		if !raw.FinalLogitSoftcapping.Set {
			out.finalLogitSoftcap = 30.0
		} else if raw.FinalLogitSoftcapping.Val != nil {
			out.finalLogitSoftcap = *raw.FinalLogitSoftcapping.Val
			if math.IsNaN(out.finalLogitSoftcap) || math.IsInf(out.finalLogitSoftcap, 0) || out.finalLogitSoftcap <= 0 {
				return fmt.Errorf("final_logit_softcapping must be positive and finite, got %g", out.finalLogitSoftcap)
			}
		}
	case "gemma3":
		if raw.AttnLogitSoftcapping.Set && raw.AttnLogitSoftcapping.Val != nil {
			return fmt.Errorf("attn_logit_softcapping=%g is not implemented for gemma3", *raw.AttnLogitSoftcapping.Val)
		}
		if raw.FinalLogitSoftcapping.Set && raw.FinalLogitSoftcapping.Val != nil {
			out.finalLogitSoftcap = *raw.FinalLogitSoftcapping.Val
			if math.IsNaN(out.finalLogitSoftcap) || math.IsInf(out.finalLogitSoftcap, 0) || out.finalLogitSoftcap <= 0 {
				return fmt.Errorf("final_logit_softcapping must be positive and finite, got %g", out.finalLogitSoftcap)
			}
		}
	case "gemma4":
		if raw.AttnLogitSoftcapping.Set && raw.AttnLogitSoftcapping.Val != nil {
			return fmt.Errorf("attn_logit_softcapping is not implemented for gemma4")
		}
		if raw.FinalLogitSoftcapping.Set && raw.FinalLogitSoftcapping.Val != nil {
			out.finalLogitSoftcap = *raw.FinalLogitSoftcapping.Val
			if math.IsNaN(out.finalLogitSoftcap) || math.IsInf(out.finalLogitSoftcap, 0) || out.finalLogitSoftcap <= 0 {
				return fmt.Errorf("final_logit_softcapping must be positive and finite, got %g", out.finalLogitSoftcap)
			}
		}
	}
	return nil
}

func validateGemmaBidirectional(raw *rawLlamaConfig) (bool, error) {
	if !hasJSONValue(raw.UseBidirectionalAttention) {
		return raw.ModelType == "gemma3", nil
	}
	trimmed := bytes.TrimSpace(raw.UseBidirectionalAttention)
	if raw.ModelType == "gemma4" {
		var s string
		if err := json.Unmarshal(trimmed, &s); err == nil {
			switch s {
			case "":
				return false, nil
			case "vision":
				// Text-only forward with use_bidirectional_attention="vision" uses
				// standard causal masking; spliced image spans attend bidirectionally.
				return true, nil
			case "all":
				return false, fmt.Errorf("use_bidirectional_attention=%q is not implemented for causal gemma4 decoder", s)
			default:
				return false, fmt.Errorf("use_bidirectional_attention=%q is not implemented for gemma4", s)
			}
		}
		return false, fmt.Errorf("use_bidirectional_attention=%s is not valid for gemma4", string(trimmed))
	}
	var b bool
	if err := json.Unmarshal(trimmed, &b); err == nil {
		if b {
			return false, fmt.Errorf("use_bidirectional_attention=true is not implemented for %s", raw.ModelType)
		}
		return raw.ModelType == "gemma3", nil
	}
	return false, fmt.Errorf("use_bidirectional_attention=%s is not valid for %s", string(trimmed), raw.ModelType)
}

func rejectGemma4OnlyFields(raw *rawLlamaConfig) error {
	switch {
	case raw.AttentionKEqV != nil:
		return fmt.Errorf("attention_k_eq_v is only implemented for gemma4, not %q", raw.ModelType)
	case raw.GlobalHeadDim != nil:
		return fmt.Errorf("global_head_dim is only implemented for gemma4, not %q", raw.ModelType)
	case raw.NumGlobalKeyValueHeads != nil:
		return fmt.Errorf("num_global_key_value_heads is only implemented for gemma4, not %q", raw.ModelType)
	case raw.NumKVSharedLayers != nil:
		return fmt.Errorf("num_kv_shared_layers is only implemented for gemma4, not %q", raw.ModelType)
	case raw.UseDoubleWideMLP != nil:
		return fmt.Errorf("use_double_wide_mlp is only implemented for gemma4, not %q", raw.ModelType)
	case raw.HiddenSizePerLayerInput != nil:
		return fmt.Errorf("hidden_size_per_layer_input is only implemented for gemma4, not %q", raw.ModelType)
	case raw.VocabSizePerLayerInput != nil:
		return fmt.Errorf("vocab_size_per_layer_input is only implemented for gemma4, not %q", raw.ModelType)
	case raw.EnableMoEBlock != nil:
		return fmt.Errorf("enable_moe_block is only implemented for gemma4, not %q", raw.ModelType)
	case raw.TopKExperts != nil:
		return fmt.Errorf("top_k_experts is only implemented for gemma4, not %q", raw.ModelType)
	case len(raw.PerLayerConfig) > 0:
		return fmt.Errorf("per_layer_config is only implemented for gemma4, not %q", raw.ModelType)
	default:
		return nil
	}
}

func rejectGemmaOnlyFields(raw *rawLlamaConfig) error {
	switch {
	case raw.HiddenActivation != "" && raw.ModelType != "muse_glimmer":
		return fmt.Errorf("hidden_activation is only implemented for gemma families, not %q", raw.ModelType)
	case raw.QueryPreAttnScalar != nil:
		return fmt.Errorf("query_pre_attn_scalar is only implemented for gemma2 and gemma3, not %q", raw.ModelType)
	case raw.AttnLogitSoftcapping.Set && raw.AttnLogitSoftcapping.Val != nil:
		return fmt.Errorf("attn_logit_softcapping is only implemented for gemma2, not %q", raw.ModelType)
	case raw.FinalLogitSoftcapping.Set && raw.FinalLogitSoftcapping.Val != nil && raw.ModelType != "muse_glimmer":
		return fmt.Errorf("final_logit_softcapping is only implemented for gemma2/gemma3/gemma4, not %q", raw.ModelType)
	case hasJSONValue(raw.UseBidirectionalAttention):
		return fmt.Errorf("use_bidirectional_attention is only implemented for gemma families, not %q", raw.ModelType)
	case raw.SlidingWindowPatternLegacy != nil:
		return fmt.Errorf("_sliding_window_pattern is only implemented for gemma3, not %q", raw.ModelType)
	case raw.RopeLocalBaseFreq != nil:
		return fmt.Errorf("rope_local_base_freq is only implemented for gemma3 and gemma4, not %q", raw.ModelType)
	default:
		return rejectGemma4OnlyFields(raw)
	}
}
