// Config resolution and validation for C5 classic LayerNorm / parallel-block
// decoder families: cohere, cohere2, and gpt2.

package config

import (
	"bytes"
	"fmt"
	"math"
)

// resolveC5Fields validates family-specific fields for cohere, cohere2, and gpt2
// and normalizes GPT-2's n_embd / n_layer / n_head / n_positions / n_inner
// aliases onto raw's standard dimension fields. Non-C5 families reject any
// C5-only option by name.
func resolveC5Fields(raw *rawLlamaConfig) (logitScale float64, err error) {
	if raw.ModelType != "gpt2" && raw.ModelType != "gpt_bigcode" {
		if err := rejectGPT2OnlyFields(raw); err != nil {
			return 0, err
		}
	}
	switch raw.ModelType {
	case "cohere":
		if raw.UseQKNorm != nil && *raw.UseQKNorm {
			return 0, fmt.Errorf("use_qk_norm=true is not implemented for cohere")
		}
	case "glm4_moe", "llama4":
		// Supported and resolved in Parse.
	case "hunyuan_v1_dense", "hunyuan_v1_moe":
		// The released configs set use_qk_norm true; the reference's modeling code never reads the key and always
		// applies the per-head norm after RoPE.
		if raw.UseQKNorm != nil && !*raw.UseQKNorm {
			return 0, fmt.Errorf("use_qk_norm=false is not implemented for %q", raw.ModelType)
		}
	default:
		if raw.UseQKNorm != nil {
			return 0, fmt.Errorf("use_qk_norm is not implemented for %q", raw.ModelType)
		}
	}

	if raw.ModelType != "cohere2" && raw.ModelType != "gemma3" && raw.ModelType != "exaone4" && (raw.SlidingWindowPattern.Val != nil || raw.SlidingWindowPattern.Str != nil) {
		return 0, fmt.Errorf("sliding_window_pattern is only implemented for cohere2, gemma3, and exaone4, not %q", raw.ModelType)
	}

	if raw.ModelType == "cohere2" && raw.PositionEmbeddingType != nil {
		if *raw.PositionEmbeddingType != "" && *raw.PositionEmbeddingType != "rope_gptj" {
			return 0, fmt.Errorf("position_embedding_type=%q is not implemented for cohere2 (only null or rope_gptj)", *raw.PositionEmbeddingType)
		}
	}

	if raw.ModelType != "cohere" && raw.ModelType != "cohere2" {
		if raw.LogitScale != nil {
			return 0, fmt.Errorf("logit_scale is only implemented for cohere and cohere2, not %q", raw.ModelType)
		}
		if raw.LayerNormEps != nil && raw.ModelType != "stablelm" {
			return 0, fmt.Errorf("layer_norm_eps is only implemented for cohere, cohere2, and stablelm, not %q", raw.ModelType)
		}
		logitScale = 1.0
	} else {
		// HF's CohereConfig and Cohere2Config default logit_scale to 0.0625.
		logitScale = 0.0625
		if raw.LogitScale != nil {
			logitScale = *raw.LogitScale
		}
		if math.IsNaN(logitScale) || math.IsInf(logitScale, 0) || logitScale <= 0 {
			return 0, fmt.Errorf("logit_scale must be a positive finite number, got %g", logitScale)
		}
	}

	if raw.ModelType == "gpt2" || raw.ModelType == "gpt_bigcode" {
		if err := normalizeGPT2Raw(raw); err != nil {
			return 0, err
		}
	}
	return logitScale, nil
}

func rejectGPT2OnlyFields(raw *rawLlamaConfig) error {
	switch {
	case raw.NEmbd != nil:
		return fmt.Errorf("n_embd is only implemented for gpt2, not %q", raw.ModelType)
	case raw.NLayer != nil:
		return fmt.Errorf("n_layer is only implemented for gpt2, not %q", raw.ModelType)
	case raw.NHead != nil:
		return fmt.Errorf("n_head is only implemented for gpt2, not %q", raw.ModelType)
	case raw.NPositions != nil:
		return fmt.Errorf("n_positions is only implemented for gpt2, not %q", raw.ModelType)
	case raw.NInner != nil:
		return fmt.Errorf("n_inner is only implemented for gpt2, not %q", raw.ModelType)
	case raw.LayerNormEpsilon != nil && raw.ModelType != "nemotron_h":
		return fmt.Errorf("layer_norm_epsilon is only implemented for gpt2 and nemotron_h, not %q", raw.ModelType)
	case raw.ActivationFunction != "":
		return fmt.Errorf("activation_function is only implemented for gpt2, not %q", raw.ModelType)
	case raw.ScaleAttnWeights != nil:
		return fmt.Errorf("scale_attn_weights is only implemented for gpt2, not %q", raw.ModelType)
	case raw.ScaleAttnByInverseLayerIdx != nil:
		return fmt.Errorf("scale_attn_by_inverse_layer_idx is only implemented for gpt2, not %q", raw.ModelType)
	case raw.ReorderAndUpcastAttn != nil:
		return fmt.Errorf("reorder_and_upcast_attn is only implemented for gpt2, not %q", raw.ModelType)
	case raw.AddCrossAttention != nil:
		return fmt.Errorf("add_cross_attention is only implemented for gpt2, not %q", raw.ModelType)
	default:
		return nil
	}
}

// normalizeGPT2Raw resolves the alias fields GPT-2 and GPTBigCode share onto
// raw's canonical fields and rejects their unimplemented options by name.
func normalizeGPT2Raw(raw *rawLlamaConfig) error {
	if raw.ScaleAttnWeights != nil && !*raw.ScaleAttnWeights {
		return fmt.Errorf("scale_attn_weights=false is not implemented for %s", raw.ModelType)
	}
	if raw.ScaleAttnByInverseLayerIdx != nil && *raw.ScaleAttnByInverseLayerIdx {
		return fmt.Errorf("scale_attn_by_inverse_layer_idx=true is not implemented for %s", raw.ModelType)
	}
	if raw.ReorderAndUpcastAttn != nil && *raw.ReorderAndUpcastAttn {
		return fmt.Errorf("reorder_and_upcast_attn=true is not implemented for %s", raw.ModelType)
	}
	if raw.AddCrossAttention != nil && *raw.AddCrossAttention {
		return fmt.Errorf("add_cross_attention=true is not implemented for %s", raw.ModelType)
	}
	if raw.HiddenAct != "" {
		return fmt.Errorf("hidden_act=%q is not used by %s (use activation_function)", raw.HiddenAct, raw.ModelType)
	}
	if raw.RopeTheta != nil {
		return fmt.Errorf("rope_theta is not implemented for %s", raw.ModelType)
	}
	if raw.RopeScaling != nil {
		return fmt.Errorf("rope_scaling is not implemented for %s", raw.ModelType)
	}
	if trimmed := bytes.TrimSpace(raw.RopeParameters); len(trimmed) > 0 && !bytes.Equal(trimmed, []byte("null")) {
		return fmt.Errorf("rope_parameters is not implemented for %s", raw.ModelType)
	}
	if raw.PartialRotaryFactor != nil {
		return fmt.Errorf("partial_rotary_factor is not implemented for %s", raw.ModelType)
	}

	if err := mergeGPT2IntAlias("n_embd", "hidden_size", raw.NEmbd, &raw.HiddenSize); err != nil {
		return err
	}
	if err := mergeGPT2IntAlias("n_layer", "num_hidden_layers", raw.NLayer, &raw.NumHiddenLayers); err != nil {
		return err
	}
	if err := mergeGPT2IntAlias("n_head", "num_attention_heads", raw.NHead, &raw.NumAttentionHeads); err != nil {
		return err
	}
	if err := mergeGPT2IntAlias("n_positions", "max_position_embeddings", raw.NPositions, &raw.MaxPositionEmbeddings); err != nil {
		return err
	}
	if err := mergeGPT2IntAlias("n_inner", "intermediate_size", raw.NInner, &raw.IntermediateSize); err != nil {
		return err
	}

	// GPT2Block defaults inner_dim to 4 * hidden_size when n_inner is null/omitted.
	if raw.IntermediateSize == 0 && raw.HiddenSize > 0 {
		raw.IntermediateSize = 4 * raw.HiddenSize
	}
	if raw.MaxPositionEmbeddings <= 0 {
		return fmt.Errorf("n_positions (max_position_embeddings) must be positive for %s, got %d", raw.ModelType, raw.MaxPositionEmbeddings)
	}
	// GPT-2 is plain multi-head attention; GPTBigCode's multi_query sets one KV head (normalizeC12Raw).
	if raw.ModelType == "gpt2" && raw.NumKeyValueHeads.Val != nil && *raw.NumKeyValueHeads.Val != raw.NumAttentionHeads {
		return fmt.Errorf("num_key_value_heads (%d) != num_attention_heads (%d) is not implemented for gpt2", *raw.NumKeyValueHeads.Val, raw.NumAttentionHeads)
	}
	if raw.HeadDim != 0 && raw.NumAttentionHeads > 0 && raw.HeadDim != raw.HiddenSize/raw.NumAttentionHeads {
		return fmt.Errorf("custom head_dim (%d) is not implemented for %s", raw.HeadDim, raw.ModelType)
	}
	return nil
}

func mergeGPT2IntAlias(aliasName, canonName string, alias *int, canon *int) error {
	if alias == nil {
		return nil
	}
	if *canon != 0 && *canon != *alias {
		return fmt.Errorf("conflicting %s (%d) and %s (%d)", aliasName, *alias, canonName, *canon)
	}
	*canon = *alias
	return nil
}

// resolveNormKindAndEps returns the normalization kind and epsilon for raw,
// rejecting epsilon keys that belong to a different norm family.
func resolveNormKindAndEps(raw *rawLlamaConfig) (NormKind, float64, error) {
	switch raw.ModelType {
	case "stablelm":
		// nn.LayerNorm with weight and bias, eps from layer_norm_eps.
		if raw.RMSNormEps != nil {
			return 0, 0, fmt.Errorf("rms_norm_eps is not used by stablelm (use layer_norm_eps)")
		}
		eps := 1e-5
		if raw.LayerNormEps != nil {
			eps = *raw.LayerNormEps
		}
		if math.IsNaN(eps) || math.IsInf(eps, 0) || eps <= 0 {
			return 0, 0, fmt.Errorf("layer_norm_eps must be positive, got %g", eps)
		}
		return NormLayer, eps, nil

	case "starcoder2":
		// nn.LayerNorm with weight and bias, eps from norm_epsilon.
		if raw.RMSNormEps != nil {
			return 0, 0, fmt.Errorf("rms_norm_eps is not used by starcoder2 (use norm_epsilon)")
		}
		eps := 1e-5
		if raw.NormEpsilon != nil {
			eps = *raw.NormEpsilon
		}
		if math.IsNaN(eps) || math.IsInf(eps, 0) || eps <= 0 {
			return 0, 0, fmt.Errorf("norm_epsilon must be positive, got %g", eps)
		}
		return NormLayer, eps, nil

	case "olmo":
		// OlmoLayerNorm is F.layer_norm with no weight, no bias, and a fixed eps of 1e-5.
		if raw.RMSNormEps != nil {
			return 0, 0, fmt.Errorf("rms_norm_eps is not used by olmo (its LayerNorm eps is fixed at 1e-5)")
		}
		return NormLayerNoBias, 1e-5, nil

	case "gpt2", "gpt_bigcode":
		if raw.RMSNormEps != nil {
			return 0, 0, fmt.Errorf("rms_norm_eps is not used by %s (use layer_norm_epsilon)", raw.ModelType)
		}
		eps := 1e-5
		if raw.LayerNormEpsilon != nil {
			eps = *raw.LayerNormEpsilon
		}
		if math.IsNaN(eps) || math.IsInf(eps, 0) || eps <= 0 {
			return 0, 0, fmt.Errorf("layer_norm_epsilon must be positive, got %g", eps)
		}
		return NormLayer, eps, nil

	case "cohere", "cohere2":
		if raw.RMSNormEps != nil {
			return 0, 0, fmt.Errorf("rms_norm_eps is not used by %s (use layer_norm_eps)", raw.ModelType)
		}
		eps := 1e-5
		if raw.LayerNormEps != nil {
			eps = *raw.LayerNormEps
		}
		if math.IsNaN(eps) || math.IsInf(eps, 0) || eps <= 0 {
			return 0, 0, fmt.Errorf("layer_norm_eps must be positive, got %g", eps)
		}
		return NormLayerNoBias, eps, nil

	case "gemma", "gemma2", "gemma3", "qwen3_next", "qwen3_5", "qwen3_5_moe", "sensenova_loop":
		eps := defaultRMSNormEps(raw.ModelType)
		if raw.RMSNormEps != nil {
			eps = *raw.RMSNormEps
		}
		if math.IsNaN(eps) || math.IsInf(eps, 0) || eps <= 0 {
			return 0, 0, fmt.Errorf("rms_norm_eps must be positive, got %g", eps)
		}
		return NormRMSAddOne, eps, nil

	case "lfm2", "lfm3":
		if raw.RMSNormEps != nil {
			return 0, 0, fmt.Errorf("rms_norm_eps is not used by %s (use norm_eps)", raw.ModelType)
		}
		eps := 1e-5
		if raw.NormEps != nil {
			eps = *raw.NormEps
		}
		if math.IsNaN(eps) || math.IsInf(eps, 0) || eps <= 0 {
			return 0, 0, fmt.Errorf("norm_eps must be positive, got %g", eps)
		}
		return NormRMS, eps, nil

	case "nemotron_h":
		eps := 1e-5
		if raw.LayerNormEpsilon != nil {
			eps = *raw.LayerNormEpsilon
		}
		if raw.RMSNormEps != nil {
			if raw.LayerNormEpsilon != nil && *raw.RMSNormEps != eps {
				return 0, 0, fmt.Errorf("conflicting layer_norm_epsilon (%g) and rms_norm_eps (%g) for nemotron_h", eps, *raw.RMSNormEps)
			}
			eps = *raw.RMSNormEps
		}
		if math.IsNaN(eps) || math.IsInf(eps, 0) || eps <= 0 {
			return 0, 0, fmt.Errorf("layer_norm_epsilon must be positive, got %g", eps)
		}
		return NormRMS, eps, nil

	default:
		eps := defaultRMSNormEps(raw.ModelType)
		if raw.RMSNormEps != nil {
			eps = *raw.RMSNormEps
		}
		if math.IsNaN(eps) || math.IsInf(eps, 0) || eps <= 0 {
			return 0, 0, fmt.Errorf("rms_norm_eps must be positive, got %g", eps)
		}
		return NormRMS, eps, nil
	}
}
