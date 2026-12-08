// C14: olmicro, a NoPE hybrid of Gated DeltaNet linear-attention layers and
// gated full-attention layers (model_type "olmicro", OlmicroConfig).
//
// Its DeltaNet is olmo_hybrid's (separate q/k/v/a/b/g projections, one causal
// conv per stream, o_norm eps fixed at 1e-5). What differs is everything around
// it: every layer of either type is a 4-norm sandwich, the full-attention layers
// take a per-head QK norm, no rotary embedding at all, and an elementwise sigmoid
// gate on the head outputs, and the token embeddings are scaled by embed_scale
// and then RMS-normalized before the first layer.
//
// Class defaults quoted here are OlmicroConfig's.

package config

import (
	"encoding/json"
	"fmt"
	"math"
)

// olmicroFields are the resolved olmicro options that have no common raw field.
// The zero value is what every other family gets.
type olmicroFields struct {
	embedScale   float64 // embed_scale, defaulting to sqrt(hidden_size)
	embedNormEps float64 // embedding_norm_eps
	attnGate     bool    // use_attention_gate
}

// olmicroOnlyKeys are the config keys only OlmicroConfig has; any other family
// that sets one is refused rather than half-read.
var olmicroOnlyKeys = []string{"embed_scale", "embedding_norm_eps", "use_attention_gate", "use_head_qk_norm"}

// resolveOlmicroFields resolves the olmicro-only keys, fills in the class
// defaults that differ from the common ones (head_dim 128, num_key_value_heads
// 8), and rejects the options that are not implemented. For every other family
// it only refuses the olmicro-only keys.
func resolveOlmicroFields(data []byte, raw *rawLlamaConfig) (olmicroFields, error) {
	if raw.ModelType != "olmicro" {
		for _, key := range olmicroOnlyKeys {
			if present, _ := topLevelKey(data, key); present {
				return olmicroFields{}, fmt.Errorf("%s is only implemented for olmicro, not %q", key, raw.ModelType)
			}
		}
		return olmicroFields{}, nil
	}

	// OlmicroConfig types these as plain int/float/bool; only the keys it types
	// "| None" (embed_scale, the linear_* geometry, layer_types, rope_parameters)
	// may be null.
	for _, key := range []string{"head_dim", "num_key_value_heads", "embedding_norm_eps", "use_attention_gate", "use_head_qk_norm"} {
		if _, null := topLevelKey(data, key); null {
			return olmicroFields{}, fmt.Errorf("%s=null is not implemented for olmicro", key)
		}
	}

	var own struct {
		EmbedScale       *float64 `json:"embed_scale"`
		EmbeddingNormEps *float64 `json:"embedding_norm_eps"`
		UseAttentionGate *bool    `json:"use_attention_gate"`
		UseHeadQKNorm    *bool    `json:"use_head_qk_norm"`
	}
	if err := json.Unmarshal(data, &own); err != nil {
		return olmicroFields{}, fmt.Errorf("parse olmicro config: %w", err)
	}

	// OlmicroAttention builds q_norm/k_norm over the whole projection when
	// use_head_qk_norm is false but still applies them after the per-head
	// reshape, which cannot broadcast for more than one head; there is no
	// behaviour to reproduce.
	if own.UseHeadQKNorm != nil && !*own.UseHeadQKNorm {
		return olmicroFields{}, fmt.Errorf("use_head_qk_norm=false is not implemented for olmicro")
	}

	// The model builds no rotary embedding and never reads rope_parameters
	// (OlmicroConfig.convert_rope_params_to_dict is a no-op), so that key is
	// ignored. The legacy rotary keys are not OlmicroConfig fields.
	switch {
	case raw.RopeTheta != nil:
		return olmicroFields{}, fmt.Errorf("rope_theta is not used by olmicro (no position encoding)")
	case raw.RopeScaling != nil:
		return olmicroFields{}, fmt.Errorf("rope_scaling is not used by olmicro (no position encoding)")
	case raw.PartialRotaryFactor != nil:
		return olmicroFields{}, fmt.Errorf("partial_rotary_factor is not used by olmicro (no position encoding)")
	}

	if present, _ := topLevelKey(data, "head_dim"); !present {
		raw.HeadDim = 128
	} else if raw.HeadDim <= 0 {
		return olmicroFields{}, fmt.Errorf("head_dim must be positive for olmicro, got %d", raw.HeadDim)
	}
	if !raw.NumKeyValueHeads.Set {
		def := 8
		raw.NumKeyValueHeads.Val = &def
		raw.NumKeyValueHeads.Set = true
	}

	out := olmicroFields{
		embedScale:   math.Sqrt(float64(raw.HiddenSize)),
		embedNormEps: 1e-6,
		attnGate:     true,
	}
	if own.EmbedScale != nil {
		out.embedScale = *own.EmbedScale
	}
	if own.EmbeddingNormEps != nil {
		out.embedNormEps = *own.EmbeddingNormEps
	}
	if math.IsNaN(out.embedNormEps) || math.IsInf(out.embedNormEps, 0) || out.embedNormEps <= 0 {
		return olmicroFields{}, fmt.Errorf("embedding_norm_eps must be positive, got %g", out.embedNormEps)
	}
	if own.UseAttentionGate != nil {
		out.attnGate = *own.UseAttentionGate
	}
	return out, nil
}

// resolveOlmicroDeltaNetFields resolves OlmicroConfig's Gated DeltaNet defaults:
// linear_num_{key,value}_heads = num_attention_heads, linear_key_head_dim =
// head_dim, linear_value_head_dim = 2 * linear_key_head_dim,
// linear_conv_kernel_dim = 4, linear_allow_neg_eigval = true. The o_norm eps is
// the 1e-5 OlmicroGatedDeltaNet hard-codes. raw.HeadDim is already resolved by
// resolveOlmicroFields.
func resolveOlmicroDeltaNetFields(raw *rawLlamaConfig) (DeltaNetConfig, error) {
	if raw.FullAttentionInterval != nil {
		return DeltaNetConfig{}, fmt.Errorf("full_attention_interval is not implemented for olmicro")
	}
	convK := optInt(raw.LinearConvKernelDim, 4)
	if convK <= 0 {
		return DeltaNetConfig{}, fmt.Errorf("linear_conv_kernel_dim must be positive, got %d", convK)
	}
	nKHeads := optInt(raw.LinearNumKeyHeads, raw.NumAttentionHeads)
	if nKHeads <= 0 {
		return DeltaNetConfig{}, fmt.Errorf("linear_num_key_heads must be positive, got %d", nKHeads)
	}
	// The modeling code repeats the key heads only when there are more value
	// heads, and has no path for fewer.
	nVHeads := optInt(raw.LinearNumValueHeads, raw.NumAttentionHeads)
	if nVHeads <= 0 || nVHeads%nKHeads != 0 {
		return DeltaNetConfig{}, fmt.Errorf("linear_num_value_heads (%d) must be a positive multiple of linear_num_key_heads (%d)", nVHeads, nKHeads)
	}
	kHeadDim := optInt(raw.LinearKeyHeadDim, raw.HeadDim)
	if kHeadDim <= 0 {
		return DeltaNetConfig{}, fmt.Errorf("linear_key_head_dim must be positive, got %d", kHeadDim)
	}
	vHeadDim := optInt(raw.LinearValueHeadDim, 2*kHeadDim)
	if vHeadDim <= 0 {
		return DeltaNetConfig{}, fmt.Errorf("linear_value_head_dim must be positive, got %d", vHeadDim)
	}
	allowNeg := true
	if raw.LinearAllowNegEigval != nil {
		allowNeg = *raw.LinearAllowNegEigval
	}
	return DeltaNetConfig{
		ConvKernelDim:  convK,
		KeyHeadDim:     kHeadDim,
		ValueHeadDim:   vHeadDim,
		NumKeyHeads:    nKHeads,
		NumValueHeads:  nVHeads,
		AllowNegEigval: allowNeg,
		NormEps:        1e-5,
	}, nil
}

// resolveOlmicroLayerTypes resolves OlmicroConfig's layer_types: by default
// full_attention at every i%5==4 and linear_attention elsewhere, with the last
// layer made full_attention when the pattern yields none. A stack needs at least
// one layer of each type (OlmicroConfig.validate_architecture).
func resolveOlmicroLayerTypes(raw *rawLlamaConfig) ([]string, error) {
	n := raw.NumHiddenLayers
	if raw.SlidingWindow != nil && *raw.SlidingWindow > 0 {
		return nil, fmt.Errorf("sliding_window=%d is not implemented for olmicro", *raw.SlidingWindow)
	}
	layerTypes := make([]string, n)
	if raw.LayerTypes != nil {
		if len(raw.LayerTypes) != n {
			return nil, fmt.Errorf("layer_types length (%d) != num_hidden_layers (%d)", len(raw.LayerTypes), n)
		}
		// The model routes every type other than linear_attention to the
		// attention layer; only the documented name is accepted here.
		for i, lt := range raw.LayerTypes {
			if lt != "linear_attention" && lt != "full_attention" {
				return nil, fmt.Errorf("layer_types[%d] = %q is not implemented for olmicro", i, lt)
			}
		}
		copy(layerTypes, raw.LayerTypes)
	} else {
		hasFull := false
		for i := range n {
			if i%5 == 4 {
				layerTypes[i] = "full_attention"
				hasFull = true
			} else {
				layerTypes[i] = "linear_attention"
			}
		}
		if !hasFull && n > 0 {
			layerTypes[n-1] = "full_attention"
		}
	}
	var hasLinear, hasFull bool
	for _, lt := range layerTypes {
		if lt == "linear_attention" {
			hasLinear = true
		} else {
			hasFull = true
		}
	}
	if !hasLinear || !hasFull {
		return nil, fmt.Errorf("olmicro requires at least one linear_attention and one full_attention layer, got %v", layerTypes)
	}
	return layerTypes, nil
}
