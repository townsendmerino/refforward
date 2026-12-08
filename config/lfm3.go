// C14: LFM3 (model_type "lfm3"), Liquid AI's short-convolution / attention
// hybrid with three layer types. Every mechanism is one an earlier cluster
// already has; the family is their combination under its own keys and names:
//
//	conv               LFM2's gated causal depthwise short convolution
//	full_attention     GQA with per-head QK RMSNorm and a per-head sigmoid output
//	                   gate (Spark 2.5's), RoPE on a zero-tail prefix of the head
//	sliding_attention  the same attention under a causal sliding window, with
//	                   its own RoPE parameters
//
// Each operator and each feed-forward sits between two RMSNorms when
// use_sandwich_norm is set (the class default), and behind one otherwise.
//
// Class defaults quoted here are Lfm3Config's (configuration_lfm3.py).

package config

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"slices"
)

// lfm3Fields carries what normalizeLFM3Raw resolves that has no common raw field.
type lfm3Fields struct {
	sandwichNorm bool // use_sandwich_norm (class default true)
}

// normalizeLFM3Raw applies Lfm3Config's class defaults to raw's common fields
// and rejects the options the lfm3 forward does not implement. For every other
// family it only refuses the lfm3-only key.
func normalizeLFM3Raw(data []byte, raw *rawLlamaConfig) (lfm3Fields, error) {
	if raw.ModelType != "lfm3" {
		if raw.UseSandwichNorm != nil {
			return lfm3Fields{}, fmt.Errorf("use_sandwich_norm is only implemented for lfm3, not %q", raw.ModelType)
		}
		return lfm3Fields{}, nil
	}

	// Lfm2Config's feed-forward sizing and layer-index keys are not Lfm3Config
	// fields: Lfm3MLP takes intermediate_size verbatim and the layer pattern
	// comes from layer_types alone.
	switch {
	case raw.BlockMultipleOf != nil:
		return lfm3Fields{}, fmt.Errorf("block_multiple_of is an lfm2 key and is not implemented for lfm3")
	case raw.BlockFFNDimMultiplier.Set:
		return lfm3Fields{}, fmt.Errorf("block_ffn_dim_multiplier is an lfm2 key and is not implemented for lfm3")
	case raw.BlockAutoAdjustFFDim != nil:
		return lfm3Fields{}, fmt.Errorf("block_auto_adjust_ff_dim is an lfm2 key and is not implemented for lfm3")
	case raw.FullAttnIdxs != nil:
		return lfm3Fields{}, fmt.Errorf("full_attn_idxs is an lfm2 key and is not implemented for lfm3 (use layer_types)")
	case raw.BlockFFDim != nil:
		return lfm3Fields{}, fmt.Errorf("block_ff_dim is an lfm2 key and is not implemented for lfm3 (use intermediate_size)")
	}

	// Lfm3Attention's projections never carry a bias, and RoPE is configured
	// only through rope_parameters[layer_type].
	if raw.AttentionBias != nil && *raw.AttentionBias {
		return lfm3Fields{}, fmt.Errorf("attention_bias=true is not implemented for lfm3")
	}
	switch {
	case raw.RopeTheta != nil:
		return lfm3Fields{}, fmt.Errorf("top-level rope_theta is not implemented for lfm3 (use rope_parameters.<layer type>.rope_theta)")
	case raw.RopeScaling != nil:
		return lfm3Fields{}, fmt.Errorf("rope_scaling is not implemented for lfm3 (use rope_parameters)")
	case raw.PartialRotaryFactor != nil:
		return lfm3Fields{}, fmt.Errorf("top-level partial_rotary_factor is not implemented for lfm3 (use rope_parameters.<layer type>.partial_rotary_factor)")
	}

	// num_key_value_heads is a plain int with class default 4: there is no
	// "null means num_attention_heads" reading of it.
	switch {
	case raw.NumKeyValueHeads.Val != nil:
	case raw.NumKeyValueHeads.Set:
		return lfm3Fields{}, fmt.Errorf("num_key_value_heads=null is not implemented for lfm3")
	default:
		def := 4
		raw.NumKeyValueHeads = optNullableInt{Set: true, Val: &def}
	}

	// head_dim None resolves to hidden_size // num_attention_heads (floor).
	if raw.HeadDim == 0 && raw.NumAttentionHeads > 0 {
		raw.HeadDim = raw.HiddenSize / raw.NumAttentionHeads
	}

	// sliding_window has a non-null class default: an absent key takes it, an
	// explicit null leaves the sliding layers without a window (an error if
	// there are any).
	if present, _ := topLevelKey(data, "sliding_window"); !present {
		def := 256
		raw.SlidingWindow = &def
	}

	// tie_embedding is LFM2's name for tie_word_embeddings, which defaults to
	// true. Lfm3Config lets tie_embedding win when both are given; a config that
	// states two different values is refused here instead.
	if raw.TieEmbedding != nil {
		if raw.TieWordEmbeddings != nil && *raw.TieWordEmbeddings != *raw.TieEmbedding {
			return lfm3Fields{}, fmt.Errorf("conflicting tie_embedding (%v) and tie_word_embeddings (%v)", *raw.TieEmbedding, *raw.TieWordEmbeddings)
		}
		raw.TieWordEmbeddings = raw.TieEmbedding
	}
	if raw.TieWordEmbeddings == nil {
		def := true
		raw.TieWordEmbeddings = &def
	}

	return lfm3Fields{sandwichNorm: raw.UseSandwichNorm == nil || *raw.UseSandwichNorm}, nil
}

// resolveLFM3ShortConv returns the conv layers' kernel width (conv_L_cache,
// class default 7) and whether in_proj, conv and out_proj carry biases
// (conv_bias, class default false).
func resolveLFM3ShortConv(raw *rawLlamaConfig) (ShortConvConfig, error) {
	kernelSize := optInt(raw.ConvLCache, 7)
	if kernelSize <= 0 {
		return ShortConvConfig{}, fmt.Errorf("conv_L_cache must be positive, got %d", kernelSize)
	}
	return ShortConvConfig{
		KernelSize: kernelSize,
		Bias:       raw.ConvBias != nil && *raw.ConvBias,
	}, nil
}

// isLFM3LayerType reports whether lt is one of Lfm3Config's three layer types.
func isLFM3LayerType(lt string) bool {
	return lt == "full_attention" || lt == "sliding_attention" || lt == "conv"
}

// resolveLFM3LayerTypes returns each layer's type and sliding window (0 on
// layers without one). With layer_types absent or null the pattern is
// Lfm3Config.__post_init__'s: layer i is full_attention when i%4 == 2,
// sliding_attention when i%4 == 0 and i > 0, and conv otherwise.
func resolveLFM3LayerTypes(raw *rawLlamaConfig) ([]string, []int, error) {
	n := raw.NumHiddenLayers
	layerTypes := make([]string, n)
	if raw.LayerTypes != nil {
		if len(raw.LayerTypes) != n {
			return nil, nil, fmt.Errorf("layer_types length (%d) != num_hidden_layers (%d)", len(raw.LayerTypes), n)
		}
		for i, lt := range raw.LayerTypes {
			if !isLFM3LayerType(lt) {
				return nil, nil, fmt.Errorf("layer_types[%d] = %q is not implemented for lfm3", i, lt)
			}
		}
		copy(layerTypes, raw.LayerTypes)
	} else {
		for i := range n {
			switch {
			case i%4 == 2:
				layerTypes[i] = "full_attention"
			case i%4 == 0 && i > 0:
				layerTypes[i] = "sliding_attention"
			default:
				layerTypes[i] = "conv"
			}
		}
	}

	windows := make([]int, n)
	for i, lt := range layerTypes {
		if lt != "sliding_attention" {
			continue
		}
		if raw.SlidingWindow == nil {
			return nil, nil, fmt.Errorf("lfm3 layer %d is sliding_attention but sliding_window is null", i)
		}
		windows[i] = *raw.SlidingWindow
	}
	return layerTypes, windows, nil
}

// lfm3RopeEntry is one rope_parameters[layer_type] object.
type lfm3RopeEntry struct {
	theta   float64
	partial float64 // partial_rotary_factor, 1.0 when the entry omits it
}

// parseLFM3RopeParameters decodes rope_parameters, which Lfm3Config keys by
// attention layer type. An absent or null rope_parameters takes the class
// default: full_attention rotates half the head at theta 1e6, sliding_attention
// the whole head at theta 1e4.
//
// Lfm3RotaryEmbedding reads only the per-layer-type entries, so the flat
// rope_theta / rope_type keys that transformers writes beside them (the
// committed fixture has both) are accepted and not read. Every entry present is
// checked, including one for a layer type the model does not use.
func parseLFM3RopeParameters(rawJSON json.RawMessage) (map[string]lfm3RopeEntry, error) {
	trimmed := bytes.TrimSpace(rawJSON)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return map[string]lfm3RopeEntry{
			"full_attention":    {theta: 1e6, partial: 0.5},
			"sliding_attention": {theta: 1e4, partial: 1.0},
		}, nil
	}

	var entries map[string]json.RawMessage
	if err := json.Unmarshal(trimmed, &entries); err != nil {
		return nil, fmt.Errorf("parse rope_parameters: %w", err)
	}
	out := make(map[string]lfm3RopeEntry, 2)
	// Sorted so that a config with several faults always names the same one.
	keys := make([]string, 0, len(entries))
	for k := range entries {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	for _, k := range keys {
		switch k {
		case "full_attention", "sliding_attention":
			tv := bytes.TrimSpace(entries[k])
			if bytes.Equal(tv, []byte("null")) {
				continue
			}
			e, err := parseLFM3RopeEntry("rope_parameters."+k, tv)
			if err != nil {
				return nil, err
			}
			out[k] = e
		case "rope_theta", "rope_type":
		default:
			return nil, fmt.Errorf("rope_parameters key %q is not implemented for lfm3", k)
		}
	}
	return out, nil
}

// parseLFM3RopeEntry decodes one per-layer-type RoPE object. Only the "default"
// RoPE type is implemented; rope_type and rope_theta are required, as
// Lfm3RotaryEmbedding indexes both without a fallback.
func parseLFM3RopeEntry(field string, data []byte) (lfm3RopeEntry, error) {
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(data, &obj); err != nil {
		return lfm3RopeEntry{}, fmt.Errorf("parse %s: %w", field, err)
	}
	keys := make([]string, 0, len(obj))
	for k := range obj {
		keys = append(keys, k)
	}
	slices.Sort(keys)

	e := lfm3RopeEntry{partial: 1.0}
	var hasType, hasTheta bool
	for _, k := range keys {
		v := obj[k]
		switch k {
		case "rope_type":
			var s string
			if err := json.Unmarshal(v, &s); err != nil {
				return lfm3RopeEntry{}, fmt.Errorf("parse %s.rope_type: %w", field, err)
			}
			if s != "default" {
				return lfm3RopeEntry{}, fmt.Errorf("%s.rope_type=%q is not implemented for lfm3 (only \"default\")", field, s)
			}
			hasType = true
		case "rope_theta":
			if err := json.Unmarshal(v, &e.theta); err != nil {
				return lfm3RopeEntry{}, fmt.Errorf("parse %s.rope_theta: %w", field, err)
			}
			if bytes.Equal(bytes.TrimSpace(v), []byte("null")) || math.IsNaN(e.theta) || math.IsInf(e.theta, 0) || e.theta <= 0 {
				return lfm3RopeEntry{}, fmt.Errorf("%s.rope_theta must be positive, got %s", field, bytes.TrimSpace(v))
			}
			hasTheta = true
		case "partial_rotary_factor":
			if err := json.Unmarshal(v, &e.partial); err != nil {
				return lfm3RopeEntry{}, fmt.Errorf("parse %s.partial_rotary_factor: %w", field, err)
			}
			if bytes.Equal(bytes.TrimSpace(v), []byte("null")) || math.IsNaN(e.partial) || e.partial <= 0 || e.partial > 1.0 {
				return lfm3RopeEntry{}, fmt.Errorf("%s.partial_rotary_factor must be in (0, 1], got %s", field, bytes.TrimSpace(v))
			}
		default:
			return lfm3RopeEntry{}, fmt.Errorf("%s.%s is not implemented for lfm3", field, k)
		}
	}
	if !hasType {
		return lfm3RopeEntry{}, fmt.Errorf("%s.rope_type is required for lfm3", field)
	}
	if !hasTheta {
		return lfm3RopeEntry{}, fmt.Errorf("%s.rope_theta is required for lfm3", field)
	}
	return e, nil
}

// buildLFM3RoPE turns one entry into a layer's RoPE settings. LFM3's partial
// rotation is zero-tail (Lfm3RotaryEmbedding.compute_default_rope_parameters):
// the first rope_angles = int(partial_rotary_factor * head_dim) // 2 frequencies
// follow the progression of the full head, theta^(-2i/head_dim), and the rest
// are zero, so pair (i, i + head_dim/2) turns for i < rope_angles and is left
// alone above. That is the layout Type "proportional" names; when every pair
// turns it is the plain default RoPE.
func buildLFM3RoPE(field string, e lfm3RopeEntry, headDim int) (RoPE, error) {
	ropeAngles := int(e.partial*float64(headDim)) / 2
	if ropeAngles <= 0 {
		return RoPE{}, fmt.Errorf("%s.partial_rotary_factor=%g with head_dim=%d rotates no dimensions, which is not implemented", field, e.partial, headDim)
	}
	if ropeAngles == headDim/2 {
		return RoPE{Type: "default", Theta: e.theta, RotaryDim: headDim}, nil
	}
	return RoPE{Type: "proportional", Theta: e.theta, RotaryDim: 2 * ropeAngles, Factor: 1.0}, nil
}

// resolveLFM3RoPE gives every attention layer the RoPE settings of its layer
// type and leaves conv layers without RoPE. It returns the full-attention
// settings as the model's summary (the sliding ones when there is no
// full-attention layer).
func resolveLFM3RoPE(raw *rawLlamaConfig, headDim int, layerTypes []string, layers []LayerConfig) (RoPE, error) {
	entries, err := parseLFM3RopeParameters(raw.RopeParameters)
	if err != nil {
		return RoPE{}, err
	}
	byType := make(map[string]RoPE, 2)
	for _, lt := range []string{"full_attention", "sliding_attention"} {
		e, ok := entries[lt]
		if !ok {
			if slices.Contains(layerTypes, lt) {
				return RoPE{}, fmt.Errorf("rope_parameters has no entry for the %s layers in layer_types", lt)
			}
			continue
		}
		r, err := buildLFM3RoPE("rope_parameters."+lt, e, headDim)
		if err != nil {
			return RoPE{}, err
		}
		byType[lt] = r
	}
	for i, lt := range layerTypes {
		r, isAttn := byType[lt]
		layers[i].UseRoPE = isAttn
		layers[i].RoPE = r
	}
	for _, lt := range []string{"full_attention", "sliding_attention"} {
		if slices.Contains(layerTypes, lt) {
			return byType[lt], nil
		}
	}
	return RoPE{}, nil
}
