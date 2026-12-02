// Gemma 4 MoE, per-layer attention geometry (two-geometry head_dim, K=V,
// KV sharing, double-wide MLP), proportional partial RoPE, and Gemma 3/4
// per-layer RoPE resolution.

package config

import (
	"fmt"
	"math"
	"strconv"
)

// resolveGemma4MoE resolves Gemma 4's optional parallel dense + routed MoE block
// (enable_moe_block=true). Dense Gemma 4 checkpoints leave enable_moe_block=false
// with null num_experts/top_k_experts/moe_intermediate_size.
func resolveGemma4MoE(raw *rawLlamaConfig) (MoEConfig, []bool, error) {
	if err := rejectCrossMoEFields(raw); err != nil {
		return MoEConfig{}, nil, err
	}
	if raw.NumLocalExperts != nil || raw.NumExpertsPerTok != nil || raw.NormTopKProb != nil ||
		raw.DecoderSparseStep != nil || len(raw.MLPOnlyLayers) > 0 || raw.SharedExpertIntermediateSize != nil {
		return MoEConfig{}, nil, fmt.Errorf("C3 MoE fields (num_local_experts/num_experts_per_tok/norm_topk_prob/decoder_sparse_step/mlp_only_layers/shared_expert_intermediate_size) are not used by gemma4")
	}

	isMoE := make([]bool, raw.NumHiddenLayers)
	enabled := raw.EnableMoEBlock != nil && *raw.EnableMoEBlock
	if !enabled {
		if raw.NumExperts != nil {
			return MoEConfig{}, nil, fmt.Errorf("num_experts=%d set on gemma4 with enable_moe_block=false", *raw.NumExperts)
		}
		if raw.TopKExperts != nil {
			return MoEConfig{}, nil, fmt.Errorf("top_k_experts=%d set on gemma4 with enable_moe_block=false", *raw.TopKExperts)
		}
		if raw.MoEIntermediateSize != nil {
			return MoEConfig{}, nil, fmt.Errorf("moe_intermediate_size=%d set on gemma4 with enable_moe_block=false", *raw.MoEIntermediateSize)
		}
		return MoEConfig{}, isMoE, nil
	}

	if raw.NumExperts == nil {
		return MoEConfig{}, nil, fmt.Errorf("gemma4 with enable_moe_block=true requires num_experts")
	}
	if raw.TopKExperts == nil {
		return MoEConfig{}, nil, fmt.Errorf("gemma4 with enable_moe_block=true requires top_k_experts")
	}
	if raw.MoEIntermediateSize == nil || *raw.MoEIntermediateSize <= 0 {
		return MoEConfig{}, nil, fmt.Errorf("gemma4 with enable_moe_block=true requires positive moe_intermediate_size")
	}
	nExp := *raw.NumExperts
	topK := *raw.TopKExperts
	if err := validateExpertCounts(nExp, topK); err != nil {
		return MoEConfig{}, nil, err
	}
	for i := range isMoE {
		isMoE[i] = true
	}
	return MoEConfig{
		NumExperts:          nExp,
		NumExpertsPerTok:    topK,
		IntermediateSize:    *raw.MoEIntermediateSize,
		Router:              RouterSoftmax,
		NormTopKProb:        true,
		RoutedScalingFactor: 1.0,
	}, isMoE, nil
}

// resolveGemma4LayerGeometry computes per-layer head_dim, num_key_value_heads,
// K=V flags, KV-sharing source indices, and double-wide MLP intermediate sizes
// for Gemma 4, matching HF's Gemma4TextConfig.__post_init__ and Gemma4TextAttention.
func resolveGemma4LayerGeometry(raw *rawLlamaConfig, baseHeadDim, baseKVHeads int, layerTypes []string, layers []LayerConfig) error {
	n := raw.NumHiddenLayers
	kEqV := raw.AttentionKEqV != nil && *raw.AttentionKEqV
	numKVShared := optInt(raw.NumKVSharedLayers, 0)
	if numKVShared < 0 || numKVShared >= n {
		return fmt.Errorf("num_kv_shared_layers (%d) must be in [0, num_hidden_layers=%d)", numKVShared, n)
	}
	firstKVShared := n - numKVShared
	doubleWide := raw.UseDoubleWideMLP != nil && *raw.UseDoubleWideMLP

	// Resolve per-layer head_dim and num_key_value_heads: explicit per_layer_config
	// overrides take precedence; otherwise apply global_head_dim (default 512) and
	// optional num_global_key_value_heads (when attention_k_eq_v=true) to full_attention layers.
	layerHeadDim := make([]int, n)
	layerKVHeads := make([]int, n)
	for i := range n {
		layerHeadDim[i] = baseHeadDim
		layerKVHeads[i] = baseKVHeads
	}
	if len(raw.PerLayerConfig) > 0 {
		for k, ov := range raw.PerLayerConfig {
			idx, err := strconv.Atoi(k)
			if err != nil || idx < 0 || idx >= n {
				return fmt.Errorf("per_layer_config key %q is not a valid layer index in [0, %d)", k, n)
			}
			if ov.HeadDim != nil {
				layerHeadDim[idx] = *ov.HeadDim
			}
			if ov.NumKeyValueHeads != nil {
				layerKVHeads[idx] = *ov.NumKeyValueHeads
			}
		}
	} else {
		globalHeadDim := optInt(raw.GlobalHeadDim, 512)
		for i, lt := range layerTypes {
			if lt == "full_attention" {
				layerHeadDim[i] = globalHeadDim
				if kEqV && raw.NumGlobalKeyValueHeads != nil {
					layerKVHeads[i] = *raw.NumGlobalKeyValueHeads
				}
			}
		}
	}

	// Validate per-layer dimensions.
	for i := range n {
		if layerHeadDim[i] <= 0 || layerHeadDim[i]%2 != 0 {
			return fmt.Errorf("gemma4 layer %d head_dim must be a positive even integer, got %d", i, layerHeadDim[i])
		}
		if layerKVHeads[i] <= 0 || raw.NumAttentionHeads%layerKVHeads[i] != 0 {
			return fmt.Errorf("gemma4 layer %d num_attention_heads (%d) must be a positive multiple of num_key_value_heads (%d)", i, raw.NumAttentionHeads, layerKVHeads[i])
		}
	}

	// Resolve KV-sharing source layer (last non-shared layer of the same layer_type)
	// and per-layer double-wide MLP intermediate size.
	for i := range n {
		layers[i].HeadDim = layerHeadDim[i]
		layers[i].NumKeyValueHeads = layerKVHeads[i]
		isShared := numKVShared > 0 && i >= firstKVShared
		layers[i].IsKVShared = isShared
		if isShared {
			src := -1
			for s := firstKVShared - 1; s >= 0; s-- {
				if layerTypes[s] == layerTypes[i] {
					src = s
					break
				}
			}
			if src < 0 {
				return fmt.Errorf("gemma4 KV-shared layer %d (%s) has no preceding non-shared layer of the same type", i, layerTypes[i])
			}
			if layerHeadDim[src] != layerHeadDim[i] || layerKVHeads[src] != layerKVHeads[i] {
				return fmt.Errorf("gemma4 KV-shared layer %d geometry (head_dim=%d, kv_heads=%d) != source layer %d (head_dim=%d, kv_heads=%d)",
					i, layerHeadDim[i], layerKVHeads[i], src, layerHeadDim[src], layerKVHeads[src])
			}
			layers[i].KVShareSource = src
		} else {
			layers[i].VFromK = kEqV && layerTypes[i] == "full_attention"
		}
		inter := raw.IntermediateSize
		if doubleWide && isShared {
			inter *= 2
		}
		layers[i].IntermediateSize = inter
	}
	return nil
}

// buildProportionalRoPE constructs Gemma 4's proportional partial RoPE config
// (_compute_proportional_rope_parameters in HF modeling_rope_utils.py).
func buildProportionalRoPE(srcField string, src *rawRopeCfg, theta float64, headDim int) (RoPE, error) {
	prop := 1.0
	if src != nil && src.PartialRotaryFactor != nil {
		prop = *src.PartialRotaryFactor
	}
	if math.IsNaN(prop) || math.IsInf(prop, 0) || prop <= 0 || prop > 1.0 {
		return RoPE{}, fmt.Errorf("%s proportional partial_rotary_factor must be in (0, 1], got %g", srcField, prop)
	}
	factor := 1.0
	if src != nil && src.Factor != nil {
		factor = *src.Factor
	}
	if math.IsNaN(factor) || math.IsInf(factor, 0) || factor <= 0 {
		return RoPE{}, fmt.Errorf("%s proportional factor must be positive and finite, got %g", srcField, factor)
	}
	ropeAngles := int(math.Floor(prop * float64(headDim) / 2.0))
	if ropeAngles <= 0 || ropeAngles > headDim/2 {
		return RoPE{}, fmt.Errorf("%s proportional partial_rotary_factor=%g with head_dim=%d yields invalid rope_angles=%d", srcField, prop, headDim, ropeAngles)
	}
	return RoPE{
		Type:      "proportional",
		Theta:     theta,
		RotaryDim: 2 * ropeAngles,
		Factor:    factor,
	}, nil
}

// resolveGemmaPerLayerRoPE resolves per-layer RoPE for gemma3 (dual thetas:
// full 1e6 / sliding 1e4) and gemma4 (sliding default 1e4 / global proportional
// partial 1e6, using each layer's resolved HeadDim).
func resolveGemmaPerLayerRoPE(raw *rawLlamaConfig, flat *rawRopeCfg, byLayer map[string]*rawRopeCfg, topTruncate *bool, layerTypes []string, layers []LayerConfig) (RoPE, error) {
	if (flat != nil || byLayer != nil) && raw.RopeScaling != nil {
		return RoPE{}, fmt.Errorf("%s config sets both rope_parameters and rope_scaling", raw.ModelType)
	}

	fullTheta := 1000000.0
	if raw.RopeTheta != nil {
		fullTheta = *raw.RopeTheta
	}
	slidingTheta := 10000.0
	if raw.RopeLocalBaseFreq != nil {
		slidingTheta = *raw.RopeLocalBaseFreq
	}

	fullRaw := cloneRawRope(byLayer["full_attention"])
	if fullRaw == nil {
		if raw.RopeScaling != nil {
			fullRaw = cloneRawRope(raw.RopeScaling)
		} else if flat != nil {
			fullRaw = cloneRawRope(flat)
		} else {
			fullRaw = &rawRopeCfg{}
		}
	}
	if fullRaw.RopeTheta == nil {
		t := fullTheta
		fullRaw.RopeTheta = &t
	}
	if raw.ModelType == "gemma4" && ropeKindOf(fullRaw) == "" {
		fullRaw.RopeType = "proportional"
		if fullRaw.PartialRotaryFactor == nil {
			p := 0.25
			fullRaw.PartialRotaryFactor = &p
		}
	}

	slidingRaw := cloneRawRope(byLayer["sliding_attention"])
	if slidingRaw == nil {
		slidingRaw = &rawRopeCfg{}
	}
	if slidingRaw.RopeTheta == nil {
		t := slidingTheta
		slidingRaw.RopeTheta = &t
	}

	var summary RoPE
	for i, lt := range layerTypes {
		var rc *rawRopeCfg
		var field string
		if lt == "sliding_attention" {
			rc = slidingRaw
			field = "rope_parameters.sliding_attention"
		} else {
			rc = fullRaw
			field = "rope_parameters.full_attention"
		}
		r, _, _, err := buildRoPE(raw.ModelType, field, rc, nil, nil, raw.PartialRotaryFactor, layers[i].HeadDim, raw.MaxPositionEmbeddings, topTruncate)
		if err != nil {
			return RoPE{}, err
		}
		layers[i].RoPE = r
		if lt == "full_attention" && summary.Type == "" {
			summary = r
		}
	}
	if summary.Type == "" && len(layers) > 0 {
		summary = layers[0].RoPE
	}
	return summary, nil
}

func cloneRawRope(rc *rawRopeCfg) *rawRopeCfg {
	if rc == nil {
		return nil
	}
	cp := *rc
	return &cp
}
