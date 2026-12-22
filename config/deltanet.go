// Config resolution and validation for C8 Gated DeltaNet hybrid decoders
// (qwen3_next, qwen3_5, qwen3_5_moe, olmo_hybrid, olmicro).

package config

import (
	"bytes"
	"encoding/json"
	"fmt"
)

// DeltaNetConfig holds the resolved Gated DeltaNet linear-attention
// hyperparameters (zero value for decoders without Gated DeltaNet layers).
type DeltaNetConfig struct {
	ConvKernelDim  int     // depthwise causal conv1d kernel width (linear_conv_kernel_dim, >= 1)
	KeyHeadDim     int     // per-head query/key width (linear_key_head_dim, > 0)
	ValueHeadDim   int     // per-head value/output width (linear_value_head_dim, > 0)
	NumKeyHeads    int     // query/key head count (linear_num_key_heads, > 0)
	NumValueHeads  int     // value head count (linear_num_value_heads, positive multiple of NumKeyHeads)
	AllowNegEigval bool    // scales write gate beta by 2.0 into [0, 2)
	NormEps        float64 // RMSNormGated epsilon
}

// Enabled reports whether the decoder has Gated DeltaNet linear-attention layers.
func (d DeltaNetConfig) Enabled() bool {
	return d.NumValueHeads > 0
}

func isDeltaNetModelType(modelType string) bool {
	switch modelType {
	case "qwen3_next", "qwen3_5", "qwen3_5_moe", "sensenova_loop", "olmo_hybrid", "olmicro":
		return true
	default:
		return false
	}
}

// resolveDeltaNetFields validates Gated DeltaNet hyperparameters for supported
// DeltaNet families and rejects DeltaNet-only fields on other families by name.
func resolveDeltaNetFields(raw *rawLlamaConfig, rmsEps float64) (DeltaNetConfig, error) {
	if !isDeltaNetModelType(raw.ModelType) {
		return DeltaNetConfig{}, rejectDeltaNetOnlyFields(raw)
	}
	if raw.ModelType == "olmicro" {
		return resolveOlmicroDeltaNetFields(raw)
	}
	if raw.ModelType != "olmo_hybrid" && raw.LinearAllowNegEigval != nil {
		return DeltaNetConfig{}, fmt.Errorf("linear_allow_neg_eigval is only implemented for olmo_hybrid and olmicro, not %q", raw.ModelType)
	}
	if raw.ModelType == "olmo_hybrid" {
		return resolveOlmoHybridDeltaNetFields(raw)
	}

	convK := optInt(raw.LinearConvKernelDim, 4)
	if convK <= 0 {
		return DeltaNetConfig{}, fmt.Errorf("linear_conv_kernel_dim must be positive, got %d", convK)
	}
	kHeadDim := optInt(raw.LinearKeyHeadDim, 128)
	if kHeadDim <= 0 {
		return DeltaNetConfig{}, fmt.Errorf("linear_key_head_dim must be positive, got %d", kHeadDim)
	}
	vHeadDim := optInt(raw.LinearValueHeadDim, 128)
	if vHeadDim <= 0 {
		return DeltaNetConfig{}, fmt.Errorf("linear_value_head_dim must be positive, got %d", vHeadDim)
	}
	nKHeads := optInt(raw.LinearNumKeyHeads, 16)
	if nKHeads <= 0 {
		return DeltaNetConfig{}, fmt.Errorf("linear_num_key_heads must be positive, got %d", nKHeads)
	}
	nVHeads := optInt(raw.LinearNumValueHeads, 32)
	if nVHeads <= 0 || nVHeads%nKHeads != 0 {
		return DeltaNetConfig{}, fmt.Errorf("linear_num_value_heads (%d) must be a positive multiple of linear_num_key_heads (%d)", nVHeads, nKHeads)
	}
	if raw.FullAttentionInterval != nil && *raw.FullAttentionInterval <= 0 {
		return DeltaNetConfig{}, fmt.Errorf("full_attention_interval must be positive, got %d", *raw.FullAttentionInterval)
	}

	return DeltaNetConfig{
		ConvKernelDim: convK,
		KeyHeadDim:    kHeadDim,
		ValueHeadDim:  vHeadDim,
		NumKeyHeads:   nKHeads,
		NumValueHeads: nVHeads,
		NormEps:       rmsEps,
	}, nil
}

// resolveOlmoHybridDeltaNetFields resolves OlmoHybridConfig's Gated DeltaNet
// defaults (linear_num_{key,value}_heads = num_attention_heads,
// linear_key_head_dim = int(0.75 * hidden_size / linear_num_key_heads),
// linear_value_head_dim = 2 * linear_key_head_dim, linear_conv_kernel_dim = 4,
// linear_allow_neg_eigval = true, and hardcoded o_norm eps = 1e-5 matching HF
// OlmoHybridGatedDeltaNet).
func resolveOlmoHybridDeltaNetFields(raw *rawLlamaConfig) (DeltaNetConfig, error) {
	if raw.FullAttentionInterval != nil {
		return DeltaNetConfig{}, fmt.Errorf("full_attention_interval is not implemented for olmo_hybrid")
	}
	convK := optInt(raw.LinearConvKernelDim, 4)
	if convK <= 0 {
		return DeltaNetConfig{}, fmt.Errorf("linear_conv_kernel_dim must be positive, got %d", convK)
	}
	nKHeads := optInt(raw.LinearNumKeyHeads, raw.NumAttentionHeads)
	if nKHeads <= 0 {
		return DeltaNetConfig{}, fmt.Errorf("linear_num_key_heads must be positive, got %d", nKHeads)
	}
	nVHeads := optInt(raw.LinearNumValueHeads, raw.NumAttentionHeads)
	if nVHeads <= 0 || nVHeads%nKHeads != 0 {
		return DeltaNetConfig{}, fmt.Errorf("linear_num_value_heads (%d) must be a positive multiple of linear_num_key_heads (%d)", nVHeads, nKHeads)
	}
	kHeadDim := optInt(raw.LinearKeyHeadDim, int(0.75*float64(raw.HiddenSize)/float64(nKHeads)))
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

// resolveOlmoHybridLayerTypes resolves OlmoHybridConfig's layer_types (default:
// full_attention every 4th layer at i%4==3, with the final layer forced to
// full_attention when num_hidden_layers < 4) and enforces at least one linear
// and one full attention layer.
func resolveOlmoHybridLayerTypes(raw *rawLlamaConfig) ([]string, error) {
	n := raw.NumHiddenLayers
	if raw.SlidingWindow != nil && *raw.SlidingWindow > 0 {
		return nil, fmt.Errorf("sliding_window=%d is not implemented for olmo_hybrid", *raw.SlidingWindow)
	}
	layerTypes := make([]string, n)
	if raw.LayerTypes != nil {
		if len(raw.LayerTypes) != n {
			return nil, fmt.Errorf("layer_types length (%d) != num_hidden_layers (%d)", len(raw.LayerTypes), n)
		}
		copy(layerTypes, raw.LayerTypes)
	} else {
		hasFull := false
		for i := range n {
			if i%4 == 3 {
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
		} else if lt == "full_attention" {
			hasFull = true
		}
	}
	if !hasLinear || !hasFull {
		return nil, fmt.Errorf("olmo_hybrid requires at least one linear_attention and one full_attention layer, got %v", layerTypes)
	}
	return layerTypes, nil
}

// olmoHybridNoPE reports whether an olmo_hybrid config disables RoPE via an
// explicit null rope_parameters.rope_theta (matching OlmoHybridModel.__init__).
func olmoHybridNoPE(raw *rawLlamaConfig) (bool, error) {
	trimmed := bytes.TrimSpace(raw.RopeParameters)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return false, nil
	}
	var m map[string]json.RawMessage
	if err := json.Unmarshal(trimmed, &m); err != nil {
		return false, fmt.Errorf("parse rope_parameters: %w", err)
	}
	thetaRaw, ok := m["rope_theta"]
	if !ok || !bytes.Equal(bytes.TrimSpace(thetaRaw), []byte("null")) {
		return false, nil
	}
	if raw.RopeTheta != nil {
		return false, fmt.Errorf("conflicting rope_theta (%g) and rope_parameters.rope_theta (null)", *raw.RopeTheta)
	}
	return true, nil
}

// resolveDeltaNetLayerTypes resolves per-layer operator types ("linear_attention"
// or "full_attention") from layer_types or full_attention_interval (default 4).
func resolveDeltaNetLayerTypes(raw *rawLlamaConfig) ([]string, error) {
	n := raw.NumHiddenLayers
	if raw.SlidingWindow != nil && *raw.SlidingWindow > 0 {
		return nil, fmt.Errorf("sliding_window=%d is not implemented for %s", *raw.SlidingWindow, raw.ModelType)
	}
	layerTypes := make([]string, n)
	if raw.LayerTypes != nil {
		if len(raw.LayerTypes) != n {
			return nil, fmt.Errorf("layer_types length (%d) != num_hidden_layers (%d)", len(raw.LayerTypes), n)
		}
		copy(layerTypes, raw.LayerTypes)
		return layerTypes, nil
	}
	interval := optInt(raw.FullAttentionInterval, 4)
	if interval <= 0 {
		return nil, fmt.Errorf("full_attention_interval must be positive, got %d", interval)
	}
	for i := range n {
		if (i+1)%interval == 0 {
			layerTypes[i] = "full_attention"
		} else {
			layerTypes[i] = "linear_attention"
		}
	}
	return layerTypes, nil
}

// resolveQwen3NextMoE resolves Qwen3-Next's sparse MoE FFN settings (softmax
// top-k with norm_topk_prob defaulting true, sigmoid-gated shared expert, and
// decoder_sparse_step / mlp_only_layers dense fallback).
func resolveQwen3NextMoE(raw *rawLlamaConfig, isMoE []bool) (MoEConfig, []bool, error) {
	nExp, err := resolveExpertCount(raw.NumExperts, raw.NumLocalExperts, nil, 512)
	if err != nil {
		return MoEConfig{}, nil, err
	}
	topK := optInt(raw.NumExpertsPerTok, 10)
	if err := validateExpertCounts(nExp, topK); err != nil {
		return MoEConfig{}, nil, err
	}
	moeInter := optInt(raw.MoEIntermediateSize, 512)
	if moeInter <= 0 {
		return MoEConfig{}, nil, fmt.Errorf("moe_intermediate_size must be positive, got %d", moeInter)
	}
	sharedInter := optInt(raw.SharedExpertIntermediateSize, 512)
	if sharedInter <= 0 {
		return MoEConfig{}, nil, fmt.Errorf("shared_expert_intermediate_size must be positive, got %d", sharedInter)
	}
	step := optInt(raw.DecoderSparseStep, 1)
	if err := fillSparseStepLayers(isMoE, step, raw.MLPOnlyLayers); err != nil {
		return MoEConfig{}, nil, err
	}
	normTopK := true
	if raw.NormTopKProb != nil {
		normTopK = *raw.NormTopKProb
	}
	return MoEConfig{
		NumExperts:               nExp,
		NumExpertsPerTok:         topK,
		IntermediateSize:         moeInter,
		Router:                   RouterSoftmax,
		NormTopKProb:             normTopK,
		RoutedScalingFactor:      1.0,
		SharedExpertIntermediate: sharedInter,
		SharedExpertGated:        true,
	}, isMoE, nil
}

// resolveQwen35MoeMoE resolves Qwen3.5-MoE's sparse MoE FFN settings: every
// layer is a Qwen3_5MoeSparseMoeBlock with normalized softmax top-k routing
// and a sigmoid-gated shared expert.
func resolveQwen35MoeMoE(raw *rawLlamaConfig, isMoE []bool) (MoEConfig, []bool, error) {
	if raw.NormTopKProb != nil && !*raw.NormTopKProb {
		return MoEConfig{}, nil, fmt.Errorf("norm_topk_prob=false is not implemented for qwen3_5_moe")
	}
	if raw.DecoderSparseStep != nil && *raw.DecoderSparseStep != 1 {
		return MoEConfig{}, nil, fmt.Errorf("decoder_sparse_step=%d is not implemented for qwen3_5_moe (every layer is MoE)", *raw.DecoderSparseStep)
	}
	if len(raw.MLPOnlyLayers) > 0 {
		return MoEConfig{}, nil, fmt.Errorf("mlp_only_layers is not implemented for qwen3_5_moe (every layer is MoE)")
	}
	nExp, err := resolveExpertCount(raw.NumExperts, raw.NumLocalExperts, nil, 256)
	if err != nil {
		return MoEConfig{}, nil, err
	}
	topK := optInt(raw.NumExpertsPerTok, 8)
	if err := validateExpertCounts(nExp, topK); err != nil {
		return MoEConfig{}, nil, err
	}
	moeInter := optInt(raw.MoEIntermediateSize, 512)
	if moeInter <= 0 {
		return MoEConfig{}, nil, fmt.Errorf("moe_intermediate_size must be positive, got %d", moeInter)
	}
	sharedInter := optInt(raw.SharedExpertIntermediateSize, 512)
	if sharedInter <= 0 {
		return MoEConfig{}, nil, fmt.Errorf("shared_expert_intermediate_size must be positive, got %d", sharedInter)
	}
	for i := range isMoE {
		isMoE[i] = true
	}
	return MoEConfig{
		NumExperts:               nExp,
		NumExpertsPerTok:         topK,
		IntermediateSize:         moeInter,
		Router:                   RouterSoftmax,
		NormTopKProb:             true,
		RoutedScalingFactor:      1.0,
		SharedExpertIntermediate: sharedInter,
		SharedExpertGated:        true,
	}, isMoE, nil
}

func rejectDeltaNetOnlyFields(raw *rawLlamaConfig) error {
	switch {
	case raw.FullAttentionInterval != nil:
		return fmt.Errorf("full_attention_interval is only implemented for Gated DeltaNet families, not %q", raw.ModelType)
	case raw.LinearConvKernelDim != nil:
		return fmt.Errorf("linear_conv_kernel_dim is only implemented for Gated DeltaNet families, not %q", raw.ModelType)
	case raw.LinearKeyHeadDim != nil:
		return fmt.Errorf("linear_key_head_dim is only implemented for Gated DeltaNet families, not %q", raw.ModelType)
	case raw.LinearValueHeadDim != nil:
		return fmt.Errorf("linear_value_head_dim is only implemented for Gated DeltaNet families, not %q", raw.ModelType)
	case raw.LinearNumKeyHeads != nil:
		return fmt.Errorf("linear_num_key_heads is only implemented for Gated DeltaNet families, not %q", raw.ModelType)
	case raw.LinearNumValueHeads != nil:
		return fmt.Errorf("linear_num_value_heads is only implemented for Gated DeltaNet families, not %q", raw.ModelType)
	case raw.LinearAllowNegEigval != nil:
		return fmt.Errorf("linear_allow_neg_eigval is only implemented for olmo_hybrid and olmicro, not %q", raw.ModelType)
	default:
		return nil
	}
}
