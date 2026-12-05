// Config resolution and validation for C8 Kimi Delta Attention + MLA hybrid
// decoders (model_type "bailing_hybrid").

package config

import (
	"fmt"
	"math"
)

// KDAConfig holds the resolved Kimi Delta Attention hyperparameters for
// bailing_hybrid decoders (zero value for non-KDA decoders).
type KDAConfig struct {
	HeadDim        int     // per-head KDA width (head_dim or hidden_size / num_attention_heads)
	ConvKernelSize int     // per-stream depthwise causal conv1d width (short_conv_kernel_size, >= 1)
	LowerBound     float64 // log-space decay lower bound (< 0, e.g. -5.0)
}

// dropBailingHybridUnusedFields clears three settings the released bailing_hybrid
// config carries that its modeling code does not use: use_qk_norm (never read),
// use_bias=false (never read) and partial_rotary_factor (overwritten with 1.0).
func dropBailingHybridUnusedFields(raw *rawLlamaConfig) error {
	if raw.ModelType != "bailing_hybrid" {
		return nil
	}
	if raw.UseBias != nil && *raw.UseBias {
		return fmt.Errorf("use_bias=true is not implemented for bailing_hybrid")
	}
	if p := raw.PartialRotaryFactor; p != nil && *p != 0.5 && *p != 1.0 {
		return fmt.Errorf("partial_rotary_factor=%g is not implemented for bailing_hybrid (only 0.5 or 1, which its modeling code ignores)", *p)
	}
	raw.UseQKNorm, raw.UseBias, raw.PartialRotaryFactor = nil, nil, nil
	return nil
}

// resolveBailingHybridFields validates bailing_hybrid-specific KDA fields and
// rejects them by name on every other family.
func resolveBailingHybridFields(raw *rawLlamaConfig) (KDAConfig, error) {
	if raw.ModelType != "bailing_hybrid" {
		return KDAConfig{}, rejectBailingHybridOnlyFields(raw)
	}

	if raw.NoKDALoRA != nil && !*raw.NoKDALoRA {
		return KDAConfig{}, fmt.Errorf("no_kda_lora=false is not implemented for bailing_hybrid")
	}
	if raw.KDASafeGate != nil && !*raw.KDASafeGate {
		return KDAConfig{}, fmt.Errorf("kda_safe_gate=false is not implemented for bailing_hybrid")
	}

	groupSize := optInt(raw.LayerGroupSize, 4)
	if groupSize <= 0 {
		return KDAConfig{}, fmt.Errorf("layer_group_size must be positive, got %d", groupSize)
	}

	convKernel := optInt(raw.ShortConvKernelSize, 4)
	if convKernel <= 0 {
		return KDAConfig{}, fmt.Errorf("short_conv_kernel_size must be positive, got %d", convKernel)
	}

	lowerBound := -5.0
	if raw.KDALowerBound != nil {
		lowerBound = *raw.KDALowerBound
	}
	if math.IsNaN(lowerBound) || math.IsInf(lowerBound, 0) || lowerBound >= 0 {
		return KDAConfig{}, fmt.Errorf("kda_lower_bound must be a negative finite number, got %g", lowerBound)
	}

	kdaHeadDim := raw.HeadDim
	if kdaHeadDim < 0 {
		return KDAConfig{}, fmt.Errorf("head_dim must be positive, got %d", kdaHeadDim)
	}
	if kdaHeadDim == 0 && raw.HiddenSize > 0 && raw.NumAttentionHeads > 0 {
		if raw.HiddenSize%raw.NumAttentionHeads != 0 {
			return KDAConfig{}, fmt.Errorf("hidden_size (%d) not divisible by num_attention_heads (%d) and head_dim omitted", raw.HiddenSize, raw.NumAttentionHeads)
		}
		kdaHeadDim = raw.HiddenSize / raw.NumAttentionHeads
	}

	return KDAConfig{
		HeadDim:        kdaHeadDim,
		ConvKernelSize: convKernel,
		LowerBound:     lowerBound,
	}, nil
}

// resolveBailingHybridMoE resolves bailing_hybrid's DeepSeek-V3-style sigmoid
// MoE router:
//   - first_k_dense_replace (default 1)
//   - sigmoid + expert_bias + group top-2 limited routing (noaux_tc)
//   - renormalization over top-k with eps=1e-20 when top_k > 1
//   - routed_scaling_factor (default 2.5)
//   - ungated shared experts with width moe_shared_expert_intermediate_size * num_shared_experts
func resolveBailingHybridMoE(raw *rawLlamaConfig, isMoE []bool) (MoEConfig, []bool, error) {
	if raw.SharedExpertIntermediateSize != nil {
		return MoEConfig{}, nil, fmt.Errorf("shared_expert_intermediate_size is not used by bailing_hybrid (use moe_shared_expert_intermediate_size)")
	}
	if raw.DecoderSparseStep != nil || len(raw.MLPOnlyLayers) > 0 {
		return MoEConfig{}, nil, fmt.Errorf("decoder_sparse_step/mlp_only_layers is not used by bailing_hybrid (use first_k_dense_replace)")
	}
	if raw.MoELayerFreq != nil && *raw.MoELayerFreq != 1 {
		return MoEConfig{}, nil, fmt.Errorf("moe_layer_freq=%d is not implemented for bailing_hybrid (only 1)", *raw.MoELayerFreq)
	}
	if raw.ScoringFunc != "" && raw.ScoringFunc != "sigmoid" {
		return MoEConfig{}, nil, fmt.Errorf("scoring_func=%q is not implemented for bailing_hybrid (only sigmoid)", raw.ScoringFunc)
	}
	if raw.TopKMethod != "" && raw.TopKMethod != "noaux_tc" {
		return MoEConfig{}, nil, fmt.Errorf("topk_method=%q is not implemented for bailing_hybrid (only noaux_tc)", raw.TopKMethod)
	}

	nExp, err := resolveExpertCount(raw.NRoutedExperts, raw.NumLocalExperts, raw.NumExperts, 256)
	if err != nil {
		return MoEConfig{}, nil, err
	}
	topK := optInt(raw.NumExpertsPerTok, 8)
	if err := validateExpertCounts(nExp, topK); err != nil {
		return MoEConfig{}, nil, err
	}
	moeInter := optInt(raw.MoEIntermediateSize, 2048)
	if moeInter <= 0 {
		return MoEConfig{}, nil, fmt.Errorf("moe_intermediate_size must be positive, got %d", moeInter)
	}

	nShared, err := resolveExpertCount(raw.NumSharedExperts, raw.NSharedExperts, nil, 1)
	if err != nil {
		return MoEConfig{}, nil, err
	}
	if nShared < 0 {
		return MoEConfig{}, nil, fmt.Errorf("num_shared_experts must be non-negative, got %d", nShared)
	}
	sharedInter := optInt(raw.MoESharedExpertIntermediateSize, moeInter)
	if sharedInter <= 0 {
		return MoEConfig{}, nil, fmt.Errorf("moe_shared_expert_intermediate_size must be positive, got %d", sharedInter)
	}

	n := len(isMoE)
	firstK := optInt(raw.FirstKDenseReplace, 1)
	if firstK < 0 || firstK > n {
		return MoEConfig{}, nil, fmt.Errorf("first_k_dense_replace (%d) out of range [0, %d]", firstK, n)
	}
	for i := firstK; i < n; i++ {
		isMoE[i] = true
	}

	nGroup := optInt(raw.NGroup, 1)
	topKGroup := optInt(raw.TopKGroup, 1)
	if nGroup <= 0 || nExp%nGroup != 0 {
		return MoEConfig{}, nil, fmt.Errorf("n_group (%d) must positively divide num_experts (%d)", nGroup, nExp)
	}
	if nGroup > 1 && nExp/nGroup < 2 {
		return MoEConfig{}, nil, fmt.Errorf("num_experts/n_group (%d/%d) must be >= 2 for group top-2 scoring", nExp, nGroup)
	}
	if topKGroup <= 0 || topKGroup > nGroup {
		return MoEConfig{}, nil, fmt.Errorf("topk_group (%d) must be in [1, n_group=%d]", topKGroup, nGroup)
	}
	if topK > topKGroup*(nExp/nGroup) {
		return MoEConfig{}, nil, fmt.Errorf("num_experts_per_tok (%d) exceeds experts available in topk_group*group_size (%d)", topK, topKGroup*(nExp/nGroup))
	}

	// BailingMoeV3Gate renormalizes top-k weights only when top_k > 1.
	normTopK := topK > 1
	if raw.NormTopKProb != nil {
		normTopK = *raw.NormTopKProb
	}

	routedScale := 2.5
	if raw.RoutedScalingFactor != nil {
		routedScale = *raw.RoutedScalingFactor
	}
	if math.IsNaN(routedScale) || math.IsInf(routedScale, 0) || routedScale <= 0 {
		return MoEConfig{}, nil, fmt.Errorf("routed_scaling_factor must be a positive finite number, got %g", routedScale)
	}

	return MoEConfig{
		NumExperts:               nExp,
		NumExpertsPerTok:         topK,
		IntermediateSize:         moeInter,
		Router:                   RouterSigmoid,
		NormTopKProb:             normTopK,
		NormTopKEps:              1e-20,
		RoutedScalingFactor:      routedScale,
		HasCorrectionBias:        true,
		NumGroups:                nGroup,
		TopKGroup:                topKGroup,
		GroupTopK:                2,
		SharedExpertIntermediate: sharedInter * nShared,
	}, isMoE, nil
}

func rejectBailingHybridOnlyFields(raw *rawLlamaConfig) error {
	switch {
	case raw.LayerGroupSize != nil:
		return fmt.Errorf("layer_group_size is only implemented for bailing_hybrid, not %q", raw.ModelType)
	case raw.ShortConvKernelSize != nil:
		return fmt.Errorf("short_conv_kernel_size is only implemented for bailing_hybrid, not %q", raw.ModelType)
	case raw.NoKDALoRA != nil:
		return fmt.Errorf("no_kda_lora is only implemented for bailing_hybrid, not %q", raw.ModelType)
	case raw.KDASafeGate != nil:
		return fmt.Errorf("kda_safe_gate is only implemented for bailing_hybrid, not %q", raw.ModelType)
	case raw.KDALowerBound != nil:
		return fmt.Errorf("kda_lower_bound is only implemented for bailing_hybrid, not %q", raw.ModelType)
	case raw.GatedAttnProjGranularityType != "":
		return fmt.Errorf("gated_attention_proj_granularity_type is only implemented for bailing_hybrid, not %q", raw.ModelType)
	case raw.NumSharedExperts != nil:
		return fmt.Errorf("num_shared_experts is only implemented for bailing_hybrid, not %q", raw.ModelType)
	case raw.MoESharedExpertIntermediateSize != nil && raw.ModelType != "nemotron_h":
		return fmt.Errorf("moe_shared_expert_intermediate_size is only implemented for bailing_hybrid and nemotron_h, not %q", raw.ModelType)
	default:
		return nil
	}
}
