// Config types and MoE resolution for C3 sparse MoE decoder families:
// mixtral, qwen2_moe, qwen3_moe, glm4_moe, flint, llama4 (and llama4_text),
// and laguna.

package config

import (
	"fmt"
	"math"
)

// RouterKind selects the gating score function in sparse MoE layers.
type RouterKind int

const (
	// RouterNone disables sparse MoE routing (dense decoder).
	RouterNone RouterKind = iota
	// RouterSoftmax applies softmax over all experts, then selects top-k
	// (Mixtral, Qwen2-MoE, Qwen3-MoE).
	RouterSoftmax
	// RouterSigmoid applies sigmoid over expert logits, with optional correction
	// bias and group limiting, then selects top-k (GLM-4-MoE, Flint, Llama 4, Laguna).
	RouterSigmoid
)

// AttnGateAct selects the activation for the attention output gate (g_proj).
type AttnGateAct int

const (
	// AttnGateNone disables attention output gating.
	AttnGateNone AttnGateAct = iota
	// AttnGateSigmoid applies sigmoid(g_proj(h)) per head (Spark 2.5).
	AttnGateSigmoid
	// AttnGateSoftplus applies softplus(g_proj(h)) per head or per element (Laguna).
	AttnGateSoftplus
)

// MoEConfig holds the resolved Mixture-of-Experts hyperparameters for sparse
// MoE decoders (zero value for dense decoders).
type MoEConfig struct {
	NumExperts               int
	NumExpertsPerTok         int
	IntermediateSize         int // per-expert MLP intermediate size
	LatentSize               int // > 0 enables Nemotron-H fc1/fc2 MoE latent bottleneck
	Router                   RouterKind
	NormTopKProb             bool    // renormalize selected top-k weights to sum to 1
	NormTopKEps              float64 // denominator epsilon for top-k renormalization (1e-20 for glm4_moe)
	TopKBeforeActivation     bool    // select top-k on raw logits before sigmoid (Llama 4)
	RouterWeightOnInput      bool    // multiply expert input by router weight instead of output (Llama 4)
	RoutedScalingFactor      float64 // scalar applied to routed expert weights/output (default 1.0)
	RouterLogitSoftcap       float64 // > 0 applies cap*tanh(logit/cap) before sigmoid (Laguna)
	HasCorrectionBias        bool    // adds e_score_correction_bias during top-k selection only (GLM-4-MoE, Laguna, DeepSeek V3, Kimi K2)
	NumGroups                int     // group-limited top-k group count (<= 1 means no group limit)
	TopKGroup                int     // number of groups kept when NumGroups > 1
	GroupTopK                int     // experts summed per group to score groups (1 = max for DeepSeek V2; 0 or 2 = top-2 sum for GLM-4-MoE / DeepSeek V3 / Kimi K2)
	SharedExpertIntermediate int     // > 0 enables a shared SwiGLU expert
	SharedExpertGated        bool    // sigmoid-gated shared expert (Qwen2-MoE) vs ungated (GLM-4-MoE, Flint, Llama 4, Laguna)
}

func isMoEModelType(modelType string) bool {
	switch modelType {
	case "mixtral", "qwen2_moe", "qwen3_moe", "qwen3_vl_moe", "glm4_moe", "minicpm5_moe", "flint", "llama4", "laguna",
		"deepseek_v2", "deepseek_v3", "kimi_k2", "granitemoehybrid", "nemotron_h", "qwen3_next", "qwen3_5_moe", "bailing_hybrid",
		"granitemoe", "olmoe", "dots1", "hunyuan_v1_moe":
		return true
	default:
		return false
	}
}

// resolveMoEConfig validates and resolves MoE routing, expert dimensions,
// shared-expert settings, and per-layer MoE vs dense masks for C3 families,
// rejecting MoE-only fields on non-MoE families by name.
func resolveMoEConfig(raw *rawLlamaConfig) (MoEConfig, []bool, error) {
	if raw.ModelType == "gemma4" {
		return resolveGemma4MoE(raw)
	}
	if !isMoEModelType(raw.ModelType) {
		if err := rejectMoEOnlyFields(raw); err != nil {
			return MoEConfig{}, nil, err
		}
		return MoEConfig{}, make([]bool, raw.NumHiddenLayers), nil
	}
	if err := rejectCrossMoEFields(raw); err != nil {
		return MoEConfig{}, nil, err
	}

	n := raw.NumHiddenLayers
	isMoE := make([]bool, n)

	switch raw.ModelType {
	case "mixtral":
		return resolveMixtralMoE(raw, isMoE)
	case "qwen2_moe":
		return resolveQwen2MoE(raw, isMoE)
	case "qwen3_moe", "qwen3_vl_moe":
		return resolveQwen3MoE(raw, isMoE)
	case "glm4_moe", "minicpm5_moe":
		return resolveGLM4MoE(raw, isMoE)
	case "flint":
		return resolveFlintMoE(raw, isMoE)
	case "llama4":
		return resolveLlama4MoE(raw, isMoE)
	case "laguna":
		return resolveLagunaMoE(raw, isMoE)
	case "deepseek_v2":
		return resolveDeepSeekV2MoE(raw, isMoE)
	case "deepseek_v3", "kimi_k2":
		return resolveDeepSeekV3MoE(raw, isMoE)
	case "granitemoehybrid":
		return resolveGraniteMoeHybridMoE(raw, isMoE)
	case "nemotron_h":
		return resolveNemotronHMoE(raw, isMoE)
	case "qwen3_next":
		return resolveQwen3NextMoE(raw, isMoE)
	case "qwen3_5_moe":
		return resolveQwen35MoeMoE(raw, isMoE)
	case "bailing_hybrid":
		return resolveBailingHybridMoE(raw, isMoE)
	case "granitemoe":
		return resolveGraniteMoeMoE(raw, isMoE)
	case "olmoe":
		return resolveOlmoeMoE(raw, isMoE)
	case "dots1":
		return resolveDots1MoE(raw, isMoE)
	case "hunyuan_v1_moe":
		return resolveHunYuanMoE(raw, isMoE)
	default:
		return MoEConfig{}, nil, fmt.Errorf("unsupported MoE model_type %q", raw.ModelType)
	}
}

func resolveMixtralMoE(raw *rawLlamaConfig, isMoE []bool) (MoEConfig, []bool, error) {
	if raw.MoEIntermediateSize != nil {
		return MoEConfig{}, nil, fmt.Errorf("moe_intermediate_size is not used by mixtral")
	}
	if raw.SharedExpertIntermediateSize != nil {
		return MoEConfig{}, nil, fmt.Errorf("shared_expert_intermediate_size is not implemented for mixtral")
	}
	if raw.NormTopKProb != nil && !*raw.NormTopKProb {
		return MoEConfig{}, nil, fmt.Errorf("norm_topk_prob=false is not implemented for mixtral")
	}
	if raw.DecoderSparseStep != nil || len(raw.MLPOnlyLayers) > 0 {
		return MoEConfig{}, nil, fmt.Errorf("decoder_sparse_step/mlp_only_layers is not implemented for mixtral")
	}
	nExp, err := resolveExpertCount(raw.NumLocalExperts, raw.NumExperts, nil, 8)
	if err != nil {
		return MoEConfig{}, nil, err
	}
	topK := optInt(raw.NumExpertsPerTok, 2)
	if err := validateExpertCounts(nExp, topK); err != nil {
		return MoEConfig{}, nil, err
	}
	for i := range isMoE {
		isMoE[i] = true
	}
	return MoEConfig{
		NumExperts:          nExp,
		NumExpertsPerTok:    topK,
		IntermediateSize:    raw.IntermediateSize,
		Router:              RouterSoftmax,
		NormTopKProb:        true,
		RoutedScalingFactor: 1.0,
	}, isMoE, nil
}

func resolveQwen2MoE(raw *rawLlamaConfig, isMoE []bool) (MoEConfig, []bool, error) {
	nExp, err := resolveExpertCount(raw.NumExperts, raw.NumLocalExperts, nil, 60)
	if err != nil {
		return MoEConfig{}, nil, err
	}
	topK := optInt(raw.NumExpertsPerTok, 4)
	if err := validateExpertCounts(nExp, topK); err != nil {
		return MoEConfig{}, nil, err
	}
	moeInter := optInt(raw.MoEIntermediateSize, 1408)
	if moeInter <= 0 {
		return MoEConfig{}, nil, fmt.Errorf("moe_intermediate_size must be positive, got %d", moeInter)
	}
	sharedInter := optInt(raw.SharedExpertIntermediateSize, 5632)
	if sharedInter <= 0 {
		return MoEConfig{}, nil, fmt.Errorf("shared_expert_intermediate_size must be positive, got %d", sharedInter)
	}
	step := optInt(raw.DecoderSparseStep, 1)
	if err := fillSparseStepLayers(isMoE, step, raw.MLPOnlyLayers); err != nil {
		return MoEConfig{}, nil, err
	}
	return MoEConfig{
		NumExperts:               nExp,
		NumExpertsPerTok:         topK,
		IntermediateSize:         moeInter,
		Router:                   RouterSoftmax,
		NormTopKProb:             raw.NormTopKProb != nil && *raw.NormTopKProb,
		RoutedScalingFactor:      1.0,
		SharedExpertIntermediate: sharedInter,
		SharedExpertGated:        true,
	}, isMoE, nil
}

func resolveQwen3MoE(raw *rawLlamaConfig, isMoE []bool) (MoEConfig, []bool, error) {
	if raw.SharedExpertIntermediateSize != nil {
		return MoEConfig{}, nil, fmt.Errorf("shared_expert_intermediate_size is not implemented for qwen3_moe")
	}
	nExp, err := resolveExpertCount(raw.NumExperts, raw.NumLocalExperts, nil, 128)
	if err != nil {
		return MoEConfig{}, nil, err
	}
	topK := optInt(raw.NumExpertsPerTok, 8)
	if err := validateExpertCounts(nExp, topK); err != nil {
		return MoEConfig{}, nil, err
	}
	moeInter := optInt(raw.MoEIntermediateSize, 768)
	if moeInter <= 0 {
		return MoEConfig{}, nil, fmt.Errorf("moe_intermediate_size must be positive, got %d", moeInter)
	}
	step := optInt(raw.DecoderSparseStep, 1)
	if err := fillSparseStepLayers(isMoE, step, raw.MLPOnlyLayers); err != nil {
		return MoEConfig{}, nil, err
	}
	return MoEConfig{
		NumExperts:          nExp,
		NumExpertsPerTok:    topK,
		IntermediateSize:    moeInter,
		Router:              RouterSoftmax,
		NormTopKProb:        raw.NormTopKProb != nil && *raw.NormTopKProb,
		RoutedScalingFactor: 1.0,
	}, isMoE, nil
}

func resolveGLM4MoE(raw *rawLlamaConfig, isMoE []bool) (MoEConfig, []bool, error) {
	if raw.SharedExpertIntermediateSize != nil {
		return MoEConfig{}, nil, fmt.Errorf("shared_expert_intermediate_size is not used by glm4_moe (use n_shared_experts)")
	}
	if raw.DecoderSparseStep != nil || len(raw.MLPOnlyLayers) > 0 {
		return MoEConfig{}, nil, fmt.Errorf("decoder_sparse_step/mlp_only_layers is not used by glm4_moe (use first_k_dense_replace)")
	}
	nExp, err := resolveExpertCount(raw.NRoutedExperts, raw.NumLocalExperts, raw.NumExperts, 128)
	if err != nil {
		return MoEConfig{}, nil, err
	}
	topK := optInt(raw.NumExpertsPerTok, 8)
	if err := validateExpertCounts(nExp, topK); err != nil {
		return MoEConfig{}, nil, err
	}
	moeInter := optInt(raw.MoEIntermediateSize, 1408)
	if moeInter <= 0 {
		return MoEConfig{}, nil, fmt.Errorf("moe_intermediate_size must be positive, got %d", moeInter)
	}
	nShared := optInt(raw.NSharedExperts, 1)
	if nShared < 0 {
		return MoEConfig{}, nil, fmt.Errorf("n_shared_experts must be non-negative, got %d", nShared)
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
		return MoEConfig{}, nil, fmt.Errorf("n_group (%d) must positively divide n_routed_experts (%d)", nGroup, nExp)
	}
	if nExp/nGroup < 2 {
		return MoEConfig{}, nil, fmt.Errorf("n_routed_experts/n_group (%d/%d) must be >= 2 for group top-2 scoring", nExp, nGroup)
	}
	if topKGroup <= 0 || topKGroup > nGroup {
		return MoEConfig{}, nil, fmt.Errorf("topk_group (%d) must be in [1, n_group=%d]", topKGroup, nGroup)
	}
	if topK > topKGroup*(nExp/nGroup) {
		return MoEConfig{}, nil, fmt.Errorf("num_experts_per_tok (%d) exceeds experts available in topk_group*group_size (%d)", topK, topKGroup*(nExp/nGroup))
	}
	normTopK := true
	if raw.NormTopKProb != nil {
		normTopK = *raw.NormTopKProb
	}
	routedScale := 1.0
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
		SharedExpertIntermediate: moeInter * nShared,
	}, isMoE, nil
}

func resolveFlintMoE(raw *rawLlamaConfig, isMoE []bool) (MoEConfig, []bool, error) {
	if raw.RouterScoreFunction != "" && raw.RouterScoreFunction != "sigmoid" {
		return MoEConfig{}, nil, fmt.Errorf("router_score_function=%q is not implemented for flint (only sigmoid)", raw.RouterScoreFunction)
	}
	if raw.RouterExpertBias != nil && *raw.RouterExpertBias {
		return MoEConfig{}, nil, fmt.Errorf("router_expert_bias=true is not implemented for flint")
	}
	if raw.AttentionSink != nil && !*raw.AttentionSink {
		return MoEConfig{}, nil, fmt.Errorf("attention_sink=false is not implemented for flint")
	}
	if raw.SoftmaxType != "" && raw.SoftmaxType != "learnable" {
		return MoEConfig{}, nil, fmt.Errorf("softmax_type=%q is not implemented for flint (only learnable)", raw.SoftmaxType)
	}
	nExp, err := resolveExpertCount(raw.NumExperts, raw.NumLocalExperts, nil, 256)
	if err != nil {
		return MoEConfig{}, nil, err
	}
	topK := optInt(raw.NumExpertsPerTok, 6)
	if err := validateExpertCounts(nExp, topK); err != nil {
		return MoEConfig{}, nil, err
	}
	moeInter := optInt(raw.MoEIntermediateSize, 512)
	if moeInter <= 0 {
		return MoEConfig{}, nil, fmt.Errorf("moe_intermediate_size must be positive, got %d", moeInter)
	}
	sharedInter := optInt(raw.SharedExpertIntermediateSize, 1024)
	if sharedInter <= 0 {
		return MoEConfig{}, nil, fmt.Errorf("shared_expert_intermediate_size must be positive, got %d", sharedInter)
	}
	mlpOnly := raw.MLPOnlyLayers
	if mlpOnly == nil {
		// FlintConfig.__post_init__ defaults mlp_only_layers to [0, 1].
		mlpOnly = []int{0, 1}
	}
	step := optInt(raw.DecoderSparseStep, 1)
	if err := fillSparseStepLayers(isMoE, step, mlpOnly); err != nil {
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
		Router:                   RouterSigmoid,
		NormTopKProb:             normTopK,
		RoutedScalingFactor:      1.0,
		SharedExpertIntermediate: sharedInter,
	}, isMoE, nil
}

func resolveLlama4MoE(raw *rawLlamaConfig, isMoE []bool) (MoEConfig, []bool, error) {
	if raw.MoEIntermediateSize != nil {
		return MoEConfig{}, nil, fmt.Errorf("moe_intermediate_size is not used by llama4 (use intermediate_size)")
	}
	if raw.SharedExpertIntermediateSize != nil {
		return MoEConfig{}, nil, fmt.Errorf("shared_expert_intermediate_size is not used by llama4")
	}
	if raw.NormTopKProb != nil && *raw.NormTopKProb {
		return MoEConfig{}, nil, fmt.Errorf("norm_topk_prob=true is not implemented for llama4")
	}
	if raw.DecoderSparseStep != nil || len(raw.MLPOnlyLayers) > 0 {
		return MoEConfig{}, nil, fmt.Errorf("decoder_sparse_step/mlp_only_layers is not used by llama4 (use moe_layers/interleave_moe_layer_step)")
	}
	nExp, err := resolveExpertCount(raw.NumLocalExperts, raw.NumExperts, nil, 16)
	if err != nil {
		return MoEConfig{}, nil, err
	}
	topK := optInt(raw.NumExpertsPerTok, 1)
	if err := validateExpertCounts(nExp, topK); err != nil {
		return MoEConfig{}, nil, err
	}
	n := len(isMoE)
	if raw.MoELayers != nil {
		for _, idx := range raw.MoELayers {
			if idx < 0 || idx >= n {
				return MoEConfig{}, nil, fmt.Errorf("moe_layers contains out-of-range layer %d (num_hidden_layers=%d)", idx, n)
			}
			isMoE[idx] = true
		}
	} else {
		step := optInt(raw.InterleaveMoELayerStep, 1)
		if step <= 0 {
			return MoEConfig{}, nil, fmt.Errorf("interleave_moe_layer_step must be positive, got %d", step)
		}
		for i := step - 1; i < n; i += step {
			isMoE[i] = true
		}
	}
	// In Llama4TextConfig, intermediate_size is the MoE routed+shared expert
	// width and intermediate_size_mlp is the dense layer width.
	moeInter := raw.IntermediateSize
	return MoEConfig{
		NumExperts:               nExp,
		NumExpertsPerTok:         topK,
		IntermediateSize:         moeInter,
		Router:                   RouterSigmoid,
		TopKBeforeActivation:     true,
		RouterWeightOnInput:      true,
		RoutedScalingFactor:      1.0,
		SharedExpertIntermediate: moeInter,
	}, isMoE, nil
}

func resolveLagunaMoE(raw *rawLlamaConfig, isMoE []bool) (MoEConfig, []bool, error) {
	if raw.MoEApplyRouterWeightOnInput != nil && *raw.MoEApplyRouterWeightOnInput {
		return MoEConfig{}, nil, fmt.Errorf("moe_apply_router_weight_on_input=true is not implemented for laguna")
	}
	if raw.SWAAttentionSinkEnabled != nil && *raw.SWAAttentionSinkEnabled {
		return MoEConfig{}, nil, fmt.Errorf("swa_attention_sink_enabled=true is not implemented for laguna")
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
	n := len(isMoE)
	if len(raw.MLPLayerTypes) > 0 {
		if len(raw.MLPLayerTypes) != n {
			return MoEConfig{}, nil, fmt.Errorf("mlp_layer_types length (%d) != num_hidden_layers (%d)", len(raw.MLPLayerTypes), n)
		}
		for i, mt := range raw.MLPLayerTypes {
			switch mt {
			case "sparse":
				isMoE[i] = true
			case "dense":
				isMoE[i] = false
			default:
				return MoEConfig{}, nil, fmt.Errorf("mlp_layer_types[%d] = %q is not implemented (want dense or sparse)", i, mt)
			}
		}
	} else {
		// LagunaConfig defaults to layer 0 dense, remaining layers sparse.
		for i := 1; i < n; i++ {
			isMoE[i] = true
		}
	}
	routedScale := 1.0
	if raw.MoERoutedScalingFactor != nil {
		routedScale = *raw.MoERoutedScalingFactor
	}
	if math.IsNaN(routedScale) || math.IsInf(routedScale, 0) || routedScale <= 0 {
		return MoEConfig{}, nil, fmt.Errorf("moe_routed_scaling_factor must be a positive finite number, got %g", routedScale)
	}
	var softcap float64
	if raw.MoERouterLogitSoftcapping != nil {
		softcap = *raw.MoERouterLogitSoftcapping
		if math.IsNaN(softcap) || math.IsInf(softcap, 0) || softcap < 0 {
			return MoEConfig{}, nil, fmt.Errorf("moe_router_logit_softcapping must be finite and non-negative, got %g", softcap)
		}
	}
	normTopK := true
	if raw.NormTopKProb != nil {
		normTopK = *raw.NormTopKProb
	}
	return MoEConfig{
		NumExperts:               nExp,
		NumExpertsPerTok:         topK,
		IntermediateSize:         moeInter,
		Router:                   RouterSigmoid,
		NormTopKProb:             normTopK,
		RoutedScalingFactor:      routedScale,
		RouterLogitSoftcap:       softcap,
		HasCorrectionBias:        true,
		SharedExpertIntermediate: sharedInter,
	}, isMoE, nil
}
