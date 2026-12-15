// Field-rejection and expert-count validation helpers for C3 sparse MoE decoders.

package config

import (
	"bytes"
	"encoding/json"
	"fmt"
	"slices"
)

func rejectCrossMoEFields(raw *rawLlamaConfig) error {
	isDeepSeekStyle := raw.ModelType == "glm4_moe" || raw.ModelType == "minicpm5_moe" || raw.ModelType == "deepseek_v2" || raw.ModelType == "deepseek_v3" || raw.ModelType == "kimi_k2" || raw.ModelType == "bailing_hybrid" || raw.ModelType == "dots1"
	isGroupSigmoidMoE := isDeepSeekStyle || raw.ModelType == "nemotron_h"
	if !isDeepSeekStyle && raw.FirstKDenseReplace != nil {
		return fmt.Errorf("first_k_dense_replace is only implemented for glm4_moe, deepseek_v2, deepseek_v3, kimi_k2, bailing_hybrid, and dots1, not %q", raw.ModelType)
	}
	if !isGroupSigmoidMoE {
		switch {
		case raw.NSharedExperts != nil:
			return fmt.Errorf("n_shared_experts is only implemented for glm4_moe, deepseek_v2, deepseek_v3, kimi_k2, bailing_hybrid, dots1, and nemotron_h, not %q", raw.ModelType)
		case raw.NRoutedExperts != nil:
			return fmt.Errorf("n_routed_experts is only implemented for glm4_moe, deepseek_v2, deepseek_v3, kimi_k2, bailing_hybrid, dots1, and nemotron_h, not %q", raw.ModelType)
		case raw.NGroup != nil:
			return fmt.Errorf("n_group is only implemented for glm4_moe, deepseek_v2, deepseek_v3, kimi_k2, bailing_hybrid, dots1, and nemotron_h, not %q", raw.ModelType)
		case raw.TopKGroup != nil:
			return fmt.Errorf("topk_group is only implemented for glm4_moe, deepseek_v2, deepseek_v3, kimi_k2, bailing_hybrid, dots1, and nemotron_h, not %q", raw.ModelType)
		case raw.RoutedScalingFactor != nil:
			return fmt.Errorf("routed_scaling_factor is only implemented for glm4_moe, deepseek_v2, deepseek_v3, kimi_k2, bailing_hybrid, dots1, and nemotron_h, not %q", raw.ModelType)
		}
	}
	if raw.ModelType != "glm4_moe" && raw.ModelType != "deepseek_v3" && raw.ModelType != "kimi_k2" && raw.ModelType != "bailing_hybrid" {
		if raw.NumMTPLayers != nil {
			return fmt.Errorf("num_mtp_layers is only supported for glm4_moe, deepseek_v3, kimi_k2, and bailing_hybrid, not %q", raw.ModelType)
		}
		if raw.NumNextnPredictLayers != nil && raw.ModelType != "nemotron_h" {
			return fmt.Errorf("num_nextn_predict_layers is only supported for glm4_moe, deepseek_v3, kimi_k2, bailing_hybrid, and nemotron_h, not %q", raw.ModelType)
		}
	}
	if raw.ModelType != "llama4" {
		switch {
		case raw.IntermediateSizeMLP != nil:
			return fmt.Errorf("intermediate_size_mlp is only implemented for llama4, not %q", raw.ModelType)
		case raw.MoELayers != nil:
			return fmt.Errorf("moe_layers is only implemented for llama4, not %q", raw.ModelType)
		case raw.InterleaveMoELayerStep != nil:
			return fmt.Errorf("interleave_moe_layer_step is only implemented for llama4, not %q", raw.ModelType)
		case raw.AttentionChunkSize != nil:
			return fmt.Errorf("attention_chunk_size is only implemented for llama4, not %q", raw.ModelType)
		case raw.AttnTemperatureTuning != nil:
			return fmt.Errorf("attn_temperature_tuning is only implemented for llama4, not %q", raw.ModelType)
		case raw.FloorScale != nil:
			return fmt.Errorf("floor_scale is only implemented for llama4, not %q", raw.ModelType)
		case raw.AttnScale != nil:
			return fmt.Errorf("attn_scale is only implemented for llama4, not %q", raw.ModelType)
		}
	}
	if raw.ModelType != "flint" {
		switch {
		case raw.AttentionSink != nil:
			return fmt.Errorf("attention_sink is only implemented for flint, not %q", raw.ModelType)
		case raw.SoftmaxType != "":
			return fmt.Errorf("softmax_type is only implemented for flint, not %q", raw.ModelType)
		case raw.RouterScoreFunction != "":
			return fmt.Errorf("router_score_function is only implemented for flint, not %q", raw.ModelType)
		case raw.RouterExpertBias != nil:
			return fmt.Errorf("router_expert_bias is only implemented for flint, not %q", raw.ModelType)
		case len(raw.NoRopeLayerIndices) > 0:
			return fmt.Errorf("no_rope_layer_indices is only implemented for flint, not %q", raw.ModelType)
		}
	}
	if raw.ModelType != "laguna" {
		switch {
		case len(raw.MLPLayerTypes) > 0:
			return fmt.Errorf("mlp_layer_types is only implemented for laguna, not %q", raw.ModelType)
		case raw.MoERoutedScalingFactor != nil:
			return fmt.Errorf("moe_routed_scaling_factor is only implemented for laguna, not %q", raw.ModelType)
		case raw.MoEApplyRouterWeightOnInput != nil:
			return fmt.Errorf("moe_apply_router_weight_on_input is only implemented for laguna, not %q", raw.ModelType)
		case raw.MoERouterLogitSoftcapping != nil:
			return fmt.Errorf("moe_router_logit_softcapping is only implemented for laguna, not %q", raw.ModelType)
		case len(raw.NumAttentionHeadsPerLayer) > 0:
			return fmt.Errorf("num_attention_heads_per_layer is only implemented for laguna, not %q", raw.ModelType)
		case hasJSONValue(raw.Gating):
			return fmt.Errorf("gating is only implemented for laguna, not %q", raw.ModelType)
		case len(raw.GatingTypes) > 0:
			return fmt.Errorf("gating_types is only implemented for laguna, not %q", raw.ModelType)
		case raw.SWAAttentionSinkEnabled != nil:
			return fmt.Errorf("swa_attention_sink_enabled is only implemented for laguna, not %q", raw.ModelType)
		case raw.SWARopeParameters != nil:
			return fmt.Errorf("swa_rope_parameters is only implemented for laguna, not %q", raw.ModelType)
		}
	}
	if raw.ModelType != "qwen2_moe" && raw.ModelType != "laguna" && raw.QKVBias != nil {
		return fmt.Errorf("qkv_bias is not implemented for %q", raw.ModelType)
	}
	return nil
}

func rejectMoEOnlyFields(raw *rawLlamaConfig) error {
	switch {
	case raw.NumExperts != nil:
		return fmt.Errorf("num_experts is not implemented for %q", raw.ModelType)
	case raw.NumLocalExperts != nil:
		return fmt.Errorf("num_local_experts is not implemented for %q", raw.ModelType)
	case raw.NRoutedExperts != nil:
		return fmt.Errorf("n_routed_experts is not implemented for %q", raw.ModelType)
	case raw.NumExpertsPerTok != nil:
		return fmt.Errorf("num_experts_per_tok is not implemented for %q", raw.ModelType)
	case raw.MoEIntermediateSize != nil:
		return fmt.Errorf("moe_intermediate_size is not implemented for %q", raw.ModelType)
	case raw.IntermediateSizeMLP != nil:
		return fmt.Errorf("intermediate_size_mlp is not implemented for %q", raw.ModelType)
	case raw.NSharedExperts != nil:
		return fmt.Errorf("n_shared_experts is not implemented for %q", raw.ModelType)
	case raw.SharedExpertIntermediateSize != nil:
		return fmt.Errorf("shared_expert_intermediate_size is not implemented for %q", raw.ModelType)
	case raw.NormTopKProb != nil:
		return fmt.Errorf("norm_topk_prob is not implemented for %q", raw.ModelType)
	case raw.DecoderSparseStep != nil:
		return fmt.Errorf("decoder_sparse_step is not implemented for %q", raw.ModelType)
	case len(raw.MLPOnlyLayers) > 0:
		return fmt.Errorf("mlp_only_layers is not implemented for %q", raw.ModelType)
	case raw.FirstKDenseReplace != nil:
		return fmt.Errorf("first_k_dense_replace is not implemented for %q", raw.ModelType)
	case raw.MoELayers != nil:
		return fmt.Errorf("moe_layers is not implemented for %q", raw.ModelType)
	case raw.InterleaveMoELayerStep != nil:
		return fmt.Errorf("interleave_moe_layer_step is not implemented for %q", raw.ModelType)
	case len(raw.MLPLayerTypes) > 0:
		return fmt.Errorf("mlp_layer_types is not implemented for %q", raw.ModelType)
	case raw.NGroup != nil:
		return fmt.Errorf("n_group is not implemented for %q", raw.ModelType)
	case raw.TopKGroup != nil:
		return fmt.Errorf("topk_group is not implemented for %q", raw.ModelType)
	case raw.RoutedScalingFactor != nil:
		return fmt.Errorf("routed_scaling_factor is not implemented for %q", raw.ModelType)
	case raw.MoERoutedScalingFactor != nil:
		return fmt.Errorf("moe_routed_scaling_factor is not implemented for %q", raw.ModelType)
	case raw.MoEApplyRouterWeightOnInput != nil:
		return fmt.Errorf("moe_apply_router_weight_on_input is not implemented for %q", raw.ModelType)
	case raw.MoERouterLogitSoftcapping != nil:
		return fmt.Errorf("moe_router_logit_softcapping is not implemented for %q", raw.ModelType)
	case raw.RouterScoreFunction != "":
		return fmt.Errorf("router_score_function is not implemented for %q", raw.ModelType)
	case raw.RouterExpertBias != nil:
		return fmt.Errorf("router_expert_bias is not implemented for %q", raw.ModelType)
	case raw.AttentionSink != nil:
		return fmt.Errorf("attention_sink is not implemented for %q", raw.ModelType)
	case raw.SoftmaxType != "":
		return fmt.Errorf("softmax_type is not implemented for %q", raw.ModelType)
	case len(raw.NoRopeLayerIndices) > 0:
		return fmt.Errorf("no_rope_layer_indices is not implemented for %q", raw.ModelType)
	case raw.AttentionChunkSize != nil:
		return fmt.Errorf("attention_chunk_size is not implemented for %q", raw.ModelType)
	case raw.AttnTemperatureTuning != nil:
		return fmt.Errorf("attn_temperature_tuning is not implemented for %q", raw.ModelType)
	case raw.FloorScale != nil:
		return fmt.Errorf("floor_scale is not implemented for %q", raw.ModelType)
	case raw.AttnScale != nil:
		return fmt.Errorf("attn_scale is not implemented for %q", raw.ModelType)
	case len(raw.NumAttentionHeadsPerLayer) > 0:
		return fmt.Errorf("num_attention_heads_per_layer is not implemented for %q", raw.ModelType)
	case hasJSONValue(raw.Gating):
		return fmt.Errorf("gating is not implemented for %q", raw.ModelType)
	case len(raw.GatingTypes) > 0:
		return fmt.Errorf("gating_types is not implemented for %q", raw.ModelType)
	case raw.SWAAttentionSinkEnabled != nil:
		return fmt.Errorf("swa_attention_sink_enabled is not implemented for %q", raw.ModelType)
	case raw.SWARopeParameters != nil:
		return fmt.Errorf("swa_rope_parameters is not implemented for %q", raw.ModelType)
	case raw.QKVBias != nil:
		return fmt.Errorf("qkv_bias is not implemented for %q", raw.ModelType)
	case (raw.NumNextnPredictLayers != nil || raw.NumMTPLayers != nil) && raw.ModelType != "glm_ocr":
		return fmt.Errorf("num_nextn_predict_layers/num_mtp_layers is not implemented for %q", raw.ModelType)
	default:
		return nil
	}
}

func hasJSONValue(raw json.RawMessage) bool {
	trimmed := bytes.TrimSpace(raw)
	return len(trimmed) > 0 && !bytes.Equal(trimmed, []byte("null"))
}

func optInt(p *int, def int) int {
	if p != nil {
		return *p
	}
	return def
}

func resolveExpertCount(a, b, c *int, def int) (int, error) {
	val := def
	set := false
	for _, p := range []*int{a, b, c} {
		if p == nil {
			continue
		}
		if set && *p != val {
			return 0, fmt.Errorf("conflicting expert counts (%d vs %d)", val, *p)
		}
		val = *p
		set = true
	}
	return val, nil
}

func validateExpertCounts(nExp, topK int) error {
	if nExp <= 0 {
		return fmt.Errorf("num_experts must be positive, got %d", nExp)
	}
	if topK <= 0 || topK > nExp {
		return fmt.Errorf("num_experts_per_tok (%d) must be in [1, num_experts=%d]", topK, nExp)
	}
	return nil
}

func fillSparseStepLayers(isMoE []bool, step int, mlpOnly []int) error {
	if step <= 0 {
		return fmt.Errorf("decoder_sparse_step must be positive, got %d", step)
	}
	for i := range isMoE {
		if !slices.Contains(mlpOnly, i) && (i+1)%step == 0 {
			isMoE[i] = true
		}
	}
	return nil
}
