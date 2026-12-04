// Config resolution and validation for C7 Multi-head Latent Attention (MLA)
// decoder families: deepseek_v2, deepseek_v3, and kimi_k2.

package config

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"

	"github.com/townsendmerino/refforward/internal/fmath"
)

// optNullableInt distinguishes an omitted JSON key (Set=false) from an explicit
// JSON null (Set=true, Val=nil) or integer value (Set=true, Val!=nil).
// DeepSeek V2 and V3 default q_lora_rank to 1536 when omitted, while explicit
// null selects the direct q_proj path (DeepSeek-V2-Lite, Moonlight-16B).
type optNullableInt struct {
	Set bool
	Val *int
}

func (o *optNullableInt) UnmarshalJSON(data []byte) error {
	o.Set = true
	trimmed := bytes.TrimSpace(data)
	if bytes.Equal(trimmed, []byte("null")) {
		o.Val = nil
		return nil
	}
	var v int
	if err := json.Unmarshal(trimmed, &v); err != nil {
		return err
	}
	o.Val = &v
	return nil
}

// MLAConfig holds the resolved Multi-head Latent Attention hyperparameters for
// DeepSeek V2, DeepSeek V3, and Kimi K2 (zero value for standard GQA/MHA).
type MLAConfig struct {
	QLoRARank      int  // 0 means direct q_proj (q_lora_rank is null)
	KVLoRARank     int  // compressed KV latent width
	QKNopeHeadDim  int  // non-rotary Q/K head width
	QKRopeHeadDim  int  // rotary Q/K head width
	VHeadDim       int  // value and attention output head width
	RopeInterleave bool // DeepSeek V3 / Kimi K2 interleaved-pair-to-half-split RoPE
}

// Enabled reports whether the model uses Multi-head Latent Attention.
func (c MLAConfig) Enabled() bool {
	return c.KVLoRARank > 0
}

// QKHeadDim returns the full query/key head width (qk_nope_head_dim + qk_rope_head_dim).
func (c MLAConfig) QKHeadDim() int {
	return c.QKNopeHeadDim + c.QKRopeHeadDim
}

func isMLAModelType(modelType string) bool {
	switch modelType {
	case "deepseek_v2", "deepseek_v3", "kimi_k2", "bailing_hybrid":
		return true
	default:
		return false
	}
}

// resolveMLAFields validates MLA-specific config fields, rejecting MLA-only
// options on non-MLA families and unimplemented options on MLA families by name.
func resolveMLAFields(raw *rawLlamaConfig) (MLAConfig, error) {
	if !isMLAModelType(raw.ModelType) {
		return MLAConfig{}, rejectMLAOnlyFields(raw)
	}

	if raw.NumKeyValueHeads.Val != nil && *raw.NumKeyValueHeads.Val != raw.NumAttentionHeads {
		return MLAConfig{}, fmt.Errorf("num_key_value_heads (%d) != num_attention_heads (%d) is not implemented for %s", *raw.NumKeyValueHeads.Val, raw.NumAttentionHeads, raw.ModelType)
	}

	// q_lora_rank defaults to 1536 in DeepseekV2Config and DeepseekV3Config;
	// explicit JSON null selects direct q_proj (QLoRARank == 0).
	qLoRARank := 1536
	if raw.QLoRARank.Set {
		if raw.QLoRARank.Val == nil {
			qLoRARank = 0
		} else {
			qLoRARank = *raw.QLoRARank.Val
			if qLoRARank <= 0 {
				return MLAConfig{}, fmt.Errorf("q_lora_rank must be positive or null, got %d", qLoRARank)
			}
		}
	}

	kvLoRARank := optInt(raw.KVLoRARank, 512)
	if kvLoRARank <= 0 {
		return MLAConfig{}, fmt.Errorf("kv_lora_rank must be positive, got %d", kvLoRARank)
	}
	qkNope := optInt(raw.QKNopeHeadDim, 128)
	if qkNope <= 0 {
		return MLAConfig{}, fmt.Errorf("qk_nope_head_dim must be positive, got %d", qkNope)
	}
	qkRope := optInt(raw.QKRopeHeadDim, 64)
	if qkRope <= 0 || qkRope%2 != 0 {
		return MLAConfig{}, fmt.Errorf("qk_rope_head_dim must be a positive even integer, got %d", qkRope)
	}
	vHeadDim := optInt(raw.VHeadDim, 128)
	if vHeadDim <= 0 {
		return MLAConfig{}, fmt.Errorf("v_head_dim must be positive, got %d", vHeadDim)
	}
	if raw.QKHeadDim != nil && *raw.QKHeadDim != qkNope+qkRope {
		return MLAConfig{}, fmt.Errorf("qk_head_dim (%d) != qk_nope_head_dim (%d) + qk_rope_head_dim (%d)", *raw.QKHeadDim, qkNope, qkRope)
	}
	if raw.ModelType != "bailing_hybrid" && raw.HeadDim != 0 && raw.HeadDim != qkRope {
		return MLAConfig{}, fmt.Errorf("head_dim (%d) != qk_rope_head_dim (%d) for %s", raw.HeadDim, qkRope, raw.ModelType)
	}

	var ropeInterleave bool
	if raw.ModelType == "deepseek_v2" {
		if raw.RopeInterleave != nil {
			return MLAConfig{}, fmt.Errorf("rope_interleave is only implemented for deepseek_v3, kimi_k2, and bailing_hybrid, not %q", raw.ModelType)
		}
	} else {
		// DeepseekV3Config and bailing_hybrid default rope_interleave to True.
		ropeInterleave = true
		if raw.RopeInterleave != nil {
			ropeInterleave = *raw.RopeInterleave
		}
	}

	return MLAConfig{
		QLoRARank:      qLoRARank,
		KVLoRARank:     kvLoRARank,
		QKNopeHeadDim:  qkNope,
		QKRopeHeadDim:  qkRope,
		VHeadDim:       vHeadDim,
		RopeInterleave: ropeInterleave,
	}, nil
}

// mlaAttentionScale returns HF's DeepseekV2Attention / DeepseekV3Attention
// attention scaling: qk_head_dim^(-0.5), multiplied by yarn_get_mscale(factor,
// mscale_all_dim)^2 when rope_type != "default" and mscale_all_dim is non-zero
// (yarn_apply_mscale in modeling_deepseek_v2.py / modeling_deepseek_v3.py).
func mlaAttentionScale(qkHeadDim int, rope RoPE) float64 {
	scale := 1.0 / math.Sqrt(float64(qkHeadDim))
	if rope.Type != "default" && rope.MScaleAllDim > 0 && rope.Factor > 1 {
		mscale := float64(0.1*rope.MScaleAllDim*fmath.Log(rope.Factor)) + 1.0
		scale = scale * mscale * mscale
	}
	return scale
}

// resolveDeepSeekV2MoE resolves DeepSeek V2's softmax MoE router:
//   - first_k_dense_replace (default 0)
//   - topk_method: "greedy" (default) or "group_limited_greedy" (group score = max per group)
//   - HF's DeepseekV2TopkRouter ignores norm_topk_prob (deletes the attribute) and never renormalizes
//   - routed_scaling_factor (default 1.0), ungated shared experts (n_shared_experts, default 2)
func resolveDeepSeekV2MoE(raw *rawLlamaConfig, isMoE []bool) (MoEConfig, []bool, error) {
	if raw.SharedExpertIntermediateSize != nil {
		return MoEConfig{}, nil, fmt.Errorf("shared_expert_intermediate_size is not used by deepseek_v2 (use n_shared_experts)")
	}
	if raw.DecoderSparseStep != nil || len(raw.MLPOnlyLayers) > 0 {
		return MoEConfig{}, nil, fmt.Errorf("decoder_sparse_step/mlp_only_layers is not used by deepseek_v2 (use first_k_dense_replace)")
	}
	if raw.MoELayerFreq != nil && *raw.MoELayerFreq != 1 {
		return MoEConfig{}, nil, fmt.Errorf("moe_layer_freq=%d is not implemented for deepseek_v2 (only 1)", *raw.MoELayerFreq)
	}
	if raw.ScoringFunc != "" && raw.ScoringFunc != "softmax" {
		return MoEConfig{}, nil, fmt.Errorf("scoring_func=%q is not implemented for deepseek_v2 (only softmax)", raw.ScoringFunc)
	}
	if raw.NumNextnPredictLayers != nil || raw.NumMTPLayers != nil {
		return MoEConfig{}, nil, fmt.Errorf("num_nextn_predict_layers/num_mtp_layers is not implemented for deepseek_v2")
	}

	nExp, err := resolveExpertCount(raw.NRoutedExperts, raw.NumLocalExperts, raw.NumExperts, 64)
	if err != nil {
		return MoEConfig{}, nil, err
	}
	if raw.NumExpertsPerTok == nil {
		return MoEConfig{}, nil, fmt.Errorf("deepseek_v2 requires num_experts_per_tok")
	}
	topK := *raw.NumExpertsPerTok
	if err := validateExpertCounts(nExp, topK); err != nil {
		return MoEConfig{}, nil, err
	}
	moeInter := optInt(raw.MoEIntermediateSize, 1407)
	if moeInter <= 0 {
		return MoEConfig{}, nil, fmt.Errorf("moe_intermediate_size must be positive, got %d", moeInter)
	}
	nShared := optInt(raw.NSharedExperts, 2)
	if nShared < 0 {
		return MoEConfig{}, nil, fmt.Errorf("n_shared_experts must be non-negative, got %d", nShared)
	}
	n := len(isMoE)
	firstK := optInt(raw.FirstKDenseReplace, 0)
	if firstK < 0 || firstK > n {
		return MoEConfig{}, nil, fmt.Errorf("first_k_dense_replace (%d) out of range [0, %d]", firstK, n)
	}
	for i := firstK; i < n; i++ {
		isMoE[i] = true
	}

	method := raw.TopKMethod
	if method == "" {
		method = "greedy"
	}
	nGroup := 1
	topKGroup := 1
	groupTopK := 0
	switch method {
	case "greedy":
		if raw.NGroup != nil && *raw.NGroup <= 0 {
			return MoEConfig{}, nil, fmt.Errorf("n_group must be positive, got %d", *raw.NGroup)
		}
		if raw.TopKGroup != nil && *raw.TopKGroup <= 0 {
			return MoEConfig{}, nil, fmt.Errorf("topk_group must be positive, got %d", *raw.TopKGroup)
		}
	case "group_limited_greedy":
		if raw.NGroup == nil || raw.TopKGroup == nil {
			return MoEConfig{}, nil, fmt.Errorf("deepseek_v2 topk_method=%q requires n_group and topk_group", method)
		}
		nGroup = *raw.NGroup
		topKGroup = *raw.TopKGroup
		if nGroup <= 0 || nExp%nGroup != 0 {
			return MoEConfig{}, nil, fmt.Errorf("n_group (%d) must positively divide n_routed_experts (%d)", nGroup, nExp)
		}
		if topKGroup <= 0 || topKGroup > nGroup {
			return MoEConfig{}, nil, fmt.Errorf("topk_group (%d) must be in [1, n_group=%d]", topKGroup, nGroup)
		}
		if topK > topKGroup*(nExp/nGroup) {
			return MoEConfig{}, nil, fmt.Errorf("num_experts_per_tok (%d) exceeds experts available in topk_group*group_size (%d)", topK, topKGroup*(nExp/nGroup))
		}
		// DeepseekV2TopkRouter scores each group by its single maximum expert score.
		groupTopK = 1
	default:
		return MoEConfig{}, nil, fmt.Errorf("topk_method=%q is not implemented for deepseek_v2 (only greedy and group_limited_greedy)", method)
	}

	routedScale := 1.0
	if raw.RoutedScalingFactor != nil {
		routedScale = *raw.RoutedScalingFactor
	}
	if math.IsNaN(routedScale) || math.IsInf(routedScale, 0) || routedScale <= 0 {
		return MoEConfig{}, nil, fmt.Errorf("routed_scaling_factor must be a positive finite number, got %g", routedScale)
	}

	// HF's DeepseekV2TopkRouter deletes norm_topk_prob and never renormalizes
	// selected softmax probabilities (even if config.json states norm_topk_prob).
	return MoEConfig{
		NumExperts:               nExp,
		NumExpertsPerTok:         topK,
		IntermediateSize:         moeInter,
		Router:                   RouterSoftmax,
		NormTopKProb:             false,
		RoutedScalingFactor:      routedScale,
		HasCorrectionBias:        false,
		NumGroups:                nGroup,
		TopKGroup:                topKGroup,
		GroupTopK:                groupTopK,
		SharedExpertIntermediate: moeInter * nShared,
	}, isMoE, nil
}

// resolveDeepSeekV3MoE resolves DeepSeek V3 and Kimi K2's sigmoid MoE router:
//   - first_k_dense_replace (default 3)
//   - sigmoid + e_score_correction_bias + group top-2 limited routing (noaux_tc)
//   - norm_topk_prob (default true, denominator sum + 1e-20)
//   - routed_scaling_factor (default 2.5), ungated shared experts (n_shared_experts, default 1)
func resolveDeepSeekV3MoE(raw *rawLlamaConfig, isMoE []bool) (MoEConfig, []bool, error) {
	if raw.SharedExpertIntermediateSize != nil {
		return MoEConfig{}, nil, fmt.Errorf("shared_expert_intermediate_size is not used by %s (use n_shared_experts)", raw.ModelType)
	}
	if raw.DecoderSparseStep != nil || len(raw.MLPOnlyLayers) > 0 {
		return MoEConfig{}, nil, fmt.Errorf("decoder_sparse_step/mlp_only_layers is not used by %s (use first_k_dense_replace)", raw.ModelType)
	}
	if raw.MoELayerFreq != nil && *raw.MoELayerFreq != 1 {
		return MoEConfig{}, nil, fmt.Errorf("moe_layer_freq=%d is not implemented for %s (only 1)", *raw.MoELayerFreq, raw.ModelType)
	}
	if raw.ScoringFunc != "" && raw.ScoringFunc != "sigmoid" {
		return MoEConfig{}, nil, fmt.Errorf("scoring_func=%q is not implemented for %s (only sigmoid)", raw.ScoringFunc, raw.ModelType)
	}
	if raw.TopKMethod != "" && raw.TopKMethod != "noaux_tc" {
		return MoEConfig{}, nil, fmt.Errorf("topk_method=%q is not implemented for %s (only noaux_tc)", raw.TopKMethod, raw.ModelType)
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
	nShared := optInt(raw.NSharedExperts, 1)
	if nShared < 0 {
		return MoEConfig{}, nil, fmt.Errorf("n_shared_experts must be non-negative, got %d", nShared)
	}
	n := len(isMoE)
	firstK := optInt(raw.FirstKDenseReplace, 3)
	if firstK < 0 || firstK > n {
		return MoEConfig{}, nil, fmt.Errorf("first_k_dense_replace (%d) out of range [0, %d]", firstK, n)
	}
	for i := firstK; i < n; i++ {
		isMoE[i] = true
	}

	nGroup := optInt(raw.NGroup, 8)
	topKGroup := optInt(raw.TopKGroup, 4)
	if nGroup <= 0 || nExp%nGroup != 0 {
		return MoEConfig{}, nil, fmt.Errorf("n_group (%d) must positively divide n_routed_experts (%d)", nGroup, nExp)
	}
	if nGroup > 1 && nExp/nGroup < 2 {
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
		SharedExpertIntermediate: moeInter * nShared,
	}, isMoE, nil
}

func rejectMLAOnlyFields(raw *rawLlamaConfig) error {
	switch {
	case raw.QLoRARank.Set:
		return fmt.Errorf("q_lora_rank is only implemented for deepseek_v2, deepseek_v3, kimi_k2, and bailing_hybrid, not %q", raw.ModelType)
	case raw.KVLoRARank != nil:
		return fmt.Errorf("kv_lora_rank is only implemented for deepseek_v2, deepseek_v3, kimi_k2, and bailing_hybrid, not %q", raw.ModelType)
	case raw.QKNopeHeadDim != nil:
		return fmt.Errorf("qk_nope_head_dim is only implemented for deepseek_v2, deepseek_v3, kimi_k2, and bailing_hybrid, not %q", raw.ModelType)
	case raw.QKRopeHeadDim != nil:
		return fmt.Errorf("qk_rope_head_dim is only implemented for deepseek_v2, deepseek_v3, kimi_k2, and bailing_hybrid, not %q", raw.ModelType)
	case raw.VHeadDim != nil:
		return fmt.Errorf("v_head_dim is only implemented for deepseek_v2, deepseek_v3, kimi_k2, and bailing_hybrid, not %q", raw.ModelType)
	case raw.QKHeadDim != nil:
		return fmt.Errorf("qk_head_dim is only implemented for deepseek_v2, deepseek_v3, kimi_k2, and bailing_hybrid, not %q", raw.ModelType)
	case raw.RopeInterleave != nil:
		return fmt.Errorf("rope_interleave is only implemented for deepseek_v3, kimi_k2, and bailing_hybrid, not %q", raw.ModelType)
	case raw.TopKMethod != "":
		return fmt.Errorf("topk_method is only implemented for deepseek_v2, deepseek_v3, kimi_k2, and bailing_hybrid, not %q", raw.ModelType)
	case raw.ScoringFunc != "":
		return fmt.Errorf("scoring_func is only implemented for deepseek_v2, deepseek_v3, kimi_k2, and bailing_hybrid, not %q", raw.ModelType)
	case raw.MoELayerFreq != nil:
		return fmt.Errorf("moe_layer_freq is only implemented for deepseek_v2, deepseek_v3, kimi_k2, and bailing_hybrid, not %q", raw.ModelType)
	default:
		return nil
	}
}
