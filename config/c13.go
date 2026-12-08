// C13: sparse Mixture-of-Experts decoders whose routers, experts and attention
// the earlier clusters already have, under family-specific config keys and
// tensor names: granitemoe, olmoe, dots1, and hunyuan_v1_moe.
//
//	granitemoe      dense Granite attention and multipliers; the router keeps the
//	                top-k logits and takes a softmax over those (GraniteMoeHybrid's)
//	olmoe           whole-vector QK norm (Olmo 3's) with a softmax router that
//	                renormalizes its top-k only when norm_topk_prob is set (Qwen3-MoE's)
//	dots1           per-head QK norm (Qwen 3's), Qwen 2's max_window_layers sliding
//	                layers, and the sigmoid group-limited router with a shared
//	                expert and leading dense layers (GLM-4-MoE's)
//	hunyuan_v1_moe  HunYuan dense attention (per-head QK norm after RoPE), a softmax
//	                router that always renormalizes its top-k, and a shared MLP
//
// Class defaults quoted here are the Hugging Face config classes'.

package config

import (
	"encoding/json"
	"fmt"
	"math"
)

// optIntOrInts is a config value that Hugging Face types as "int or list of
// int" (HunYuan MoE moe_topk: one count, or one per layer). Val is set for an
// integer, List for a list, and neither for an absent or null key.
type optIntOrInts struct {
	Val  *int
	List []int
}

func (o *optIntOrInts) UnmarshalJSON(data []byte) error {
	*o = optIntOrInts{}
	if string(data) == "null" {
		return nil
	}
	var v int
	if err := json.Unmarshal(data, &v); err == nil {
		o.Val = &v
		return nil
	}
	var list []int
	if err := json.Unmarshal(data, &list); err != nil {
		return fmt.Errorf("want an integer or a list of integers, got %s", data)
	}
	if list == nil {
		list = []int{}
	}
	o.List = list
	return nil
}

func (o optIntOrInts) isSet() bool { return o.Val != nil || o.List != nil }

func isC13ModelType(modelType string) bool {
	switch modelType {
	case "granitemoe", "olmoe", "dots1", "hunyuan_v1_moe":
		return true
	default:
		return false
	}
}

// normalizeC13Raw resolves the C13 keys that have no common raw field and
// rejects their unimplemented options. It is a no-op for every other family.
func normalizeC13Raw(data []byte, raw *rawLlamaConfig) error {
	switch raw.ModelType {
	case "olmoe":
		if raw.ClipQKV.Val != nil {
			return fmt.Errorf("clip_qkv=%g is not implemented for olmoe", *raw.ClipQKV.Val)
		}

	case "dots1":
		// sliding_window has a non-null class default: an absent key takes it, an
		// explicit null means no sliding layers at all.
		if present, _ := topLevelKey(data, "sliding_window"); !present {
			def := 4096
			raw.SlidingWindow = &def
		}

	case "hunyuan_v1_moe":
		// HunYuanMoEV1Config maps num_experts_per_tok onto moe_topk; the gate
		// reads moe_topk[layer_idx] when it is a list.
		switch {
		case raw.MoETopK.Val != nil:
			if raw.NumExpertsPerTok != nil && *raw.NumExpertsPerTok != *raw.MoETopK.Val {
				return fmt.Errorf("conflicting moe_topk (%d) and num_experts_per_tok (%d)", *raw.MoETopK.Val, *raw.NumExpertsPerTok)
			}
			raw.NumExpertsPerTok = raw.MoETopK.Val
		case raw.MoETopK.List != nil:
			if len(raw.MoETopK.List) != raw.NumHiddenLayers {
				return fmt.Errorf("moe_topk has %d entries for %d layers", len(raw.MoETopK.List), raw.NumHiddenLayers)
			}
			for i, k := range raw.MoETopK.List {
				if k != raw.MoETopK.List[0] {
					return fmt.Errorf("moe_topk[%d]=%d differs from moe_topk[0]=%d; a per-layer top-k is not implemented", i, k, raw.MoETopK.List[0])
				}
			}
			if len(raw.MoETopK.List) > 0 {
				k := raw.MoETopK.List[0]
				if raw.NumExpertsPerTok != nil && *raw.NumExpertsPerTok != k {
					return fmt.Errorf("conflicting moe_topk (%d) and num_experts_per_tok (%d)", k, *raw.NumExpertsPerTok)
				}
				raw.NumExpertsPerTok = &k
			}
		}
		// The modeling code sizes the experts and the shared MLP by
		// intermediate_size and never reads moe_intermediate_size.
		raw.MoEIntermediateSize = nil
	}

	if raw.ModelType != "hunyuan_v1_moe" && raw.MoETopK.isSet() {
		return fmt.Errorf("moe_topk is only implemented for hunyuan_v1_moe, not %q", raw.ModelType)
	}
	return nil
}

// rejectC13UnusedMoEFields refuses the MoE keys a C13 family's config class does
// not have, so a config written for another family is not silently half-read.
func rejectC13UnusedMoEFields(raw *rawLlamaConfig, sharedKey bool) error {
	switch {
	case raw.SharedExpertIntermediateSize != nil:
		return fmt.Errorf("shared_expert_intermediate_size is not used by %s", raw.ModelType)
	case raw.DecoderSparseStep != nil || len(raw.MLPOnlyLayers) > 0:
		return fmt.Errorf("decoder_sparse_step/mlp_only_layers is not used by %s", raw.ModelType)
	case !sharedKey && raw.MoEIntermediateSize != nil:
		return fmt.Errorf("moe_intermediate_size is not used by %s (use intermediate_size)", raw.ModelType)
	}
	return nil
}

// resolveGraniteMoeMoE: every layer is MoE; GraniteMoeTopKRouter keeps the
// top-k router logits and takes a softmax over those alone.
func resolveGraniteMoeMoE(raw *rawLlamaConfig, isMoE []bool) (MoEConfig, []bool, error) {
	if err := rejectC13UnusedMoEFields(raw, false); err != nil {
		return MoEConfig{}, nil, err
	}
	if raw.NumExperts != nil {
		return MoEConfig{}, nil, fmt.Errorf("num_experts is not used by granitemoe (use num_local_experts)")
	}
	if raw.NormTopKProb != nil {
		return MoEConfig{}, nil, fmt.Errorf("norm_topk_prob is not used by granitemoe")
	}
	nExp := optInt(raw.NumLocalExperts, 8)
	topK := optInt(raw.NumExpertsPerTok, 2)
	if err := validateExpertCounts(nExp, topK); err != nil {
		return MoEConfig{}, nil, err
	}
	for i := range isMoE {
		isMoE[i] = true
	}
	return MoEConfig{
		NumExperts:           nExp,
		NumExpertsPerTok:     topK,
		IntermediateSize:     raw.IntermediateSize,
		Router:               RouterSoftmax,
		TopKBeforeActivation: true,
		RoutedScalingFactor:  1.0,
	}, isMoE, nil
}

// resolveOlmoeMoE: every layer is MoE; OlmoeTopKRouter takes a softmax over all
// experts, keeps the top-k, and renormalizes them only when norm_topk_prob is set.
func resolveOlmoeMoE(raw *rawLlamaConfig, isMoE []bool) (MoEConfig, []bool, error) {
	if err := rejectC13UnusedMoEFields(raw, false); err != nil {
		return MoEConfig{}, nil, err
	}
	nExp, err := resolveExpertCount(raw.NumExperts, raw.NumLocalExperts, nil, 64)
	if err != nil {
		return MoEConfig{}, nil, err
	}
	topK := optInt(raw.NumExpertsPerTok, 8)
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
		NormTopKProb:        raw.NormTopKProb != nil && *raw.NormTopKProb,
		RoutedScalingFactor: 1.0,
	}, isMoE, nil
}

// resolveDots1MoE: Dots1TopkRouter is GLM-4-MoE's router (sigmoid scores, a
// correction bias used for selection only, groups scored by their top-2 sum,
// optional renormalization with a 1e-20 guard, then routed_scaling_factor), with
// one shared expert of width moe_intermediate_size*n_shared_experts and
// first_k_dense_replace leading dense layers. Dots1Config leaves
// n_routed_experts, n_shared_experts and num_experts_per_tok null by default,
// and the modeling code cannot build a model from a null, so all three are
// required here.
func resolveDots1MoE(raw *rawLlamaConfig, isMoE []bool) (MoEConfig, []bool, error) {
	if err := rejectC13UnusedMoEFields(raw, true); err != nil {
		return MoEConfig{}, nil, err
	}
	if raw.NRoutedExperts == nil && raw.NumLocalExperts == nil {
		return MoEConfig{}, nil, fmt.Errorf("dots1 needs n_routed_experts")
	}
	if raw.NumExperts != nil {
		return MoEConfig{}, nil, fmt.Errorf("num_experts is not used by dots1 (use n_routed_experts)")
	}
	if raw.NSharedExperts == nil {
		return MoEConfig{}, nil, fmt.Errorf("dots1 needs n_shared_experts")
	}
	if raw.NumExpertsPerTok == nil {
		return MoEConfig{}, nil, fmt.Errorf("dots1 needs num_experts_per_tok")
	}
	nExp, err := resolveExpertCount(raw.NRoutedExperts, raw.NumLocalExperts, nil, 0)
	if err != nil {
		return MoEConfig{}, nil, err
	}
	topK := *raw.NumExpertsPerTok
	if err := validateExpertCounts(nExp, topK); err != nil {
		return MoEConfig{}, nil, err
	}
	moeInter := optInt(raw.MoEIntermediateSize, 1408)
	if moeInter <= 0 {
		return MoEConfig{}, nil, fmt.Errorf("moe_intermediate_size must be positive, got %d", moeInter)
	}
	nShared := *raw.NSharedExperts
	if nShared <= 0 {
		return MoEConfig{}, nil, fmt.Errorf("n_shared_experts must be positive for dots1, got %d", nShared)
	}
	n := len(isMoE)
	firstK := optInt(raw.FirstKDenseReplace, 0)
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
		NormTopKProb:             raw.NormTopKProb != nil && *raw.NormTopKProb,
		NormTopKEps:              1e-20,
		RoutedScalingFactor:      routedScale,
		HasCorrectionBias:        true,
		NumGroups:                nGroup,
		TopKGroup:                topKGroup,
		SharedExpertIntermediate: moeInter * nShared,
	}, isMoE, nil
}

// resolveHunYuanMoE: every layer is MoE; HunYuanMoEV1Gate takes a softmax over
// all experts, keeps the top-k and always renormalizes them. Experts and the
// shared MLP both have width intermediate_size.
func resolveHunYuanMoE(raw *rawLlamaConfig, isMoE []bool) (MoEConfig, []bool, error) {
	if err := rejectC13UnusedMoEFields(raw, true); err != nil {
		return MoEConfig{}, nil, err
	}
	if raw.NormTopKProb != nil {
		return MoEConfig{}, nil, fmt.Errorf("norm_topk_prob is not used by hunyuan_v1_moe")
	}
	nExp, err := resolveExpertCount(raw.NumExperts, raw.NumLocalExperts, nil, 1)
	if err != nil {
		return MoEConfig{}, nil, err
	}
	topK := optInt(raw.NumExpertsPerTok, 1)
	if err := validateExpertCounts(nExp, topK); err != nil {
		return MoEConfig{}, nil, err
	}
	for i := range isMoE {
		isMoE[i] = true
	}
	return MoEConfig{
		NumExperts:               nExp,
		NumExpertsPerTok:         topK,
		IntermediateSize:         raw.IntermediateSize,
		Router:                   RouterSoftmax,
		NormTopKProb:             true,
		RoutedScalingFactor:      1.0,
		SharedExpertIntermediate: raw.IntermediateSize,
	}, isMoE, nil
}

// resolveC13LayerTypes returns the per-layer attention types and windows.
// Dots1Config (as Qwen2Config) makes layer i sliding when sliding_window is set
// and i >= max_window_layers (default 62); the other three families have no
// sliding attention.
func resolveC13LayerTypes(raw *rawLlamaConfig) (layerTypes []string, windows []int, err error) {
	n := raw.NumHiddenLayers
	layerTypes = make([]string, n)
	windows = make([]int, n)
	sw := optInt(raw.SlidingWindow, 0)

	if raw.ModelType != "dots1" {
		if raw.SlidingWindow != nil {
			return nil, nil, fmt.Errorf("sliding_window=%d is not implemented for %s", *raw.SlidingWindow, raw.ModelType)
		}
		for i := range n {
			layerTypes[i] = "full_attention"
		}
		return layerTypes, windows, nil
	}

	if len(raw.LayerTypes) > 0 {
		copy(layerTypes, raw.LayerTypes)
	} else {
		maxWL := optInt(raw.MaxWindowLayers, 62)
		for i := range n {
			if sw > 0 && i >= maxWL {
				layerTypes[i] = "sliding_attention"
			} else {
				layerTypes[i] = "full_attention"
			}
		}
	}
	for i, lt := range layerTypes {
		if lt == "sliding_attention" {
			if sw <= 0 {
				return nil, nil, fmt.Errorf("dots1 layer %d is sliding_attention but sliding_window is null", i)
			}
			windows[i] = sw
		}
	}
	return layerTypes, windows, nil
}
