// Config resolution and validation for C8 Nemotron-H Mamba-2 + attention +
// non-gated relu^2 MLP/MoE hybrid decoders (model_type "nemotron_h").

package config

import (
	"fmt"
	"math"
)

// normalizeNemotronHRaw resolves Nemotron-H layer counts, head_dim aliases, and
// rejects Nemotron-only fields on other families before global dimension checks.
func normalizeNemotronHRaw(raw *rawLlamaConfig) error {
	if raw.ModelType != "nemotron_h" {
		return rejectNemotronHOnlyFields(raw)
	}

	if raw.RopeScaling != nil {
		return fmt.Errorf("rope_scaling is not used by nemotron_h")
	}
	if hasJSONValue(raw.RopeParameters) {
		return fmt.Errorf("rope_parameters is not used by nemotron_h")
	}
	if raw.PartialRotaryFactor != nil {
		return fmt.Errorf("partial_rotary_factor is not used by nemotron_h")
	}
	if raw.TieWordEmbeddings != nil && *raw.TieWordEmbeddings {
		return fmt.Errorf("tie_word_embeddings=true is not supported by nemotron_h (HF NemotronHForCausalLM._tied_weights_keys is empty)")
	}

	if raw.AttentionHeadDim != nil {
		if raw.HeadDim != 0 && raw.HeadDim != *raw.AttentionHeadDim {
			return fmt.Errorf("conflicting head_dim (%d) and attention_head_dim (%d)", raw.HeadDim, *raw.AttentionHeadDim)
		}
		raw.HeadDim = *raw.AttentionHeadDim
	}
	if raw.HeadDim == 0 {
		// NemotronHConfig defaults head_dim to 128.
		raw.HeadDim = 128
	}

	// Derive num_hidden_layers from the block pattern/list when omitted
	// (matching NemotronHConfig.num_hidden_layers property).
	blocks, err := resolveNemotronHBlockTypes(raw)
	if err != nil {
		return err
	}
	if raw.NumHiddenLayers == 0 {
		raw.NumHiddenLayers = len(blocks)
	} else if raw.NumHiddenLayers != len(blocks) {
		return fmt.Errorf("num_hidden_layers (%d) != resolved block count (%d)", raw.NumHiddenLayers, len(blocks))
	}
	if raw.IntermediateSize == 0 {
		raw.IntermediateSize = 21504
	}
	return nil
}

// resolveNemotronHBlockTypes resolves per-layer block types ("linear_attention",
// "full_attention", "mlp", or "moe") from layers_block_type / layer_types or
// hybrid_override_pattern, matching HF NemotronHConfig.__post_init__.
func resolveNemotronHBlockTypes(raw *rawLlamaConfig) ([]string, error) {
	if raw.SlidingWindow != nil && *raw.SlidingWindow > 0 {
		return nil, fmt.Errorf("sliding_window=%d is not implemented for nemotron_h", *raw.SlidingWindow)
	}

	normList := func(field string, list []string) ([]string, error) {
		if len(list) == 0 {
			return nil, fmt.Errorf("%s must be non-empty for nemotron_h", field)
		}
		out := make([]string, len(list))
		for i, lt := range list {
			switch lt {
			case "mamba", "linear_attention":
				out[i] = "linear_attention"
			case "attention", "full_attention":
				out[i] = "full_attention"
			case "mlp":
				out[i] = "mlp"
			case "moe":
				out[i] = "moe"
			default:
				return nil, fmt.Errorf("%s[%d] = %q is not implemented for nemotron_h", field, i, lt)
			}
		}
		return out, nil
	}

	var fromTypes, fromBlocks, fromPattern []string
	var err error
	if raw.LayerTypes != nil {
		fromTypes, err = normList("layer_types", raw.LayerTypes)
		if err != nil {
			return nil, err
		}
	}
	if raw.LayersBlockType != nil {
		fromBlocks, err = normList("layers_block_type", raw.LayersBlockType)
		if err != nil {
			return nil, err
		}
	}
	if raw.HybridOverridePattern != "" {
		fromPattern, err = parseNemotronHPattern(raw.HybridOverridePattern)
		if err != nil {
			return nil, err
		}
	}

	var chosen []string
	for _, cand := range []struct {
		name string
		list []string
	}{
		{"layer_types", fromTypes},
		{"layers_block_type", fromBlocks},
		{"hybrid_override_pattern", fromPattern},
	} {
		if cand.list == nil {
			continue
		}
		if chosen == nil {
			chosen = cand.list
			continue
		}
		if len(chosen) != len(cand.list) {
			return nil, fmt.Errorf("conflicting %s length (%d vs %d)", cand.name, len(cand.list), len(chosen))
		}
		for i := range chosen {
			if chosen[i] != cand.list[i] {
				return nil, fmt.Errorf("conflicting %s[%d]=%q (expected %q)", cand.name, i, cand.list[i], chosen[i])
			}
		}
	}
	if chosen != nil {
		return chosen, nil
	}
	// NemotronHConfig default block list when none is specified.
	return []string{"linear_attention", "moe", "full_attention", "mlp"}, nil
}

func parseNemotronHPattern(pattern string) ([]string, error) {
	out := make([]string, len(pattern))
	for i := range len(pattern) {
		switch pattern[i] {
		case 'M':
			out[i] = "linear_attention"
		case '*':
			out[i] = "full_attention"
		case '-':
			out[i] = "mlp"
		case 'E':
			out[i] = "moe"
		default:
			return nil, fmt.Errorf("hybrid_override_pattern[%d] = %q is not implemented (want M, *, -, or E)", i, pattern[i])
		}
	}
	return out, nil
}

// resolveNemotronHMamba2 validates and resolves Mamba-2 hyperparameters for
// nemotron_h, matching HF NemotronHMamba2Mixer.__init__:
//   - intermediate_size = mamba_num_heads * mamba_head_dim
//   - in_proj/out_proj bias = use_bias
//   - conv1d bias = use_conv_bias (or legacy mamba_conv_bias)
//   - time_step_limit = (time_step_min, +Inf)
//   - grouped gated RMSNorm with normGroups = n_groups, eps = layer_norm_epsilon
func resolveNemotronHMamba2(raw *rawLlamaConfig, rmsEps float64) (Mamba2Config, error) {
	if raw.MambaHiddenAct != "" && raw.MambaHiddenAct != "silu" {
		return Mamba2Config{}, fmt.Errorf("mamba_hidden_act=%q is not implemented for nemotron_h (only silu)", raw.MambaHiddenAct)
	}
	nHeads := optInt(raw.MambaNumHeads, 128)
	if nHeads <= 0 {
		return Mamba2Config{}, fmt.Errorf("mamba_num_heads must be positive, got %d", nHeads)
	}
	headDim := optInt(raw.MambaHeadDim, 64)
	if headDim <= 0 {
		return Mamba2Config{}, fmt.Errorf("mamba_head_dim must be positive, got %d", headDim)
	}
	dState := optInt(raw.SSMStateSize, 128)
	if dState <= 0 {
		return Mamba2Config{}, fmt.Errorf("ssm_state_size must be positive, got %d", dState)
	}

	nGroups, err := mergeOptInt("n_groups", "mamba_n_groups", raw.NGroups, raw.MambaNGroups, 8)
	if err != nil {
		return Mamba2Config{}, err
	}
	if nGroups <= 0 || nHeads%nGroups != 0 {
		return Mamba2Config{}, fmt.Errorf("n_groups (%d) must positively divide mamba_num_heads (%d)", nGroups, nHeads)
	}
	dInner := nHeads * headDim
	if dInner%nGroups != 0 {
		return Mamba2Config{}, fmt.Errorf("mamba_num_heads*mamba_head_dim (%d) must be divisible by n_groups (%d)", dInner, nGroups)
	}

	dConv, err := mergeOptInt("conv_kernel", "mamba_d_conv", raw.ConvKernel, raw.MambaDConv, 4)
	if err != nil {
		return Mamba2Config{}, err
	}
	if dConv <= 0 {
		return Mamba2Config{}, fmt.Errorf("conv_kernel must be positive, got %d", dConv)
	}

	chunkSize, err := mergeOptInt("chunk_size", "mamba_chunk_size", raw.ChunkSize, raw.MambaChunkSize, 128)
	if err != nil {
		return Mamba2Config{}, err
	}
	if chunkSize <= 0 {
		return Mamba2Config{}, fmt.Errorf("chunk_size must be positive, got %d", chunkSize)
	}

	convBias, err := mergeOptBool("use_conv_bias", "mamba_conv_bias", raw.UseConvBias, raw.MambaConvBias, true)
	if err != nil {
		return Mamba2Config{}, err
	}
	useBias := raw.UseBias != nil && *raw.UseBias
	if raw.MambaProjBias != nil && *raw.MambaProjBias && !useBias {
		return Mamba2Config{}, fmt.Errorf("mamba_proj_bias=true with use_bias=false is not implemented for nemotron_h (HF uses use_bias)")
	}

	// Validate time_step_limit syntax if present, while using (time_step_min, +Inf)
	// to match HF NemotronHMamba2Mixer.__init__.
	if hasJSONValue(raw.TimeStepLimit) {
		if _, err := parseTimeStepLimit(raw.TimeStepLimit); err != nil {
			return Mamba2Config{}, err
		}
	}
	dtMin, err := mergeOptFloat("time_step_min", "mamba_dt_min", raw.TimeStepMin, raw.MambaDtMin, 0.001)
	if err != nil {
		return Mamba2Config{}, err
	}
	if math.IsNaN(dtMin) || math.IsInf(dtMin, 0) || dtMin < 0 {
		return Mamba2Config{}, fmt.Errorf("time_step_min must be finite and non-negative, got %g", dtMin)
	}

	return Mamba2Config{
		NumHeads:       nHeads,
		HeadDim:        headDim,
		StateSize:      dState,
		NumGroups:      nGroups,
		ConvKernelSize: dConv,
		ConvBias:       convBias,
		ProjBias:       useBias,
		ChunkSize:      chunkSize,
		TimeStepLimit:  [2]float64{dtMin, math.Inf(1)},
		RMSNormEps:     rmsEps,
		NormBeforeGate: false,
		NormGroups:     nGroups,
	}, nil
}

// resolveNemotronHMoE validates and resolves Nemotron-H's sigmoid group-routed
// non-gated relu^2 MoE configuration and marks "moe" block indices in isMoE.
func resolveNemotronHMoE(raw *rawLlamaConfig, isMoE []bool) (MoEConfig, []bool, error) {
	if raw.SharedExpertIntermediateSize != nil {
		return MoEConfig{}, nil, fmt.Errorf("shared_expert_intermediate_size is not used by nemotron_h (use moe_shared_expert_intermediate_size)")
	}
	if raw.DecoderSparseStep != nil || len(raw.MLPOnlyLayers) > 0 {
		return MoEConfig{}, nil, fmt.Errorf("decoder_sparse_step/mlp_only_layers is not used by nemotron_h")
	}

	blocks, err := resolveNemotronHBlockTypes(raw)
	if err != nil {
		return MoEConfig{}, nil, err
	}
	hasMoE := false
	for i, bt := range blocks {
		if bt == "moe" {
			isMoE[i] = true
			hasMoE = true
		}
	}

	nExp, err := resolveExpertCount(raw.NRoutedExperts, raw.NumLocalExperts, raw.NumExperts, 8)
	if err != nil {
		return MoEConfig{}, nil, err
	}
	topK := optInt(raw.NumExpertsPerTok, 2)
	if err := validateExpertCounts(nExp, topK); err != nil {
		return MoEConfig{}, nil, err
	}
	moeInter := optInt(raw.MoEIntermediateSize, 7688)
	if moeInter <= 0 {
		return MoEConfig{}, nil, fmt.Errorf("moe_intermediate_size must be positive, got %d", moeInter)
	}
	sharedInter := optInt(raw.MoESharedExpertIntermediateSize, 7688)
	if sharedInter <= 0 {
		return MoEConfig{}, nil, fmt.Errorf("moe_shared_expert_intermediate_size must be positive, got %d", sharedInter)
	}
	nShared := optInt(raw.NSharedExperts, 1)
	if hasMoE && nShared != 1 {
		return MoEConfig{}, nil, fmt.Errorf("n_shared_experts=%d is not implemented for nemotron_h (only 1)", nShared)
	}
	var latentSize int
	if raw.MoELatentSize != nil {
		latentSize = *raw.MoELatentSize
		if latentSize <= 0 {
			return MoEConfig{}, nil, fmt.Errorf("moe_latent_size must be positive, got %d", latentSize)
		}
	}

	nGroup := optInt(raw.NGroup, 1)
	topKGroup := optInt(raw.TopKGroup, 1)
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
		LatentSize:               latentSize,
		Router:                   RouterSigmoid,
		NormTopKProb:             normTopK,
		NormTopKEps:              1e-20,
		RoutedScalingFactor:      routedScale,
		HasCorrectionBias:        true,
		NumGroups:                nGroup,
		TopKGroup:                topKGroup,
		GroupTopK:                2,
		SharedExpertIntermediate: sharedInter,
	}, isMoE, nil
}

func mergeOptInt(nameA, nameB string, a, b *int, def int) (int, error) {
	if a != nil && b != nil && *a != *b {
		return 0, fmt.Errorf("conflicting %s (%d) and %s (%d)", nameA, *a, nameB, *b)
	}
	if a != nil {
		return *a, nil
	}
	if b != nil {
		return *b, nil
	}
	return def, nil
}

func mergeOptBool(nameA, nameB string, a, b *bool, def bool) (bool, error) {
	if a != nil && b != nil && *a != *b {
		return false, fmt.Errorf("conflicting %s (%v) and %s (%v)", nameA, *a, nameB, *b)
	}
	if a != nil {
		return *a, nil
	}
	if b != nil {
		return *b, nil
	}
	return def, nil
}

func mergeOptFloat(nameA, nameB string, a, b *float64, def float64) (float64, error) {
	if a != nil && b != nil && *a != *b {
		return 0, fmt.Errorf("conflicting %s (%g) and %s (%g)", nameA, *a, nameB, *b)
	}
	if a != nil {
		return *a, nil
	}
	if b != nil {
		return *b, nil
	}
	return def, nil
}

// hunyuanUnreadAttentionHeadDim reports an attention_head_dim that changes nothing: the released HunYuan V1 configs repeat
// head_dim under that key, and the reference's modeling code reads only head_dim. A value that differs from head_dim is
// refused with the other families' message.
func hunyuanUnreadAttentionHeadDim(raw *rawLlamaConfig) bool {
	if raw.ModelType != "hunyuan_v1_dense" && raw.ModelType != "hunyuan_v1_moe" {
		return false
	}
	return raw.HeadDim > 0 && raw.HeadDim == *raw.AttentionHeadDim
}

func rejectNemotronHOnlyFields(raw *rawLlamaConfig) error {
	switch {
	case raw.HybridOverridePattern != "":
		return fmt.Errorf("hybrid_override_pattern is only implemented for nemotron_h, not %q", raw.ModelType)
	case raw.AttentionHeadDim != nil && !hunyuanUnreadAttentionHeadDim(raw):
		return fmt.Errorf("attention_head_dim is only implemented for nemotron_h, not %q", raw.ModelType)
	case raw.MLPHiddenAct != "":
		return fmt.Errorf("mlp_hidden_act is only implemented for nemotron_h, not %q", raw.ModelType)
	case raw.MambaHiddenAct != "":
		return fmt.Errorf("mamba_hidden_act is only implemented for nemotron_h, not %q", raw.ModelType)
	case raw.MambaNumHeads != nil:
		return fmt.Errorf("mamba_num_heads is only implemented for nemotron_h, not %q", raw.ModelType)
	case raw.MambaHeadDim != nil:
		return fmt.Errorf("mamba_head_dim is only implemented for nemotron_h, not %q", raw.ModelType)
	case raw.SSMStateSize != nil:
		return fmt.Errorf("ssm_state_size is only implemented for nemotron_h, not %q", raw.ModelType)
	case raw.NGroups != nil:
		return fmt.Errorf("n_groups is only implemented for nemotron_h, not %q", raw.ModelType)
	case raw.ConvKernel != nil:
		return fmt.Errorf("conv_kernel is only implemented for nemotron_h, not %q", raw.ModelType)
	case raw.Expand != nil:
		return fmt.Errorf("expand is only implemented for nemotron_h, not %q", raw.ModelType)
	case raw.ChunkSize != nil:
		return fmt.Errorf("chunk_size is only implemented for nemotron_h, not %q", raw.ModelType)
	case raw.UseConvBias != nil:
		return fmt.Errorf("use_conv_bias is only implemented for nemotron_h, not %q", raw.ModelType)
	case raw.UseBias != nil:
		return fmt.Errorf("use_bias is only implemented for nemotron_h, not %q", raw.ModelType)
	case raw.MoESharedExpertIntermediateSize != nil && raw.ModelType != "bailing_hybrid":
		return fmt.Errorf("moe_shared_expert_intermediate_size is only implemented for bailing_hybrid and nemotron_h, not %q", raw.ModelType)
	case raw.MoELatentSize != nil:
		return fmt.Errorf("moe_latent_size is only implemented for nemotron_h, not %q", raw.ModelType)
	case raw.TimeStepMin != nil && raw.ModelType != "granitemoehybrid":
		return fmt.Errorf("time_step_min is only implemented for granitemoehybrid and nemotron_h, not %q", raw.ModelType)
	case raw.MambaDtMin != nil:
		return fmt.Errorf("mamba_dt_min is only implemented for nemotron_h, not %q", raw.ModelType)
	default:
		return nil
	}
}
