// Config resolution and validation for C8 Mamba-2 hybrid decoders
// (granitemoehybrid and nemotron_h).

package config

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"strings"
)

// Mamba2Config holds the resolved Mamba-2 selective state space mixer
// hyperparameters (zero value for decoders without Mamba-2 layers).
type Mamba2Config struct {
	NumHeads       int        // number of SSM heads (mamba_n_heads)
	HeadDim        int        // per-head state projection width (mamba_d_head)
	StateSize      int        // SSM state dimension N (mamba_d_state)
	NumGroups      int        // B/C group count (mamba_n_groups; divides NumHeads)
	ConvKernelSize int        // depthwise causal conv1d width (mamba_d_conv >= 1)
	ConvBias       bool       // bias on conv1d (mamba_conv_bias)
	ProjBias       bool       // bias on in_proj and out_proj (mamba_proj_bias)
	ChunkSize      int        // chunk size validated from config (mamba_chunk_size > 0)
	TimeStepLimit  [2]float64 // [min, max] clamp on softplus(dt + dt_bias)
	RMSNormEps     float64    // epsilon for gated RMSNorm inside Mamba-2
	NormBeforeGate bool       // false gates by silu(z) before RMSNorm (granitemoehybrid)
	NormGroups     int        // number of RMSNorm groups across NumHeads*HeadDim (1 = full vector)
}

func isMamba2ModelType(modelType string) bool {
	return modelType == "granitemoehybrid" || modelType == "nemotron_h"
}

// normalizeGraniteMoeHybridRaw normalizes dense granitemoehybrid configs
// (num_local_experts == 0) that omit intermediate_size by supplying
// shared_intermediate_size before global dimension validation, and rejects
// granite-only or Mamba-2-only fields on other families.
func normalizeGraniteMoeHybridRaw(raw *rawLlamaConfig) error {
	if !isMamba2ModelType(raw.ModelType) {
		return rejectMamba2OnlyFields(raw)
	}
	if raw.ModelType == "nemotron_h" {
		if err := rejectGraniteMoeHybridOnlyFields(raw); err != nil {
			return err
		}
		return normalizeNemotronHRaw(raw)
	}
	if raw.ModelType == "granitemoehybrid" && raw.NumLocalExperts != nil && *raw.NumLocalExperts == 0 && raw.IntermediateSize == 0 {
		raw.IntermediateSize = optInt(raw.SharedIntermediateSize, 1024)
	}
	return rejectNemotronHOnlyFields(raw)
}

// resolveMamba2Config validates and resolves Mamba-2 mixer hyperparameters for
// granitemoehybrid and nemotron_h, rejecting unimplemented options by name.
func resolveMamba2Config(raw *rawLlamaConfig, rmsEps float64) (Mamba2Config, error) {
	if !isMamba2ModelType(raw.ModelType) {
		return Mamba2Config{}, nil
	}
	if raw.ModelType == "nemotron_h" {
		return resolveNemotronHMamba2(raw, rmsEps)
	}

	if raw.PositionEmbeddingType != nil {
		if *raw.PositionEmbeddingType != "" && *raw.PositionEmbeddingType != "rope" && *raw.PositionEmbeddingType != "nope" {
			return Mamba2Config{}, fmt.Errorf("position_embedding_type=%q is not implemented for %s (only null, nope, or rope)", *raw.PositionEmbeddingType, raw.ModelType)
		}
	}

	nHeads := optInt(raw.MambaNHeads, 128)
	if nHeads <= 0 {
		return Mamba2Config{}, fmt.Errorf("mamba_n_heads must be positive, got %d", nHeads)
	}
	nGroups := optInt(raw.MambaNGroups, 1)
	if nGroups <= 0 || nHeads%nGroups != 0 {
		return Mamba2Config{}, fmt.Errorf("mamba_n_groups (%d) must positively divide mamba_n_heads (%d)", nGroups, nHeads)
	}
	dState := optInt(raw.MambaDState, 256)
	if dState <= 0 {
		return Mamba2Config{}, fmt.Errorf("mamba_d_state must be positive, got %d", dState)
	}
	expand := optInt(raw.MambaExpand, 2)
	if expand <= 0 {
		return Mamba2Config{}, fmt.Errorf("mamba_expand must be positive, got %d", expand)
	}
	dInner := expand * raw.HiddenSize
	if dInner%nHeads != 0 {
		return Mamba2Config{}, fmt.Errorf("mamba_expand*hidden_size (%d) must be divisible by mamba_n_heads (%d)", dInner, nHeads)
	}

	dHead, err := parseMambaDHead(raw.MambaDHead, dInner/nHeads)
	if err != nil {
		return Mamba2Config{}, err
	}
	if dHead <= 0 || dHead*nHeads != dInner {
		return Mamba2Config{}, fmt.Errorf("mamba_d_head (%d) * mamba_n_heads (%d) != mamba_expand*hidden_size (%d)", dHead, nHeads, dInner)
	}

	dConv := optInt(raw.MambaDConv, 4)
	if dConv <= 0 {
		return Mamba2Config{}, fmt.Errorf("mamba_d_conv must be positive, got %d", dConv)
	}
	chunkSize := optInt(raw.MambaChunkSize, 256)
	if chunkSize <= 0 {
		return Mamba2Config{}, fmt.Errorf("mamba_chunk_size must be positive, got %d", chunkSize)
	}
	convBias := true
	if raw.MambaConvBias != nil {
		convBias = *raw.MambaConvBias
	}
	projBias := raw.MambaProjBias != nil && *raw.MambaProjBias

	dtLimit, err := parseTimeStepLimit(raw.TimeStepLimit)
	if err != nil {
		return Mamba2Config{}, err
	}

	return Mamba2Config{
		NumHeads:       nHeads,
		HeadDim:        dHead,
		StateSize:      dState,
		NumGroups:      nGroups,
		ConvKernelSize: dConv,
		ConvBias:       convBias,
		ProjBias:       projBias,
		ChunkSize:      chunkSize,
		TimeStepLimit:  dtLimit,
		RMSNormEps:     rmsEps,
		NormBeforeGate: false,
		NormGroups:     1,
	}, nil
}

// parseMambaDHead parses mamba_d_head, which HF allows to be an integer, "auto",
// or omitted/null (defaulting to autoVal = mamba_expand*hidden_size/mamba_n_heads).
func parseMambaDHead(raw json.RawMessage, autoVal int) (int, error) {
	if !hasJSONValue(raw) {
		return autoVal, nil
	}
	trimmed := bytes.TrimSpace(raw)
	var s string
	if err := json.Unmarshal(trimmed, &s); err == nil {
		if s == "auto" {
			return autoVal, nil
		}
		return 0, fmt.Errorf("mamba_d_head=%q is not valid (want positive integer or \"auto\")", s)
	}
	var n int
	if err := json.Unmarshal(trimmed, &n); err == nil {
		return n, nil
	}
	return 0, fmt.Errorf("parse mamba_d_head: unexpected JSON %s", string(trimmed))
}

// parseTimeStepLimit decodes time_step_limit: [min, max] where each element may
// be a JSON number, a string ("Infinity"/"-Infinity"), or transformers 5.x's
// {"__float__": "Infinity"} wrapper. Omitted or null defaults to [0, +Inf].
func parseTimeStepLimit(raw json.RawMessage) ([2]float64, error) {
	def := [2]float64{0.0, math.Inf(1)}
	if !hasJSONValue(raw) {
		return def, nil
	}
	var elems []json.RawMessage
	if err := json.Unmarshal(raw, &elems); err != nil {
		return def, fmt.Errorf("parse time_step_limit: %w", err)
	}
	if len(elems) != 2 {
		return def, fmt.Errorf("time_step_limit must have 2 elements, got %d", len(elems))
	}
	var lim [2]float64
	for i, el := range elems {
		v, err := parseJSONFloatOrInf(el)
		if err != nil {
			return def, fmt.Errorf("time_step_limit[%d]: %w", i, err)
		}
		if math.IsNaN(v) {
			return def, fmt.Errorf("time_step_limit[%d] must not be NaN", i)
		}
		lim[i] = v
	}
	if lim[0] > lim[1] {
		return def, fmt.Errorf("time_step_limit min (%g) > max (%g)", lim[0], lim[1])
	}
	return lim, nil
}

func parseJSONFloatOrInf(raw json.RawMessage) (float64, error) {
	trimmed := bytes.TrimSpace(raw)
	var f float64
	if err := json.Unmarshal(trimmed, &f); err == nil {
		return f, nil
	}
	var s string
	if err := json.Unmarshal(trimmed, &s); err == nil {
		return parseSpecialFloatString(s)
	}
	var wrapped struct {
		Float *string `json:"__float__"`
	}
	if err := json.Unmarshal(trimmed, &wrapped); err == nil && wrapped.Float != nil {
		return parseSpecialFloatString(*wrapped.Float)
	}
	return 0, fmt.Errorf("unexpected JSON %s", string(trimmed))
}

func parseSpecialFloatString(s string) (float64, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "inf", "+inf", "infinity", "+infinity":
		return math.Inf(1), nil
	case "-inf", "-infinity":
		return math.Inf(-1), nil
	default:
		return 0, fmt.Errorf("unsupported float token %q", s)
	}
}

// resolveGraniteMoeHybridLayerTypes resolves granitemoehybrid's per-layer
// operator list from layer_types / layers_block_type (mapping legacy "mamba" ->
// "linear_attention" and "attention" -> "full_attention"), defaulting all
// layers to "linear_attention" when neither is set.
func resolveGraniteMoeHybridLayerTypes(raw *rawLlamaConfig) ([]string, error) {
	n := raw.NumHiddenLayers
	if raw.SlidingWindow != nil && *raw.SlidingWindow > 0 {
		return nil, fmt.Errorf("sliding_window=%d is not implemented for %s", *raw.SlidingWindow, raw.ModelType)
	}

	normList := func(field string, list []string) ([]string, error) {
		if len(list) != n {
			return nil, fmt.Errorf("%s length (%d) != num_hidden_layers (%d)", field, len(list), n)
		}
		out := make([]string, n)
		for i, lt := range list {
			switch lt {
			case "mamba", "linear_attention":
				out[i] = "linear_attention"
			case "attention", "full_attention":
				out[i] = "full_attention"
			default:
				return nil, fmt.Errorf("%s[%d] = %q is not implemented for %s", field, i, lt, raw.ModelType)
			}
		}
		return out, nil
	}

	var fromTypes, fromBlocks []string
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
	if fromTypes != nil && fromBlocks != nil {
		for i := range n {
			if fromTypes[i] != fromBlocks[i] {
				return nil, fmt.Errorf("conflicting layer_types[%d]=%q and layers_block_type[%d]=%q", i, raw.LayerTypes[i], i, raw.LayersBlockType[i])
			}
		}
		return fromTypes, nil
	}
	if fromTypes != nil {
		return fromTypes, nil
	}
	if fromBlocks != nil {
		return fromBlocks, nil
	}

	out := make([]string, n)
	for i := range n {
		out[i] = "linear_attention"
	}
	return out, nil
}

func resolveGraniteMoeHybridMoE(raw *rawLlamaConfig, isMoE []bool) (MoEConfig, []bool, error) {
	if raw.NumExperts != nil {
		return MoEConfig{}, nil, fmt.Errorf("num_experts is not used by granitemoehybrid (use num_local_experts)")
	}
	if raw.MoEIntermediateSize != nil {
		return MoEConfig{}, nil, fmt.Errorf("moe_intermediate_size is not used by granitemoehybrid (use intermediate_size)")
	}
	if raw.SharedExpertIntermediateSize != nil {
		return MoEConfig{}, nil, fmt.Errorf("shared_expert_intermediate_size is not used by granitemoehybrid (use shared_intermediate_size)")
	}
	if raw.NormTopKProb != nil {
		return MoEConfig{}, nil, fmt.Errorf("norm_topk_prob is not used by granitemoehybrid")
	}
	if raw.DecoderSparseStep != nil || len(raw.MLPOnlyLayers) > 0 {
		return MoEConfig{}, nil, fmt.Errorf("decoder_sparse_step/mlp_only_layers is not implemented for granitemoehybrid")
	}

	sharedInter := optInt(raw.SharedIntermediateSize, 1024)
	if sharedInter <= 0 {
		return MoEConfig{}, nil, fmt.Errorf("shared_intermediate_size must be positive, got %d", sharedInter)
	}

	nExp := optInt(raw.NumLocalExperts, 8)
	if nExp < 0 {
		return MoEConfig{}, nil, fmt.Errorf("num_local_experts must be non-negative, got %d", nExp)
	}
	if nExp == 0 {
		// Dense GraniteMoeHybrid (num_local_experts == 0): shared_mlp only.
		return MoEConfig{
			SharedExpertIntermediate: sharedInter,
		}, isMoE, nil
	}

	topK := optInt(raw.NumExpertsPerTok, 2)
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
		TopKBeforeActivation:     true,
		RoutedScalingFactor:      1.0,
		SharedExpertIntermediate: sharedInter,
	}, isMoE, nil
}

func rejectGraniteMoeHybridOnlyFields(raw *rawLlamaConfig) error {
	switch {
	case raw.PositionEmbeddingType != nil && raw.ModelType != "cohere2":
		return fmt.Errorf("position_embedding_type is only implemented for granitemoehybrid and cohere2, not %q", raw.ModelType)
	case raw.SharedIntermediateSize != nil:
		return fmt.Errorf("shared_intermediate_size is only implemented for granitemoehybrid, not %q", raw.ModelType)
	case raw.MambaNHeads != nil:
		return fmt.Errorf("mamba_n_heads is only implemented for granitemoehybrid, not %q", raw.ModelType)
	case raw.MambaDState != nil:
		return fmt.Errorf("mamba_d_state is only implemented for granitemoehybrid, not %q", raw.ModelType)
	case hasJSONValue(raw.MambaDHead):
		return fmt.Errorf("mamba_d_head is only implemented for granitemoehybrid, not %q", raw.ModelType)
	default:
		return nil
	}
}

func rejectMamba2OnlyFields(raw *rawLlamaConfig) error {
	if err := rejectGraniteMoeHybridOnlyFields(raw); err != nil {
		return err
	}
	if err := rejectNemotronHOnlyFields(raw); err != nil {
		return err
	}
	switch {
	case raw.LayersBlockType != nil:
		return fmt.Errorf("layers_block_type is only implemented for granitemoehybrid and nemotron_h, not %q", raw.ModelType)
	case raw.MambaNGroups != nil:
		return fmt.Errorf("mamba_n_groups is only implemented for granitemoehybrid and nemotron_h, not %q", raw.ModelType)
	case raw.MambaDConv != nil:
		return fmt.Errorf("mamba_d_conv is only implemented for granitemoehybrid and nemotron_h, not %q", raw.ModelType)
	case raw.MambaExpand != nil:
		return fmt.Errorf("mamba_expand is only implemented for granitemoehybrid and nemotron_h, not %q", raw.ModelType)
	case raw.MambaChunkSize != nil:
		return fmt.Errorf("mamba_chunk_size is only implemented for granitemoehybrid and nemotron_h, not %q", raw.ModelType)
	case raw.MambaConvBias != nil:
		return fmt.Errorf("mamba_conv_bias is only implemented for granitemoehybrid and nemotron_h, not %q", raw.ModelType)
	case raw.MambaProjBias != nil:
		return fmt.Errorf("mamba_proj_bias is only implemented for granitemoehybrid and nemotron_h, not %q", raw.ModelType)
	case hasJSONValue(raw.TimeStepLimit):
		return fmt.Errorf("time_step_limit is only implemented for granitemoehybrid and nemotron_h, not %q", raw.ModelType)
	default:
		return nil
	}
}
