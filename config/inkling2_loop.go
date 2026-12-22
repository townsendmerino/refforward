// inkling2_loop (Inkling 2 Mini looped MoE transformer; config model_type
// "inkling2_loop_text" or multimodal wrapper "inkling2_loop", classes
// Inkling2LoopTextConfig and Inkling2LoopConfig).
//
// Each physical layer uses block attention residuals (AttnRes) over depth in
// place of a single residual stream, NoPE attention with hidden-state
// conditioned relative position bias, per-token softmax sinks, L2 head clipping,
// position log scaling on full-attention layers, static/dynamic causal short
// convolutions, and sigmoid-routed SITU (softcapped SwiGLU) MoE. Core layers
// [loop_layer_index_start, loop_layer_index_end) run loop_num_passes times,
// with passes after the first restarting from the pre-loop state and mixing
// cross-pass messages from the previous pass's blocks via low-rank tanh gates.
//
// The family resolves here, not through the shared per-cluster resolvers; class
// defaults match Inkling2LoopTextConfig in Hugging Face transformers.

package config

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"
)

// Inkling2LoopConfig holds the resolved inkling2_loop settings that no other
// family shares (zero value for every other decoder).
type Inkling2LoopConfig struct {
	PaddedVocabSize    int     // stored vocab_size rows of embed_tokens.weight (>= VocabSize)
	SWAHeads           int     // swa_num_attention_heads
	SWAKVHeads         int     // swa_num_key_value_heads
	SWAHeadDim         int     // swa_head_dim
	SlidingWindowSize  int     // sliding_window_size
	DRel               int     // d_rel: relative-state width per head
	RelExtent          int     // rel_extent: backward distance extent of full layers' bias
	LogScalingNFloor   int     // log_scaling_n_floor: position floor for full layers' log scaling
	LogScalingAlpha    float64 // log_scaling_alpha: strength of full layers' log scaling
	ConvKernelSize     int     // conv_kernel_size / sconv_kernel_size
	BlockSize          int     // n_layers_per_attn_res_block
	QKL2ClipThreshold  float64 // qk_l2_clip_threshold
	RelL2ClipThreshold float64 // rel_l2_clip_threshold
	MLPGateSoftcap     float64 // mlp_gate_softcap
	MLPUpSoftcap       float64 // mlp_up_softcap
	LoopStart          int     // loop_layer_index_start
	LoopEnd            int     // loop_layer_index_end
	LoopPasses         int     // loop_num_passes
	LoopGateRank       int     // loop_gate_rank
	IsSliding          []bool  // per physical layer: true for "hybrid_sliding", false for "hybrid"
}

// Enabled reports whether the decoder is an inkling2_loop model.
func (c Inkling2LoopConfig) Enabled() bool { return len(c.IsSliding) > 0 }

// inkling2LoopOnlyKeys are config keys defined only for inkling2_loop.
var inkling2LoopOnlyKeys = []string{
	"unpadded_vocab_size",
	"swa_num_attention_heads",
	"swa_num_key_value_heads",
	"swa_head_dim",
	"d_rel",
	"rel_extent",
	"log_scaling_n_floor",
	"log_scaling_alpha",
	"qk_l2_clip_threshold",
	"rel_l2_clip_threshold",
	"n_layers_per_attn_res_block",
	"mlp_gate_softcap",
	"mlp_up_softcap",
	"loop_layer_index_start",
	"loop_layer_index_end",
	"loop_num_passes",
	"loop_gate_rank",
	"loop_config",
}

// rejectInkling2LoopOnlyKeys refuses inkling2_loop-only config keys on other
// families so an Inkling 2 config is never silently misparsed.
func rejectInkling2LoopOnlyKeys(data []byte, modelType string) error {
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(data, &obj); err != nil {
		return nil
	}
	objs := []map[string]json.RawMessage{obj}
	if tc, ok := obj["text_config"]; ok {
		var inner map[string]json.RawMessage
		if json.Unmarshal(tc, &inner) == nil && inner != nil {
			objs = append(objs, inner)
		}
	}
	for _, o := range objs {
		for _, key := range inkling2LoopOnlyKeys {
			if _, ok := o[key]; ok {
				return fmt.Errorf("%s is only implemented for inkling2_loop, not %q", key, modelType)
			}
		}
	}
	return nil
}

type rawInkling2LoopSubConfig struct {
	CoreStart *int  `json:"core_start"`
	CoreEnd   *int  `json:"core_end"`
	NumPasses *int  `json:"num_passes"`
	GateRank  *int  `json:"gate_rank"`
	IsVarloop *bool `json:"is_varloop"`
}

// rawInkling2LoopConfig mirrors Inkling2LoopTextConfig. Nil pointers take class defaults.
type rawInkling2LoopConfig struct {
	ModelType              string                    `json:"model_type"`
	VocabSize              *int                      `json:"vocab_size"`
	UnpaddedVocabSize      *int                      `json:"unpadded_vocab_size"`
	HiddenSize             *int                      `json:"hidden_size"`
	NumHiddenLayers        *int                      `json:"num_hidden_layers"`
	NumAttentionHeads      *int                      `json:"num_attention_heads"`
	NumKeyValueHeads       *int                      `json:"num_key_value_heads"`
	HeadDim                *int                      `json:"head_dim"`
	SWANumAttentionHeads   *int                      `json:"swa_num_attention_heads"`
	SWANumKeyValueHeads    *int                      `json:"swa_num_key_value_heads"`
	SWAHeadDim             *int                      `json:"swa_head_dim"`
	SlidingWindowSize      *int                      `json:"sliding_window_size"`
	SlidingWindow          *int                      `json:"sliding_window"`
	DRel                   *int                      `json:"d_rel"`
	RelExtent              *int                      `json:"rel_extent"`
	LogScalingNFloor       *int                      `json:"log_scaling_n_floor"`
	LogScalingAlpha        *float64                  `json:"log_scaling_alpha"`
	LayerTypes             []string                  `json:"layer_types"`
	MaxPositionEmbeddings  *int                      `json:"max_position_embeddings"`
	RMSNormEps             *float64                  `json:"rms_norm_eps"`
	ConvKernelSize         *int                      `json:"conv_kernel_size"`
	SConvKernelSize        *int                      `json:"sconv_kernel_size"`
	HiddenAct              *string                   `json:"hidden_act"`
	MoEIntermediateSize    *int                      `json:"moe_intermediate_size"`
	IntermediateSize       *int                      `json:"intermediate_size"`
	NRoutedExperts         *int                      `json:"n_routed_experts"`
	NumLocalExperts        *int                      `json:"num_local_experts"`
	NumExpertsPerTok       *int                      `json:"num_experts_per_tok"`
	RouteScale             *float64                  `json:"route_scale"`
	RoutedScalingFactor    *float64                  `json:"routed_scaling_factor"`
	QKL2ClipThreshold      *float64                  `json:"qk_l2_clip_threshold"`
	RelL2ClipThreshold     *float64                  `json:"rel_l2_clip_threshold"`
	NLayersPerAttnResBlock *int                      `json:"n_layers_per_attn_res_block"`
	MLPGateSoftcap         *float64                  `json:"mlp_gate_softcap"`
	MLPUpSoftcap           *float64                  `json:"mlp_up_softcap"`
	FinalLogitSoftcapping  *float64                  `json:"final_logit_softcapping"`
	ScoringFunc            *string                   `json:"scoring_func"`
	TieWordEmbeddings      *bool                     `json:"tie_word_embeddings"`
	LoopLayerIndexStart    *int                      `json:"loop_layer_index_start"`
	LoopLayerIndexEnd      *int                      `json:"loop_layer_index_end"`
	LoopNumPasses          *int                      `json:"loop_num_passes"`
	LoopGateRank           *int                      `json:"loop_gate_rank"`
	LoopConfig             *rawInkling2LoopSubConfig `json:"loop_config"`
	TextConfig             json.RawMessage           `json:"text_config"`
	NSharedExperts         *int                      `json:"n_shared_experts"`
	QBias                  *bool                     `json:"q_bias"`
	OBias                  *bool                     `json:"o_bias"`
	UseValueNormNoGamma    *bool                     `json:"use_value_norm_no_gamma"`
	AttnResNormalizeValues *bool                     `json:"attn_res_normalize_values"`
}

func parseInkling2Loop(data []byte) (Llama, error) {
	var raw rawInkling2LoopConfig
	if err := json.Unmarshal(data, &raw); err != nil {
		return Llama{}, fmt.Errorf("parse inkling2_loop config JSON: %w", err)
	}
	if raw.ModelType == "inkling2_loop" && !isJSONNull(raw.TextConfig) {
		var inner rawInkling2LoopConfig
		if err := json.Unmarshal(raw.TextConfig, &inner); err != nil {
			return Llama{}, fmt.Errorf("parse inkling2_loop text_config: %w", err)
		}
		if inner.ModelType != "" && inner.ModelType != "inkling2_loop_text" {
			return Llama{}, fmt.Errorf("inkling2_loop text_config.model_type = %q, want \"inkling2_loop_text\"", inner.ModelType)
		}
		raw = inner
	}

	if raw.TieWordEmbeddings != nil && *raw.TieWordEmbeddings {
		return Llama{}, fmt.Errorf("tie_word_embeddings=true is not supported for inkling2_loop")
	}
	if raw.NSharedExperts != nil && *raw.NSharedExperts != 0 {
		return Llama{}, fmt.Errorf("n_shared_experts=%d is not supported for inkling2_loop", *raw.NSharedExperts)
	}
	if raw.QBias != nil && *raw.QBias {
		return Llama{}, fmt.Errorf("q_bias=true is not supported for inkling2_loop")
	}
	if raw.OBias != nil && *raw.OBias {
		return Llama{}, fmt.Errorf("o_bias=true is not supported for inkling2_loop")
	}
	if raw.UseValueNormNoGamma != nil && !*raw.UseValueNormNoGamma {
		return Llama{}, fmt.Errorf("use_value_norm_no_gamma=false is not supported for inkling2_loop")
	}
	if raw.AttnResNormalizeValues != nil && !*raw.AttnResNormalizeValues {
		return Llama{}, fmt.Errorf("attn_res_normalize_values=false is not supported for inkling2_loop")
	}
	if raw.ScoringFunc != nil && *raw.ScoringFunc != "sigmoid" {
		return Llama{}, fmt.Errorf("unsupported scoring_func %q for inkling2_loop (only sigmoid is implemented)", *raw.ScoringFunc)
	}
	if raw.HiddenAct != nil && *raw.HiddenAct != "silu" && *raw.HiddenAct != "situ" {
		return Llama{}, fmt.Errorf("unsupported hidden_act %q for inkling2_loop", *raw.HiddenAct)
	}

	var firstErr error
	pos := func(name string, p *int, def int) int {
		v := optInt(p, def)
		if v <= 0 && firstErr == nil {
			firstErr = fmt.Errorf("%s must be positive, got %d", name, v)
		}
		return v
	}
	optFloat := func(p *float64, def float64) float64 {
		if p != nil {
			return *p
		}
		return def
	}
	posFloat := func(name string, p *float64, def float64) float64 {
		v := optFloat(p, def)
		if (math.IsNaN(v) || math.IsInf(v, 0) || v <= 0) && firstErr == nil {
			firstErr = fmt.Errorf("%s must be finite and positive, got %g", name, v)
		}
		return v
	}

	paddedVocab := pos("vocab_size", raw.VocabSize, 201024)
	unpaddedVocab := pos("unpadded_vocab_size", raw.UnpaddedVocabSize, 200058)
	hidden := pos("hidden_size", raw.HiddenSize, 2304)
	nLayers := pos("num_hidden_layers", raw.NumHiddenLayers, 24)
	nHeads := pos("num_attention_heads", raw.NumAttentionHeads, 24)
	kvHeads := pos("num_key_value_heads", raw.NumKeyValueHeads, 8)
	headDim := pos("head_dim", raw.HeadDim, 128)
	swaHeads := pos("swa_num_attention_heads", raw.SWANumAttentionHeads, 24)
	swaKVHeads := pos("swa_num_key_value_heads", raw.SWANumKeyValueHeads, 8)
	swaHeadDim := pos("swa_head_dim", raw.SWAHeadDim, 128)
	maxPos := pos("max_position_embeddings", raw.MaxPositionEmbeddings, 1048576)

	swPtr := raw.SlidingWindowSize
	if swPtr == nil {
		swPtr = raw.SlidingWindow
	}
	slidingWindow := pos("sliding_window_size", swPtr, 1024)
	dRel := pos("d_rel", raw.DRel, 16)
	relExtent := pos("rel_extent", raw.RelExtent, 1024)
	logFloor := pos("log_scaling_n_floor", raw.LogScalingNFloor, 8192)
	blockSize := pos("n_layers_per_attn_res_block", raw.NLayersPerAttnResBlock, 6)

	convPtr := raw.ConvKernelSize
	if convPtr == nil {
		convPtr = raw.SConvKernelSize
	}
	convK := pos("conv_kernel_size", convPtr, 4)

	moeInterPtr := raw.MoEIntermediateSize
	if moeInterPtr == nil {
		moeInterPtr = raw.IntermediateSize
	}
	moeInter := pos("moe_intermediate_size", moeInterPtr, 1152)

	nExpPtr := raw.NRoutedExperts
	if nExpPtr == nil {
		nExpPtr = raw.NumLocalExperts
	}
	nExp := pos("n_routed_experts", nExpPtr, 128)
	topK := pos("num_experts_per_tok", raw.NumExpertsPerTok, 8)

	rmsEps := posFloat("rms_norm_eps", raw.RMSNormEps, 1e-6)
	qkClip := posFloat("qk_l2_clip_threshold", raw.QKL2ClipThreshold, 22.627416997969522)
	relClip := posFloat("rel_l2_clip_threshold", raw.RelL2ClipThreshold, 8.0)
	mlpGateCap := posFloat("mlp_gate_softcap", raw.MLPGateSoftcap, 4.0)
	mlpUpCap := posFloat("mlp_up_softcap", raw.MLPUpSoftcap, 25.0)
	finalSoftcap := posFloat("final_logit_softcapping", raw.FinalLogitSoftcapping, 30.0)

	routeScalePtr := raw.RouteScale
	if routeScalePtr == nil {
		routeScalePtr = raw.RoutedScalingFactor
	}
	routeScale := posFloat("route_scale", routeScalePtr, 8.0)

	logAlpha := optFloat(raw.LogScalingAlpha, 0.1)
	if (math.IsNaN(logAlpha) || math.IsInf(logAlpha, 0) || logAlpha < 0) && firstErr == nil {
		firstErr = fmt.Errorf("log_scaling_alpha must be finite and non-negative, got %g", logAlpha)
	}

	if firstErr != nil {
		return Llama{}, firstErr
	}

	if unpaddedVocab > paddedVocab {
		return Llama{}, fmt.Errorf("unpadded_vocab_size (%d) exceeds vocab_size (%d)", unpaddedVocab, paddedVocab)
	}
	if nHeads%kvHeads != 0 {
		return Llama{}, fmt.Errorf("num_attention_heads (%d) must be a multiple of num_key_value_heads (%d)", nHeads, kvHeads)
	}
	if swaHeads%swaKVHeads != 0 {
		return Llama{}, fmt.Errorf("swa_num_attention_heads (%d) must be a multiple of swa_num_key_value_heads (%d)", swaHeads, swaKVHeads)
	}
	if err := validateExpertCounts(nExp, topK); err != nil {
		return Llama{}, err
	}

	loopStart := optInt(raw.LoopLayerIndexStart, 6)
	loopEnd := optInt(raw.LoopLayerIndexEnd, 18)
	loopPasses := optInt(raw.LoopNumPasses, 3)
	loopGateRank := optInt(raw.LoopGateRank, 64)
	if lc := raw.LoopConfig; lc != nil {
		if lc.IsVarloop != nil && *lc.IsVarloop {
			return Llama{}, fmt.Errorf("loop_config.is_varloop=true is not implemented for inkling2_loop")
		}
		if lc.CoreStart != nil {
			loopStart = *lc.CoreStart
		}
		if lc.CoreEnd != nil {
			loopEnd = *lc.CoreEnd
		}
		if lc.NumPasses != nil {
			loopPasses = *lc.NumPasses
		}
		if lc.GateRank != nil {
			loopGateRank = *lc.GateRank
		}
	}

	if loopPasses < 1 {
		return Llama{}, fmt.Errorf("loop_num_passes (%d) must be at least 1", loopPasses)
	}
	if loopStart <= 0 || loopStart >= loopEnd || loopEnd > nLayers {
		return Llama{}, fmt.Errorf("invalid loop range [%d, %d) for num_hidden_layers=%d", loopStart, loopEnd, nLayers)
	}
	if loopStart%blockSize != 0 || loopEnd%blockSize != 0 {
		return Llama{}, fmt.Errorf("loop bounds [%d, %d) must be multiples of n_layers_per_attn_res_block (%d)", loopStart, loopEnd, blockSize)
	}
	if loopGateRank <= 0 {
		return Llama{}, fmt.Errorf("loop_gate_rank must be positive, got %d", loopGateRank)
	}

	isSliding := make([]bool, nLayers)
	if raw.LayerTypes == nil {
		for i := range nLayers {
			isSliding[i] = (i+1)%6 != 0
		}
	} else {
		if len(raw.LayerTypes) != nLayers {
			return Llama{}, fmt.Errorf("layer_types length (%d) != num_hidden_layers (%d)", len(raw.LayerTypes), nLayers)
		}
		for i, lt := range raw.LayerTypes {
			switch lt {
			case "hybrid_sliding":
				isSliding[i] = true
			case "hybrid":
				isSliding[i] = false
			default:
				return Llama{}, fmt.Errorf("unsupported inkling2_loop layer_type %q at layer %d (want \"hybrid\" or \"hybrid_sliding\")", lt, i)
			}
		}
	}

	layers := make([]LayerConfig, nLayers)
	for i, swa := range isSliding {
		lc := LayerConfig{
			NumAttentionHeads: nHeads,
			NumKeyValueHeads:  kvHeads,
			HeadDim:           headDim,
			IsMoE:             true,
			NormPlacement:     NormPre,
		}
		if swa {
			lc.NumAttentionHeads = swaHeads
			lc.NumKeyValueHeads = swaKVHeads
			lc.HeadDim = swaHeadDim
			lc.SlidingWindow = slidingWindow
		}
		layers[i] = lc
	}

	return Llama{
		ModelType:             "inkling2_loop",
		VocabSize:             unpaddedVocab,
		HiddenSize:            hidden,
		NumHiddenLayers:       nLayers,
		NumAttentionHeads:     nHeads,
		NumKeyValueHeads:      kvHeads,
		HeadDim:               headDim,
		IntermediateSize:      moeInter,
		MaxPositionEmbeddings: maxPos,
		NormKind:              NormRMS,
		RMSNormEps:            rmsEps,
		TieWordEmbeddings:     false,
		HiddenAct:             ActSiLU,
		AttnOutputGate:        true,
		AttnGateAct:           AttnGateSigmoid,
		EmbeddingMultiplier:   1.0,
		EmbedNorm:             true,
		EmbedNormEps:          rmsEps,
		AttentionScale:        1.0 / math.Sqrt(float64(headDim)),
		ResidualMultiplier:    1.0,
		LogitsScaling:         1.0,
		LogitScale:            1.0,
		FinalLogitSoftcap:     finalSoftcap,
		NormPlacement:         NormPre,
		MoE: MoEConfig{
			NumExperts:          nExp,
			NumExpertsPerTok:    topK,
			IntermediateSize:    moeInter,
			Router:              RouterSigmoid,
			NormTopKProb:        true,
			NormTopKEps:         1e-20,
			RoutedScalingFactor: routeScale,
			HasCorrectionBias:   true,
		},
		Inkling2Loop: Inkling2LoopConfig{
			PaddedVocabSize:    paddedVocab,
			SWAHeads:           swaHeads,
			SWAKVHeads:         swaKVHeads,
			SWAHeadDim:         swaHeadDim,
			SlidingWindowSize:  slidingWindow,
			DRel:               dRel,
			RelExtent:          relExtent,
			LogScalingNFloor:   logFloor,
			LogScalingAlpha:    logAlpha,
			ConvKernelSize:     convK,
			BlockSize:          blockSize,
			QKL2ClipThreshold:  qkClip,
			RelL2ClipThreshold: relClip,
			MLPGateSoftcap:     mlpGateCap,
			MLPUpSoftcap:       mlpUpCap,
			LoopStart:          loopStart,
			LoopEnd:            loopEnd,
			LoopPasses:         loopPasses,
			LoopGateRank:       loopGateRank,
			IsSliding:          slices.Clone(isSliding),
		},
		Layers: layers,
	}, nil
}
