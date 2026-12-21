// Raw JSON config structs mirroring Hugging Face config.json files for all
// supported causal decoder families. Pointer fields distinguish "absent" from a
// zero value where the HF default differs from Go's zero.

package config

import (
	"bytes"
	"encoding/json"
	"fmt"
)

type rawLlamaConfig struct {
	ModelType              string          `json:"model_type"`
	VocabSize              int             `json:"vocab_size"`
	HiddenSize             int             `json:"hidden_size"`
	NumHiddenLayers        int             `json:"num_hidden_layers"`
	NumAttentionHeads      int             `json:"num_attention_heads"`
	NumKeyValueHeads       optNullableInt  `json:"num_key_value_heads"`
	HeadDim                int             `json:"head_dim"`
	IntermediateSize       int             `json:"intermediate_size"`
	MaxPositionEmbeddings  int             `json:"max_position_embeddings"`
	RMSNormEps             *float64        `json:"rms_norm_eps"`
	RopeTheta              *float64        `json:"rope_theta"`
	RopeScaling            *rawRopeCfg     `json:"rope_scaling"`
	RopeParameters         json.RawMessage `json:"rope_parameters"`
	PartialRotaryFactor    *float64        `json:"partial_rotary_factor"`
	TieWordEmbeddings      *bool           `json:"tie_word_embeddings"`
	AttentionBias          *bool           `json:"attention_bias"`
	Bias                   *bool           `json:"bias"`
	MLPBias                bool            `json:"mlp_bias"`
	HiddenAct              string          `json:"hidden_act"`
	HeadwiseAttnOutputGate *bool           `json:"headwise_attn_output_gate"`
	GateAttnActMode        string          `json:"gate_attn_act_mode"`
	SlidingWindow          *int            `json:"sliding_window"`
	UseSlidingWindow       *bool           `json:"use_sliding_window"`
	MaxWindowLayers        *int            `json:"max_window_layers"`
	LayerTypes             []string        `json:"layer_types"`
	NoRopeLayers           []int           `json:"no_rope_layers"`
	NoRopeLayerInterval    *int            `json:"no_rope_layer_interval"`
	EmbeddingMultiplier    *float64        `json:"embedding_multiplier"`
	AttentionMultiplier    *float64        `json:"attention_multiplier"`
	ResidualMultiplier     *float64        `json:"residual_multiplier"`
	LogitsScaling          *float64        `json:"logits_scaling"`

	// Cohere / Cohere2 fields.
	LayerNormEps         *float64       `json:"layer_norm_eps"`
	LogitScale           *float64       `json:"logit_scale"`
	UseQKNorm            *bool          `json:"use_qk_norm"`
	SlidingWindowPattern optIntOrString `json:"sliding_window_pattern"`

	// GPT-2 fields.
	NEmbd                      *int     `json:"n_embd"`
	NLayer                     *int     `json:"n_layer"`
	NHead                      *int     `json:"n_head"`
	NPositions                 *int     `json:"n_positions"`
	NInner                     *int     `json:"n_inner"`
	LayerNormEpsilon           *float64 `json:"layer_norm_epsilon"`
	ActivationFunction         string   `json:"activation_function"`
	ScaleAttnWeights           *bool    `json:"scale_attn_weights"`
	ScaleAttnByInverseLayerIdx *bool    `json:"scale_attn_by_inverse_layer_idx"`
	ReorderAndUpcastAttn       *bool    `json:"reorder_and_upcast_attn"`
	AddCrossAttention          *bool    `json:"add_cross_attention"`

	// C3 sparse MoE fields.
	NumExperts                   *int            `json:"num_experts"`
	NumLocalExperts              *int            `json:"num_local_experts"`
	NRoutedExperts               *int            `json:"n_routed_experts"`
	NumExpertsPerTok             *int            `json:"num_experts_per_tok"`
	MoEIntermediateSize          *int            `json:"moe_intermediate_size"`
	IntermediateSizeMLP          *int            `json:"intermediate_size_mlp"`
	NSharedExperts               *int            `json:"n_shared_experts"`
	SharedExpertIntermediateSize *int            `json:"shared_expert_intermediate_size"`
	NormTopKProb                 *bool           `json:"norm_topk_prob"`
	DecoderSparseStep            *int            `json:"decoder_sparse_step"`
	MLPOnlyLayers                []int           `json:"mlp_only_layers"`
	FirstKDenseReplace           *int            `json:"first_k_dense_replace"`
	MoELayers                    []int           `json:"moe_layers"`
	InterleaveMoELayerStep       *int            `json:"interleave_moe_layer_step"`
	MLPLayerTypes                []string        `json:"mlp_layer_types"`
	NGroup                       *int            `json:"n_group"`
	TopKGroup                    *int            `json:"topk_group"`
	RoutedScalingFactor          *float64        `json:"routed_scaling_factor"`
	MoERoutedScalingFactor       *float64        `json:"moe_routed_scaling_factor"`
	MoEApplyRouterWeightOnInput  *bool           `json:"moe_apply_router_weight_on_input"`
	MoERouterLogitSoftcapping    *float64        `json:"moe_router_logit_softcapping"`
	RouterScoreFunction          string          `json:"router_score_function"`
	RouterExpertBias             *bool           `json:"router_expert_bias"`
	QKVBias                      *bool           `json:"qkv_bias"`
	AttentionSink                *bool           `json:"attention_sink"`
	SoftmaxType                  string          `json:"softmax_type"`
	NoRopeLayerIndices           []int           `json:"no_rope_layer_indices"`
	AttentionChunkSize           *int            `json:"attention_chunk_size"`
	AttnTemperatureTuning        *bool           `json:"attn_temperature_tuning"`
	FloorScale                   *int            `json:"floor_scale"`
	AttnScale                    *float64        `json:"attn_scale"`
	NumAttentionHeadsPerLayer    []int           `json:"num_attention_heads_per_layer"`
	Gating                       json.RawMessage `json:"gating"`
	GatingTypes                  []string        `json:"gating_types"`
	SWAAttentionSinkEnabled      *bool           `json:"swa_attention_sink_enabled"`
	SWARopeParameters            *rawRopeCfg     `json:"swa_rope_parameters"`
	NumNextnPredictLayers        *int            `json:"num_nextn_predict_layers"`
	NumMTPLayers                 *int            `json:"num_mtp_layers"`

	// C6 Gemma 1-4 fields.
	HiddenActivation           string                         `json:"hidden_activation"`
	PostNormEps                *float64                       `json:"post_norm_eps"`
	QKScaleFactor              *float64                       `json:"qk_scale_factor"`
	OutputMultiplier           *float64                       `json:"output_multiplier"`
	LayerRoPETheta             []float64                      `json:"layer_rope_theta"`
	NumLoops                   *int                           `json:"num_loops"`
	SkipLoopFinalNorm          *bool                          `json:"skip_loop_final_norm"`
	QueryPreAttnScalar         *float64                       `json:"query_pre_attn_scalar"`
	AttnLogitSoftcapping       optNullableFloat               `json:"attn_logit_softcapping"`
	FinalLogitSoftcapping      optNullableFloat               `json:"final_logit_softcapping"`
	UseBidirectionalAttention  json.RawMessage                `json:"use_bidirectional_attention"`
	SlidingWindowPatternLegacy *int                           `json:"_sliding_window_pattern"`
	RopeLocalBaseFreq          *float64                       `json:"rope_local_base_freq"`
	AttentionKEqV              *bool                          `json:"attention_k_eq_v"`
	GlobalHeadDim              *int                           `json:"global_head_dim"`
	NumGlobalKeyValueHeads     *int                           `json:"num_global_key_value_heads"`
	NumKVSharedLayers          *int                           `json:"num_kv_shared_layers"`
	UseDoubleWideMLP           *bool                          `json:"use_double_wide_mlp"`
	HiddenSizePerLayerInput    *int                           `json:"hidden_size_per_layer_input"`
	VocabSizePerLayerInput     *int                           `json:"vocab_size_per_layer_input"`
	EnableMoEBlock             *bool                          `json:"enable_moe_block"`
	TopKExperts                *int                           `json:"top_k_experts"`
	PerLayerConfig             map[string]rawPerLayerOverride `json:"per_layer_config"`

	// C7 Multi-head Latent Attention (DeepSeek V2 / V3, Kimi K2) fields.
	QLoRARank      optNullableInt `json:"q_lora_rank"`
	KVLoRARank     *int           `json:"kv_lora_rank"`
	QKNopeHeadDim  *int           `json:"qk_nope_head_dim"`
	QKRopeHeadDim  *int           `json:"qk_rope_head_dim"`
	VHeadDim       *int           `json:"v_head_dim"`
	QKHeadDim      *int           `json:"qk_head_dim"`
	RopeInterleave *bool          `json:"rope_interleave"`
	TopKMethod     string         `json:"topk_method"`
	ScoringFunc    string         `json:"scoring_func"`
	MoELayerFreq   *int           `json:"moe_layer_freq"`

	// C8 LFM2 short-convolution hybrid fields.
	NormEps               *float64         `json:"norm_eps"`
	ConvBias              *bool            `json:"conv_bias"`
	ConvLCache            *int             `json:"conv_L_cache"`
	BlockMultipleOf       *int             `json:"block_multiple_of"`
	BlockFFNDimMultiplier optNullableFloat `json:"block_ffn_dim_multiplier"`
	BlockAutoAdjustFFDim  *bool            `json:"block_auto_adjust_ff_dim"`
	FullAttnIdxs          []int            `json:"full_attn_idxs"`
	BlockFFDim            *int             `json:"block_ff_dim"`
	TieEmbedding          *bool            `json:"tie_embedding"`

	// C8 Mamba-2 hybrid fields (granitemoehybrid and nemotron_h).
	PositionEmbeddingType           *string         `json:"position_embedding_type"`
	LayersBlockType                 []string        `json:"layers_block_type"`
	SharedIntermediateSize          *int            `json:"shared_intermediate_size"`
	MambaNHeads                     *int            `json:"mamba_n_heads"`
	MambaNGroups                    *int            `json:"mamba_n_groups"`
	MambaDState                     *int            `json:"mamba_d_state"`
	MambaDHead                      json.RawMessage `json:"mamba_d_head"`
	MambaDConv                      *int            `json:"mamba_d_conv"`
	MambaExpand                     *int            `json:"mamba_expand"`
	MambaChunkSize                  *int            `json:"mamba_chunk_size"`
	MambaConvBias                   *bool           `json:"mamba_conv_bias"`
	MambaProjBias                   *bool           `json:"mamba_proj_bias"`
	TimeStepLimit                   json.RawMessage `json:"time_step_limit"`
	TimeStepMin                     *float64        `json:"time_step_min"`
	MambaDtMin                      *float64        `json:"mamba_dt_min"`
	HybridOverridePattern           string          `json:"hybrid_override_pattern"`
	AttentionHeadDim                *int            `json:"attention_head_dim"`
	MLPHiddenAct                    string          `json:"mlp_hidden_act"`
	MambaHiddenAct                  string          `json:"mamba_hidden_act"`
	MambaNumHeads                   *int            `json:"mamba_num_heads"`
	MambaHeadDim                    *int            `json:"mamba_head_dim"`
	SSMStateSize                    *int            `json:"ssm_state_size"`
	NGroups                         *int            `json:"n_groups"`
	ConvKernel                      *int            `json:"conv_kernel"`
	Expand                          *int            `json:"expand"`
	ChunkSize                       *int            `json:"chunk_size"`
	UseConvBias                     *bool           `json:"use_conv_bias"`
	UseBias                         *bool           `json:"use_bias"`
	MoESharedExpertIntermediateSize *int            `json:"moe_shared_expert_intermediate_size"`
	MoELatentSize                   *int            `json:"moe_latent_size"`
	// C8 Gated DeltaNet hybrid fields.
	AttnOutputGate        *bool `json:"attn_output_gate"`
	UseGatedAttention     *bool `json:"use_gated_attention"`
	FullAttentionInterval *int  `json:"full_attention_interval"`
	LinearConvKernelDim   *int  `json:"linear_conv_kernel_dim"`
	LinearKeyHeadDim      *int  `json:"linear_key_head_dim"`
	LinearValueHeadDim    *int  `json:"linear_value_head_dim"`
	LinearNumKeyHeads     *int  `json:"linear_num_key_heads"`
	LinearNumValueHeads   *int  `json:"linear_num_value_heads"`
	LinearAllowNegEigval  *bool `json:"linear_allow_neg_eigval"`
	// C8 Kimi Delta Attention hybrid (bailing_hybrid) fields.
	LayerGroupSize               *int     `json:"layer_group_size"`
	ShortConvKernelSize          *int     `json:"short_conv_kernel_size"`
	NoKDALoRA                    *bool    `json:"no_kda_lora"`
	KDASafeGate                  *bool    `json:"kda_safe_gate"`
	KDALowerBound                *float64 `json:"kda_lower_bound"`
	GatedAttnProjGranularityType string   `json:"gated_attention_proj_granularity_type"`
	NumSharedExperts             *int     `json:"num_shared_experts"`

	// C12 dense decoder fields (Seed-OSS, StableLM, OLMo, StarCoder2, GPTBigCode, Qwen 1).
	AttentionOutBias    *bool            `json:"attention_out_bias"`
	UseQKVBias          *bool            `json:"use_qkv_bias"`
	QKLayerNorm         *bool            `json:"qk_layernorm"`
	UseParallelResidual *bool            `json:"use_parallel_residual"`
	ClipQKV             optNullableFloat `json:"clip_qkv"`
	MoETopK             optIntOrInts     `json:"moe_topk"`
	NormEpsilon         *float64         `json:"norm_epsilon"`
	MultiQuery          *bool            `json:"multi_query"`
	KVChannels          *int             `json:"kv_channels"`
	RotaryEmbBase       *float64         `json:"rotary_emb_base"`
	RotaryPct           *float64         `json:"rotary_pct"`
	SeqLength           *int             `json:"seq_length"`
	UseDynamicNTK       *bool            `json:"use_dynamic_ntk"`
	UseLognAttn         *bool            `json:"use_logn_attn"`
	NoBias              *bool            `json:"no_bias"`

	// C14 LFM3 field (the family otherwise reuses LFM2's norm_eps, conv_bias,
	// conv_L_cache and tie_embedding).
	UseSandwichNorm *bool `json:"use_sandwich_norm"`
	// C14 Native Sparse Attention fields (llama-nsa).
	BlockSize     *int    `json:"block_size"`
	BlockCounts   *int    `json:"block_counts"`
	WindowSize    *int    `json:"window_size"`
	InferenceMode *string `json:"inference_mode"`
}

// optIntOrString is a config value that Hugging Face types as "int or str"
// (sliding_window_pattern: an integer period on Cohere2, Gemma 3, and EXAONE 4,
// or a letter pattern such as "LLLG" on released EXAONE 4 configs). Val is set
// for an integer, Str for a string, and neither for an absent or null key.
type optIntOrString struct {
	Val *int
	Str *string
}

func (o *optIntOrString) UnmarshalJSON(data []byte) error {
	trimmed := bytes.TrimSpace(data)
	if bytes.Equal(trimmed, []byte("null")) {
		return nil
	}
	if len(trimmed) > 0 && trimmed[0] == '"' {
		var s string
		if err := json.Unmarshal(trimmed, &s); err != nil {
			return err
		}
		o.Str = &s
		return nil
	}
	var v int
	if err := json.Unmarshal(trimmed, &v); err != nil {
		return err
	}
	o.Val = &v
	return nil
}

// intOr returns the integer value, def when the key is absent or null, and an
// error naming field when the config holds a string.
func (o optIntOrString) intOr(field string, def int) (int, error) {
	if o.Str != nil {
		return 0, fmt.Errorf("%s=%q (a string) is not implemented; only an integer period is", field, *o.Str)
	}
	if o.Val != nil {
		return *o.Val, nil
	}
	return def, nil
}

// rawRopeCfg is a single rope_scaling / rope_parameters object.
type rawRopeCfg struct {
	RopeType                      string    `json:"rope_type"`
	Type                          string    `json:"type"`
	RopeTheta                     *float64  `json:"rope_theta"`
	PartialRotaryFactor           *float64  `json:"partial_rotary_factor"`
	MRoPESection                  []int     `json:"mrope_section"`
	MRoPEInterleaved              *bool     `json:"mrope_interleaved"`
	Factor                        *float64  `json:"factor"`
	Alpha                         *float64  `json:"alpha"`
	OriginalMaxPositionEmbeddings *int      `json:"original_max_position_embeddings"`
	LowFreqFactor                 *float64  `json:"low_freq_factor"`
	HighFreqFactor                *float64  `json:"high_freq_factor"`
	BetaFast                      *float64  `json:"beta_fast"`
	BetaSlow                      *float64  `json:"beta_slow"`
	AttentionFactor               *float64  `json:"attention_factor"`
	MScale                        *float64  `json:"mscale"`
	MScaleAllDim                  *float64  `json:"mscale_all_dim"`
	Truncate                      *bool     `json:"truncate"`
	Llama4ScalingBeta             *float64  `json:"llama_4_scaling_beta"`
	ShortFactor                   []float64 `json:"short_factor"`
	LongFactor                    []float64 `json:"long_factor"`
}
