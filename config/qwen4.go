// C14: qwen4_moe, the text decoder of Qwen4-Exp (config model_type
// "qwen4_moe_text", class Qwen4MoeTextConfig).
//
// The residual stream is hc_count parallel copies of the hidden state
// ("hyper-connections"). Each sublayer reads one hidden-size vector mixed out of
// the streams by a learned gate and writes back into every stream with its own
// weight, so a layer has no pre-norm and the model has no final norm: a last
// mixer takes their place. Layers are Gated DeltaNet linear attention
// (Qwen3.5's, with a configurable output gate) or attention whose mask is a
// per-query top-k selection over mean-pooled key blocks (the QSA indexer), and
// every layer ends in a sparse MoE with a sigmoid-gated shared expert
// (Qwen2-MoE's). Layers named in ple_layer_ids first add hashed n-gram
// embeddings of the token ids to the streams.
//
// The family resolves here, not through the shared per-cluster resolvers: it
// reads none of their keys beyond the common sizes. Class defaults quoted are
// Qwen4MoeTextConfig's.

package config

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"slices"
)

// Qwen4Config holds the resolved qwen4_moe settings that no other family has
// (zero value for every other decoder).
type Qwen4Config struct {
	HCCount   int // residual streams (hc_count, > 1)
	HCLowRank int // rank of the hyper-connection input mixer (hc_lowrank)

	// PLELayerIndex[i] is layer i's position in the sorted ple_layer_ids, or -1
	// when the layer has no per-layer n-gram embedding.
	PLELayerIndex     []int
	PLEEmbedDim       int   // width of the concatenated n-gram head embeddings
	PLEConvKernel     int   // kernel of the PLE depthwise convolution; its dilation is NGramSize
	NGramSize         int   // largest n-gram hashed
	HeadsPerNGram     int   // hash heads per n-gram order
	NGramVocabBase    int   // head vocabulary sizes are the primes from this value upward
	NGramVocabDivisor int   // the summed head vocabularies are padded to a multiple of this
	Seed              int64 // seed of the per-layer hash multipliers
	EOSTokenID        int   // token that resets the n-gram context (first entry of a list)

	IndexerHeads         int // query heads of the QSA indexer
	IndexerHeadDim       int // width of an indexer query or key head
	IndexerBudget        int // tokens selected from complete key blocks per query
	IndexerCompressRatio int // tokens averaged into one key block

	// LinearGateSigmoid selects sigmoid for the output gate of linear attention
	// (output_gate_type); false is SiLU.
	LinearGateSigmoid bool
}

// Enabled reports whether the decoder is a qwen4_moe model.
func (q Qwen4Config) Enabled() bool { return q.HCCount > 0 }

// qwen4OnlyKeys are the config keys only Qwen4MoeTextConfig defines.
var qwen4OnlyKeys = []string{
	"hc_count", "hc_lowrank",
	"ple_layer_ids", "ple_embed_dim", "ple_conv_kernel_size",
	"ngram_size", "heads_per_ngram", "ngram_vocab_size_base", "make_ngram_vocab_size_divisible_by", "split_ngram_parts",
	"indexer_n_heads", "indexer_kv_heads", "indexer_head_dim", "indexer_budget", "indexer_compress_ratio",
	"output_gate_type", "mtp_layer_types", "mtp_num_hidden_layers",
}

// rejectQwen4OnlyKeys refuses the qwen4_moe keys on every other family, at the
// top level and inside a wrapper's text_config, so a config written for
// qwen4_moe is not silently read as a plainer model.
func rejectQwen4OnlyKeys(data []byte, modelType string) error {
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(data, &obj); err != nil {
		return nil // parseRawConfig has already reported malformed JSON
	}
	objs := []map[string]json.RawMessage{obj}
	if tc, ok := obj["text_config"]; ok {
		var inner map[string]json.RawMessage
		if json.Unmarshal(tc, &inner) == nil && inner != nil {
			objs = append(objs, inner)
		}
	}
	for _, o := range objs {
		for _, key := range qwen4OnlyKeys {
			if _, ok := o[key]; ok {
				return fmt.Errorf("%s is only implemented for qwen4_moe, not %q", key, modelType)
			}
		}
	}
	return nil
}

// rawQwen4Config mirrors Qwen4MoeTextConfig. A nil pointer is an absent (or
// null) key, which takes the class default.
type rawQwen4Config struct {
	VocabSize             *int            `json:"vocab_size"`
	HiddenSize            *int            `json:"hidden_size"`
	NumHiddenLayers       *int            `json:"num_hidden_layers"`
	NumAttentionHeads     *int            `json:"num_attention_heads"`
	NumKeyValueHeads      *int            `json:"num_key_value_heads"`
	HeadDim               *int            `json:"head_dim"`
	HiddenAct             *string         `json:"hidden_act"`
	MaxPositionEmbeddings *int            `json:"max_position_embeddings"`
	RMSNormEps            *float64        `json:"rms_norm_eps"`
	TieWordEmbeddings     *bool           `json:"tie_word_embeddings"`
	AttentionBias         *bool           `json:"attention_bias"`
	RopeParameters        json.RawMessage `json:"rope_parameters"`
	RopeScaling           json.RawMessage `json:"rope_scaling"`
	RopeTheta             *float64        `json:"rope_theta"`
	PartialRotaryFactor   *float64        `json:"partial_rotary_factor"`
	EOSTokenID            json.RawMessage `json:"eos_token_id"`

	LinearConvKernelDim *int `json:"linear_conv_kernel_dim"`
	LinearKeyHeadDim    *int `json:"linear_key_head_dim"`
	LinearValueHeadDim  *int `json:"linear_value_head_dim"`
	LinearNumKeyHeads   *int `json:"linear_num_key_heads"`
	LinearNumValueHeads *int `json:"linear_num_value_heads"`

	MoEIntermediateSize          *int  `json:"moe_intermediate_size"`
	SharedExpertIntermediateSize *int  `json:"shared_expert_intermediate_size"`
	NumExpertsPerTok             *int  `json:"num_experts_per_tok"`
	NumExperts                   *int  `json:"num_experts"`
	NormTopKProb                 *bool `json:"norm_topk_prob"`

	LayerTypes            []string `json:"layer_types"`
	FullAttentionInterval *int     `json:"full_attention_interval"`

	HCCount                       *int   `json:"hc_count"`
	HCLowRank                     *int   `json:"hc_lowrank"`
	PLELayerIDs                   []int  `json:"ple_layer_ids"`
	PLEEmbedDim                   *int   `json:"ple_embed_dim"`
	PLEConvKernelSize             *int   `json:"ple_conv_kernel_size"`
	NGramSize                     *int   `json:"ngram_size"`
	HeadsPerNGram                 *int   `json:"heads_per_ngram"`
	NGramVocabSizeBase            *int   `json:"ngram_vocab_size_base"`
	MakeNGramVocabSizeDivisibleBy *int   `json:"make_ngram_vocab_size_divisible_by"`
	Seed                          *int64 `json:"seed"`
	SplitNGramParts               *int   `json:"split_ngram_parts"`

	IndexerNHeads        optNullableInt `json:"indexer_n_heads"`
	IndexerKVHeads       optNullableInt `json:"indexer_kv_heads"`
	IndexerHeadDim       optNullableInt `json:"indexer_head_dim"`
	IndexerBudget        optNullableInt `json:"indexer_budget"`
	IndexerCompressRatio optNullableInt `json:"indexer_compress_ratio"`

	OutputGateType *string `json:"output_gate_type"`

	NumMTPLayers       *int            `json:"num_mtp_layers"`
	MTPNumHiddenLayers *int            `json:"mtp_num_hidden_layers"`
	MTPLayerTypes      []string        `json:"mtp_layer_types"`
	MTP                json.RawMessage `json:"mtp"`
}

func isJSONNull(raw json.RawMessage) bool {
	trimmed := bytes.TrimSpace(raw)
	return len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null"))
}

// parseQwen4Moe resolves a qwen4_moe_text config.json with Qwen4MoeTextConfig's
// class defaults and validate_architecture's rules, and rejects by name what the
// forward does not implement.
func parseQwen4Moe(data []byte) (Llama, error) {
	var raw rawQwen4Config
	if err := json.Unmarshal(data, &raw); err != nil {
		return Llama{}, fmt.Errorf("parse qwen4_moe config JSON: %w", err)
	}

	positive := func(name string, p *int, def int) (int, error) {
		v := optInt(p, def)
		if v <= 0 {
			return 0, fmt.Errorf("%s must be positive, got %d", name, v)
		}
		return v, nil
	}
	var firstErr error
	pos := func(name string, p *int, def int) int {
		v, err := positive(name, p, def)
		if err != nil && firstErr == nil {
			firstErr = err
		}
		return v
	}

	vocab := pos("vocab_size", raw.VocabSize, 248320)
	hidden := pos("hidden_size", raw.HiddenSize, 2048)
	nLayers := pos("num_hidden_layers", raw.NumHiddenLayers, 40)
	nHeads := pos("num_attention_heads", raw.NumAttentionHeads, 16)
	kvHeads := pos("num_key_value_heads", raw.NumKeyValueHeads, 2)
	headDim := pos("head_dim", raw.HeadDim, 256)
	maxPos := pos("max_position_embeddings", raw.MaxPositionEmbeddings, 32768)
	convK := pos("linear_conv_kernel_dim", raw.LinearConvKernelDim, 4)
	kHeadDim := pos("linear_key_head_dim", raw.LinearKeyHeadDim, 128)
	vHeadDim := pos("linear_value_head_dim", raw.LinearValueHeadDim, 128)
	nKHeads := pos("linear_num_key_heads", raw.LinearNumKeyHeads, 16)
	nVHeads := pos("linear_num_value_heads", raw.LinearNumValueHeads, 32)
	moeInter := pos("moe_intermediate_size", raw.MoEIntermediateSize, 512)
	sharedInter := pos("shared_expert_intermediate_size", raw.SharedExpertIntermediateSize, 512)
	hcLowRank := pos("hc_lowrank", raw.HCLowRank, 320)
	pleConvK := pos("ple_conv_kernel_size", raw.PLEConvKernelSize, 4)
	vocabDivisor := pos("make_ngram_vocab_size_divisible_by", raw.MakeNGramVocabSizeDivisibleBy, 128)
	if firstErr != nil {
		return Llama{}, firstErr
	}

	if nHeads%kvHeads != 0 {
		return Llama{}, fmt.Errorf("num_attention_heads (%d) must be a positive multiple of num_key_value_heads (%d)", nHeads, kvHeads)
	}
	if nVHeads%nKHeads != 0 {
		return Llama{}, fmt.Errorf("linear_num_value_heads (%d) must be a positive multiple of linear_num_key_heads (%d)", nVHeads, nKHeads)
	}
	if raw.HiddenAct != nil && *raw.HiddenAct != "silu" {
		return Llama{}, fmt.Errorf("unsupported hidden_act %q for qwen4_moe (only silu is implemented)", *raw.HiddenAct)
	}
	if raw.AttentionBias != nil && *raw.AttentionBias {
		return Llama{}, fmt.Errorf("attention_bias=true is not implemented for qwen4_moe")
	}
	rmsEps := 1e-6
	if raw.RMSNormEps != nil {
		rmsEps = *raw.RMSNormEps
	}
	if math.IsNaN(rmsEps) || math.IsInf(rmsEps, 0) || rmsEps < 0 {
		return Llama{}, fmt.Errorf("rms_norm_eps must be finite and non-negative, got %g", rmsEps)
	}

	// The causal LM neither builds nor runs the multi-token-prediction layers (it
	// drops their "mtp." tensors on load), and nothing here does either.
	switch {
	case raw.NumMTPLayers != nil && *raw.NumMTPLayers != 0:
		return Llama{}, fmt.Errorf("num_mtp_layers=%d is not implemented for qwen4_moe", *raw.NumMTPLayers)
	case raw.MTPNumHiddenLayers != nil && *raw.MTPNumHiddenLayers != 0:
		return Llama{}, fmt.Errorf("mtp_num_hidden_layers=%d is not implemented for qwen4_moe", *raw.MTPNumHiddenLayers)
	case len(raw.MTPLayerTypes) > 0:
		return Llama{}, fmt.Errorf("mtp_layer_types is not implemented for qwen4_moe")
	case !isJSONNull(raw.MTP):
		return Llama{}, fmt.Errorf("mtp is not implemented for qwen4_moe")
	}

	// validate_architecture: the output gate of linear attention is
	// output_gate_type, or hidden_act when that is unset.
	gate := "silu"
	if raw.OutputGateType != nil {
		gate = *raw.OutputGateType
	}
	if gate != "sigmoid" && gate != "silu" {
		return Llama{}, fmt.Errorf("unsupported output_gate_type %q for qwen4_moe (only sigmoid and silu are implemented)", gate)
	}

	hcCount := optInt(raw.HCCount, 4)
	if hcCount <= 1 {
		return Llama{}, fmt.Errorf("qwen4_moe requires hc_count > 1, got %d", hcCount)
	}

	nExp := optInt(raw.NumExperts, 512)
	topK := optInt(raw.NumExpertsPerTok, 10)
	if err := validateExpertCounts(nExp, topK); err != nil {
		return Llama{}, err
	}

	layerTypes, err := resolveQwen4LayerTypes(&raw, nLayers)
	if err != nil {
		return Llama{}, err
	}

	rope, err := resolveQwen4RoPE(&raw, headDim)
	if err != nil {
		return Llama{}, err
	}

	// The QSA indexer keys have non-null class defaults, and an attention layer
	// cannot be built from a null one.
	indexer := [5]struct {
		name string
		opt  optNullableInt
		def  int
		val  int
	}{
		{name: "indexer_n_heads", opt: raw.IndexerNHeads, def: 4},
		{name: "indexer_kv_heads", opt: raw.IndexerKVHeads, def: 1},
		{name: "indexer_head_dim", opt: raw.IndexerHeadDim, def: 256},
		{name: "indexer_budget", opt: raw.IndexerBudget, def: 2048},
		{name: "indexer_compress_ratio", opt: raw.IndexerCompressRatio, def: 4},
	}
	for i := range indexer {
		f := &indexer[i]
		switch {
		case f.opt.Val != nil:
			f.val = *f.opt.Val
		case f.opt.Set:
			return Llama{}, fmt.Errorf("%s=null is not implemented for qwen4_moe", f.name)
		default:
			f.val = f.def
		}
		if f.val <= 0 {
			return Llama{}, fmt.Errorf("%s must be positive, got %d", f.name, f.val)
		}
	}
	idxHeads, idxKVHeads, idxHeadDim, idxBudget, idxRatio := indexer[0].val, indexer[1].val, indexer[2].val, indexer[3].val, indexer[4].val
	if idxKVHeads != 1 {
		return Llama{}, fmt.Errorf("qwen4_moe requires indexer_kv_heads=1, got %d", idxKVHeads)
	}
	if idxBudget%idxRatio != 0 {
		return Llama{}, fmt.Errorf("indexer_budget (%d) must be divisible by indexer_compress_ratio (%d)", idxBudget, idxRatio)
	}
	if rope.RotaryDim > idxHeadDim {
		return Llama{}, fmt.Errorf("qwen4_moe attention RoPE must fit the indexer head: rotary_dim=%d, indexer_head_dim=%d", rope.RotaryDim, idxHeadDim)
	}

	// Per-layer n-gram embeddings: ple_layer_ids are one-indexed, sorted and
	// de-duplicated; ple_embed_dim defaults to hidden_size.
	pleIDs := slices.Clone(raw.PLELayerIDs)
	slices.Sort(pleIDs)
	pleIDs = slices.Compact(pleIDs)
	pleEmbedDim := optInt(raw.PLEEmbedDim, hidden)
	ngramSize := optInt(raw.NGramSize, 3)
	headsPerNGram := optInt(raw.HeadsPerNGram, 8)
	vocabBase := optInt(raw.NGramVocabSizeBase, 20_000_000)
	seed := int64(1234)
	if raw.Seed != nil {
		seed = *raw.Seed
	}
	pleIndex := make([]int, nLayers)
	for i := range pleIndex {
		pleIndex[i] = -1
	}
	eos := 0
	if len(pleIDs) > 0 {
		ngramHeads := (ngramSize - 1) * headsPerNGram
		if ngramSize < 2 || headsPerNGram <= 0 || pleEmbedDim <= 0 || pleEmbedDim%ngramHeads != 0 {
			return Llama{}, fmt.Errorf("ple_embed_dim (%d) must be a positive multiple of the n-gram head count (ngram_size-1)*heads_per_ngram = (%d-1)*%d", pleEmbedDim, ngramSize, headsPerNGram)
		}
		if vocabBase < 1 {
			return Llama{}, fmt.Errorf("ngram_vocab_size_base must be positive, got %d", vocabBase)
		}
		for idx, id := range pleIDs {
			if id < 1 || id > nLayers {
				return Llama{}, fmt.Errorf("ple_layer_ids must hold one-indexed layer ids in [1, %d], got %d", nLayers, id)
			}
			if layerTypes[id-1] != "linear_attention" {
				return Llama{}, fmt.Errorf("qwen4_moe PLE is only supported on linear_attention layers, got ple_layer_ids entry %d on a %s layer", id, layerTypes[id-1])
			}
			pleIndex[id-1] = idx
		}
		eos, err = resolveQwen4EOS(raw.EOSTokenID)
		if err != nil {
			return Llama{}, err
		}
	}

	layers := make([]LayerConfig, nLayers)
	for i, lt := range layerTypes {
		layers[i] = LayerConfig{
			NumAttentionHeads: nHeads,
			NumKeyValueHeads:  kvHeads,
			HeadDim:           headDim,
			IsMoE:             true,
			IsDeltaNet:        lt == "linear_attention",
			UseRoPE:           lt == "indexed_attention",
			NormPlacement:     NormPre,
		}
		if layers[i].UseRoPE {
			layers[i].RoPE = rope
		}
	}

	return Llama{
		ModelType:             "qwen4_moe",
		VocabSize:             vocab,
		HiddenSize:            hidden,
		NumHiddenLayers:       nLayers,
		NumAttentionHeads:     nHeads,
		NumKeyValueHeads:      kvHeads,
		HeadDim:               headDim,
		MaxPositionEmbeddings: maxPos,
		NormKind:              NormRMSAddOne,
		RMSNormEps:            rmsEps,
		RopeTheta:             rope.Theta,
		RopeType:              rope.Type,
		TieWordEmbeddings:     raw.TieWordEmbeddings != nil && *raw.TieWordEmbeddings,
		HiddenAct:             ActSiLU,
		AttnOutputGate:        true,
		AttnGateAct:           AttnGateSigmoid,
		AttnGateFusedInQ:      true,
		EmbeddingMultiplier:   1.0,
		AttentionScale:        1.0 / math.Sqrt(float64(headDim)),
		ResidualMultiplier:    1.0,
		LogitsScaling:         1.0,
		LogitScale:            1.0,
		NormPlacement:         NormPre,
		QKNorm:                QKNormPerHead,
		MoE: MoEConfig{
			NumExperts:               nExp,
			NumExpertsPerTok:         topK,
			IntermediateSize:         moeInter,
			Router:                   RouterSoftmax,
			NormTopKProb:             raw.NormTopKProb == nil || *raw.NormTopKProb,
			RoutedScalingFactor:      1.0,
			SharedExpertIntermediate: sharedInter,
			SharedExpertGated:        true,
		},
		DeltaNet: DeltaNetConfig{
			ConvKernelDim: convK,
			KeyHeadDim:    kHeadDim,
			ValueHeadDim:  vHeadDim,
			NumKeyHeads:   nKHeads,
			NumValueHeads: nVHeads,
			NormEps:       rmsEps,
		},
		Qwen4: Qwen4Config{
			HCCount:              hcCount,
			HCLowRank:            hcLowRank,
			PLELayerIndex:        pleIndex,
			PLEEmbedDim:          pleEmbedDim,
			PLEConvKernel:        pleConvK,
			NGramSize:            ngramSize,
			HeadsPerNGram:        headsPerNGram,
			NGramVocabBase:       vocabBase,
			NGramVocabDivisor:    vocabDivisor,
			Seed:                 seed,
			EOSTokenID:           eos,
			IndexerHeads:         idxHeads,
			IndexerHeadDim:       idxHeadDim,
			IndexerBudget:        idxBudget,
			IndexerCompressRatio: idxRatio,
			LinearGateSigmoid:    gate == "sigmoid",
		},
		Layers: layers,
	}, nil
}

// resolveQwen4LayerTypes returns each layer's operator. Absent layer_types puts
// an indexed_attention layer at every full_attention_interval-th layer (default
// 4) and linear_attention elsewhere; "full_attention" in a config names the same
// indexed attention.
func resolveQwen4LayerTypes(raw *rawQwen4Config, nLayers int) ([]string, error) {
	layerTypes := make([]string, nLayers)
	if raw.LayerTypes == nil {
		interval := optInt(raw.FullAttentionInterval, 4)
		if interval <= 0 {
			return nil, fmt.Errorf("full_attention_interval must be positive, got %d", interval)
		}
		for i := range layerTypes {
			if (i+1)%interval != 0 {
				layerTypes[i] = "linear_attention"
			} else {
				layerTypes[i] = "indexed_attention"
			}
		}
		return layerTypes, nil
	}
	if len(raw.LayerTypes) != nLayers {
		return nil, fmt.Errorf("layer_types length (%d) != num_hidden_layers (%d)", len(raw.LayerTypes), nLayers)
	}
	for i, lt := range raw.LayerTypes {
		switch lt {
		case "linear_attention", "indexed_attention":
			layerTypes[i] = lt
		case "full_attention":
			layerTypes[i] = "indexed_attention"
		default:
			return nil, fmt.Errorf("unsupported qwen4_moe layer type %q at layer %d (only linear_attention and indexed_attention are implemented)", lt, i)
		}
	}
	return layerTypes, nil
}

// resolveQwen4RoPE resolves the attention layers' rotary settings: the default
// (unscaled) frequencies on the leading int(head_dim * partial_rotary_factor)
// channels of each head. A text prompt puts the same position on all three
// M-RoPE streams, so mrope_section does not enter the text forward.
func resolveQwen4RoPE(raw *rawQwen4Config, headDim int) (RoPE, error) {
	if !isJSONNull(raw.RopeScaling) {
		return RoPE{}, fmt.Errorf("rope_scaling is not implemented for qwen4_moe (use rope_parameters)")
	}
	var rc rawRopeCfg
	if !isJSONNull(raw.RopeParameters) {
		if err := json.Unmarshal(raw.RopeParameters, &rc); err != nil {
			return RoPE{}, fmt.Errorf("parse rope_parameters: %w", err)
		}
	}
	kind := rc.RopeType
	if kind == "" {
		kind = rc.Type
	}
	if kind != "" && kind != "default" {
		return RoPE{}, fmt.Errorf("rope_parameters.rope_type=%q is not implemented for qwen4_moe (only default is)", kind)
	}

	theta := 10000.0
	if raw.RopeTheta != nil {
		theta = *raw.RopeTheta
	}
	if rc.RopeTheta != nil {
		if raw.RopeTheta != nil && *raw.RopeTheta != *rc.RopeTheta {
			return RoPE{}, fmt.Errorf("conflicting rope_theta (%g) and rope_parameters.rope_theta (%g)", *raw.RopeTheta, *rc.RopeTheta)
		}
		theta = *rc.RopeTheta
	}
	if math.IsNaN(theta) || math.IsInf(theta, 0) || theta <= 0 {
		return RoPE{}, fmt.Errorf("rope_theta must be positive, got %g", theta)
	}

	factor := 1.0
	if raw.PartialRotaryFactor != nil {
		factor = *raw.PartialRotaryFactor
	}
	if rc.PartialRotaryFactor != nil {
		if raw.PartialRotaryFactor != nil && *raw.PartialRotaryFactor != *rc.PartialRotaryFactor {
			return RoPE{}, fmt.Errorf("conflicting partial_rotary_factor (%g) and rope_parameters.partial_rotary_factor (%g)", *raw.PartialRotaryFactor, *rc.PartialRotaryFactor)
		}
		factor = *rc.PartialRotaryFactor
	}
	if math.IsNaN(factor) || math.IsInf(factor, 0) || factor <= 0 || factor > 1.0 {
		return RoPE{}, fmt.Errorf("partial_rotary_factor must be in (0, 1], got %g", factor)
	}
	rotaryDim := int(float64(headDim) * factor)
	if rotaryDim <= 0 || rotaryDim%2 != 0 {
		return RoPE{}, fmt.Errorf("partial_rotary_factor=%g with head_dim=%d yields rotary_dim=%d, which must be positive and even", factor, headDim, rotaryDim)
	}
	return RoPE{Type: "default", Theta: theta, RotaryDim: rotaryDim}, nil
}

// resolveQwen4EOS reads eos_token_id, an integer or a list whose first entry is
// used. The n-gram hash needs it, so it must be set when PLE layers exist.
func resolveQwen4EOS(raw json.RawMessage) (int, error) {
	if isJSONNull(raw) {
		return 0, fmt.Errorf("eos_token_id must be set when qwen4_moe ple_layer_ids is not empty")
	}
	var id int
	if err := json.Unmarshal(raw, &id); err == nil {
		return id, nil
	}
	var ids []int
	if err := json.Unmarshal(raw, &ids); err != nil {
		return 0, fmt.Errorf("eos_token_id: want an integer or a list of integers, got %s", raw)
	}
	if len(ids) == 0 {
		return 0, fmt.Errorf("eos_token_id must be set when qwen4_moe ple_layer_ids is not empty")
	}
	return ids[0], nil
}
