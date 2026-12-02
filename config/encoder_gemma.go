// Hugging Face config.json parsing for EmbeddingGemma 2 (composite
// model_type="embedding_gemma2" wrapping text_config, or standalone
// model_type="embedding_gemma2_text").

package config

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"strconv"
)

// EncoderLayerConfig holds per-layer attention and RoPE geometry for
// heterogeneous bidirectional encoders (EmbeddingGemma 2).
type EncoderLayerConfig struct {
	HeadDim          int
	NumKeyValueHeads int
	// SlidingWindow is the inclusive bidirectional radius (|q - k| <= SlidingWindow)
	// on sliding_attention layers, or 0 on full_attention layers.
	SlidingWindow int
	RopeTheta     float64
	RotaryDim     int
}

type rawEmbeddingGemma2Wrapper struct {
	ModelType     string          `json:"model_type"`
	Architectures []string        `json:"architectures"`
	TextConfig    json.RawMessage `json:"text_config"`
}

type rawEmbeddingGemma2TextConfig struct {
	ModelType               string                         `json:"model_type"`
	Architectures           []string                       `json:"architectures"`
	VocabSize               int                            `json:"vocab_size"`
	HiddenSize              int                            `json:"hidden_size"`
	EmbeddingDim            *int                           `json:"embedding_dim"`
	NumHiddenLayers         int                            `json:"num_hidden_layers"`
	NumAttentionHeads       int                            `json:"num_attention_heads"`
	NumKeyValueHeads        int                            `json:"num_key_value_heads"`
	HeadDim                 int                            `json:"head_dim"`
	GlobalHeadDim           *int                           `json:"global_head_dim"`
	NumGlobalKeyValueHeads  *int                           `json:"num_global_key_value_heads"`
	IntermediateSize        int                            `json:"intermediate_size"`
	MaxPositionEmbeddings   int                            `json:"max_position_embeddings"`
	RMSNormEps              *float64                       `json:"rms_norm_eps"`
	HiddenActivation        string                         `json:"hidden_activation"`
	HiddenAct               string                         `json:"hidden_act"`
	AttentionBias           *bool                          `json:"attention_bias"`
	SlidingWindow           *int                           `json:"sliding_window"`
	SlidingWindowPattern    *int                           `json:"sliding_window_pattern"`
	LayerTypes              []string                       `json:"layer_types"`
	PerLayerConfig          map[string]rawPerLayerOverride `json:"per_layer_config"`
	RopeParameters          json.RawMessage                `json:"rope_parameters"`
	HiddenSizePerLayerInput *int                           `json:"hidden_size_per_layer_input"`
	PadTokenID              *int                           `json:"pad_token_id"`
}

func parseEmbeddingGemma2Encoder(data []byte) (Encoder, error) {
	var wrap rawEmbeddingGemma2Wrapper
	if err := json.Unmarshal(data, &wrap); err != nil {
		return Encoder{}, fmt.Errorf("parse embedding_gemma2 config JSON: %w", err)
	}

	var raw rawEmbeddingGemma2TextConfig
	var archs []string
	if wrap.ModelType == "embedding_gemma2" {
		trimmed := bytes.TrimSpace(wrap.TextConfig)
		if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
			return Encoder{}, fmt.Errorf("embedding_gemma2 config requires text_config")
		}
		if err := json.Unmarshal(trimmed, &raw); err != nil {
			return Encoder{}, fmt.Errorf("parse embedding_gemma2 text_config: %w", err)
		}
		if raw.ModelType != "" && raw.ModelType != "embedding_gemma2_text" {
			return Encoder{}, fmt.Errorf("embedding_gemma2 text_config.model_type = %q, want %q", raw.ModelType, "embedding_gemma2_text")
		}
		archs = wrap.Architectures
	} else {
		if err := json.Unmarshal(data, &raw); err != nil {
			return Encoder{}, fmt.Errorf("parse embedding_gemma2_text config JSON: %w", err)
		}
		archs = raw.Architectures
	}

	if raw.AttentionBias != nil && *raw.AttentionBias {
		return Encoder{}, fmt.Errorf("attention_bias=true is not implemented for embedding_gemma2")
	}

	actName := raw.HiddenActivation
	if actName == "" {
		actName = raw.HiddenAct
	}
	var hiddenAct Activation
	switch actName {
	case "", "gelu_pytorch_tanh":
		hiddenAct = ActGELUNew
	case "gelu":
		hiddenAct = ActGELU
	default:
		return Encoder{}, fmt.Errorf("hidden_activation=%q is not implemented for embedding_gemma2 (only gelu_pytorch_tanh and gelu)", actName)
	}

	if raw.VocabSize <= 0 {
		return Encoder{}, fmt.Errorf("vocab_size must be positive, got %d", raw.VocabSize)
	}
	if raw.HiddenSize <= 0 {
		return Encoder{}, fmt.Errorf("hidden_size must be positive, got %d", raw.HiddenSize)
	}
	if raw.NumHiddenLayers <= 0 {
		return Encoder{}, fmt.Errorf("num_hidden_layers must be positive, got %d", raw.NumHiddenLayers)
	}
	if raw.NumAttentionHeads <= 0 {
		return Encoder{}, fmt.Errorf("num_attention_heads must be positive, got %d", raw.NumAttentionHeads)
	}
	if raw.IntermediateSize <= 0 {
		return Encoder{}, fmt.Errorf("intermediate_size must be positive, got %d", raw.IntermediateSize)
	}

	embDim := raw.HiddenSize
	if raw.EmbeddingDim != nil {
		embDim = *raw.EmbeddingDim
	}
	if embDim <= 0 {
		return Encoder{}, fmt.Errorf("embedding_dim must be positive, got %d", embDim)
	}

	kvHeads := raw.NumKeyValueHeads
	if kvHeads == 0 {
		kvHeads = raw.NumAttentionHeads
	}
	if kvHeads <= 0 || raw.NumAttentionHeads%kvHeads != 0 {
		return Encoder{}, fmt.Errorf("num_attention_heads (%d) must be a positive multiple of num_key_value_heads (%d)", raw.NumAttentionHeads, kvHeads)
	}
	headDim := raw.HeadDim
	if headDim == 0 {
		if raw.HiddenSize%raw.NumAttentionHeads != 0 {
			return Encoder{}, fmt.Errorf("hidden_size (%d) not divisible by num_attention_heads (%d) and head_dim omitted", raw.HiddenSize, raw.NumAttentionHeads)
		}
		headDim = raw.HiddenSize / raw.NumAttentionHeads
	}
	if headDim <= 0 || headDim%2 != 0 {
		return Encoder{}, fmt.Errorf("head_dim must be a positive even integer, got %d", headDim)
	}

	eps := 1e-6
	if raw.RMSNormEps != nil {
		eps = *raw.RMSNormEps
	}
	if math.IsNaN(eps) || math.IsInf(eps, 0) || eps <= 0 {
		return Encoder{}, fmt.Errorf("rms_norm_eps must be positive, got %g", eps)
	}

	pleDim := optInt(raw.HiddenSizePerLayerInput, 0)
	if pleDim < 0 {
		return Encoder{}, fmt.Errorf("hidden_size_per_layer_input must be non-negative, got %d", pleDim)
	}

	n := raw.NumHiddenLayers
	layerTypes := make([]string, n)
	if len(raw.LayerTypes) > 0 {
		if len(raw.LayerTypes) != n {
			return Encoder{}, fmt.Errorf("layer_types length (%d) != num_hidden_layers (%d)", len(raw.LayerTypes), n)
		}
		for i, lt := range raw.LayerTypes {
			if lt != "sliding_attention" && lt != "full_attention" {
				return Encoder{}, fmt.Errorf("layer_types[%d] = %q is not implemented for embedding_gemma2", i, lt)
			}
			layerTypes[i] = lt
		}
	} else {
		pattern := optInt(raw.SlidingWindowPattern, 6)
		if pattern <= 0 {
			return Encoder{}, fmt.Errorf("sliding_window_pattern must be positive, got %d", pattern)
		}
		for i := range n {
			if (i+1)%pattern != 0 {
				layerTypes[i] = "sliding_attention"
			} else {
				layerTypes[i] = "full_attention"
			}
		}
	}

	sw := optInt(raw.SlidingWindow, 512)
	if sw < 0 {
		return Encoder{}, fmt.Errorf("sliding_window must be non-negative, got %d", sw)
	}

	// Resolve per-layer head_dim and num_key_value_heads.
	layerHeadDim := make([]int, n)
	layerKVHeads := make([]int, n)
	for i := range n {
		layerHeadDim[i] = headDim
		layerKVHeads[i] = kvHeads
	}
	if len(raw.PerLayerConfig) > 0 {
		for k, ov := range raw.PerLayerConfig {
			idx, err := strconv.Atoi(k)
			if err != nil || idx < 0 || idx >= n {
				return Encoder{}, fmt.Errorf("per_layer_config key %q is not a valid layer index in [0, %d)", k, n)
			}
			if ov.HeadDim != nil {
				layerHeadDim[idx] = *ov.HeadDim
			}
			if ov.NumKeyValueHeads != nil {
				layerKVHeads[idx] = *ov.NumKeyValueHeads
			}
		}
	} else {
		for i, lt := range layerTypes {
			if lt == "full_attention" {
				if raw.GlobalHeadDim != nil {
					layerHeadDim[i] = *raw.GlobalHeadDim
				}
				if raw.NumGlobalKeyValueHeads != nil {
					layerKVHeads[i] = *raw.NumGlobalKeyValueHeads
				}
			}
		}
	}

	// Resolve per-layer-type RoPE thetas (default: sliding 10_000, full 1_000_000).
	fullTheta, slidingTheta, err := parseEmbeddingGemma2RoPE(raw.RopeParameters)
	if err != nil {
		return Encoder{}, err
	}

	layers := make([]EncoderLayerConfig, n)
	for i, lt := range layerTypes {
		hd := layerHeadDim[i]
		kv := layerKVHeads[i]
		if hd <= 0 || hd%2 != 0 {
			return Encoder{}, fmt.Errorf("embedding_gemma2 layer %d head_dim must be a positive even integer, got %d", i, hd)
		}
		if kv <= 0 || raw.NumAttentionHeads%kv != 0 {
			return Encoder{}, fmt.Errorf("embedding_gemma2 layer %d num_attention_heads (%d) must be a positive multiple of num_key_value_heads (%d)", i, raw.NumAttentionHeads, kv)
		}
		var win int
		theta := fullTheta
		if lt == "sliding_attention" {
			if sw <= 0 {
				return Encoder{}, fmt.Errorf("embedding_gemma2 layer %d is sliding_attention but sliding_window=%d", i, sw)
			}
			win = sw
			theta = slidingTheta
		}
		layers[i] = EncoderLayerConfig{
			HeadDim:          hd,
			NumKeyValueHeads: kv,
			SlidingWindow:    win,
			RopeTheta:        theta,
			RotaryDim:        hd,
		}
	}

	padID := optInt(raw.PadTokenID, 0)
	if padID < 0 {
		return Encoder{}, fmt.Errorf("pad_token_id must be non-negative, got %d", padID)
	}

	return Encoder{
		ModelType:               "embedding_gemma2",
		Architectures:           archs,
		VocabSize:               raw.VocabSize,
		HiddenSize:              raw.HiddenSize,
		EmbeddingDim:            embDim,
		NumHiddenLayers:         n,
		NumAttentionHeads:       raw.NumAttentionHeads,
		HeadDim:                 headDim,
		IntermediateSize:        raw.IntermediateSize,
		MaxPositionEmbeddings:   raw.MaxPositionEmbeddings,
		LayerNormEps:            eps,
		LayerNormType:           EncNormRMSNorm,
		HiddenAct:               hiddenAct,
		PadTokenID:              padID,
		PosType:                 EncPosRoPE,
		RopeTheta:               fullTheta,
		RotaryDim:               headDim,
		MLPType:                 EncMLPGated,
		HiddenSizePerLayerInput: pleDim,
		Layers:                  layers,
	}, nil
}

func parseEmbeddingGemma2RoPE(rawJSON json.RawMessage) (fullTheta, slidingTheta float64, err error) {
	fullTheta = 1000000.0
	slidingTheta = 10000.0
	if !hasJSONValue(rawJSON) {
		return fullTheta, slidingTheta, nil
	}
	var entries map[string]json.RawMessage
	if err := json.Unmarshal(rawJSON, &entries); err != nil {
		return 0, 0, fmt.Errorf("parse embedding_gemma2 rope_parameters: %w", err)
	}
	for k, v := range entries {
		if k != "full_attention" && k != "sliding_attention" {
			return 0, 0, fmt.Errorf("embedding_gemma2 rope_parameters key %q is not implemented", k)
		}
		if !hasJSONValue(v) {
			continue
		}
		var rc rawRopeCfg
		if err := json.Unmarshal(v, &rc); err != nil {
			return 0, 0, fmt.Errorf("parse embedding_gemma2 rope_parameters.%s: %w", k, err)
		}
		kind := ropeKindOf(&rc)
		if kind != "" && kind != "default" {
			return 0, 0, fmt.Errorf("embedding_gemma2 rope_parameters.%s kind %q is not implemented (only default)", k, kind)
		}
		if rc.PartialRotaryFactor != nil && *rc.PartialRotaryFactor != 1.0 {
			return 0, 0, fmt.Errorf("embedding_gemma2 rope_parameters.%s partial_rotary_factor=%g is not implemented", k, *rc.PartialRotaryFactor)
		}
		if rc.RopeTheta != nil {
			t := *rc.RopeTheta
			if math.IsNaN(t) || math.IsInf(t, 0) || t <= 0 {
				return 0, 0, fmt.Errorf("embedding_gemma2 rope_parameters.%s.rope_theta must be positive, got %g", k, t)
			}
			if k == "full_attention" {
				fullTheta = t
			} else {
				slidingTheta = t
			}
		}
	}
	return fullTheta, slidingTheta, nil
}
