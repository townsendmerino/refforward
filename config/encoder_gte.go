// Hugging Face config.json parsing for GTE encoders (GteConfig:
// snowflake-arctic-embed-m-v2.0 / Alibaba gte-multilingual-base).

package config

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
)

type rawGTEConfig struct {
	ModelType             string          `json:"model_type"`
	Architectures         []string        `json:"architectures"`
	VocabSize             int             `json:"vocab_size"`
	HiddenSize            int             `json:"hidden_size"`
	NumHiddenLayers       int             `json:"num_hidden_layers"`
	NumAttentionHeads     int             `json:"num_attention_heads"`
	IntermediateSize      int             `json:"intermediate_size"`
	MaxPositionEmbeddings int             `json:"max_position_embeddings"`
	TypeVocabSize         *int            `json:"type_vocab_size"`
	LayerNormType         string          `json:"layer_norm_type"`
	LayerNormEps          *float64        `json:"layer_norm_eps"`
	HiddenAct             string          `json:"hidden_act"`
	PadTokenID            *int            `json:"pad_token_id"`
	PositionEmbeddingType string          `json:"position_embedding_type"`
	RopeTheta             *float64        `json:"rope_theta"`
	RopeScaling           json.RawMessage `json:"rope_scaling"`
	PackQKV               *bool           `json:"pack_qkv"`
	LogNAttentionScale    *bool           `json:"logn_attention_scale"`
	TieWordEmbeddings     *bool           `json:"tie_word_embeddings"`
}

func parseGTEEncoder(data []byte) (Encoder, error) {
	var raw rawGTEConfig
	if err := json.Unmarshal(data, &raw); err != nil {
		return Encoder{}, fmt.Errorf("parse gte config JSON: %w", err)
	}

	if raw.LogNAttentionScale != nil && *raw.LogNAttentionScale {
		return Encoder{}, fmt.Errorf("gte logn_attention_scale=true is not implemented")
	}
	if trimmed := bytes.TrimSpace(raw.RopeScaling); len(trimmed) > 0 && !bytes.Equal(trimmed, []byte("null")) {
		return Encoder{}, fmt.Errorf("gte rope_scaling is not implemented: %s", string(trimmed))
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
	if raw.HiddenSize%raw.NumAttentionHeads != 0 {
		return Encoder{}, fmt.Errorf("hidden_size (%d) must be divisible by num_attention_heads (%d)", raw.HiddenSize, raw.NumAttentionHeads)
	}
	headDim := raw.HiddenSize / raw.NumAttentionHeads
	if raw.IntermediateSize <= 0 {
		return Encoder{}, fmt.Errorf("intermediate_size must be positive, got %d", raw.IntermediateSize)
	}
	if raw.MaxPositionEmbeddings <= 0 {
		return Encoder{}, fmt.Errorf("max_position_embeddings must be positive, got %d", raw.MaxPositionEmbeddings)
	}

	// GteConfig defaults: type_vocab_size=1, layer_norm_eps=1e-12,
	// layer_norm_type="layer_norm", hidden_act="gelu",
	// position_embedding_type="rope", rope_theta=10000.0, pack_qkv=true.
	typeVocab := 1
	if raw.TypeVocabSize != nil {
		typeVocab = *raw.TypeVocabSize
	}
	if typeVocab < 0 {
		return Encoder{}, fmt.Errorf("type_vocab_size must be non-negative, got %d", typeVocab)
	}

	eps := 1e-12
	if raw.LayerNormEps != nil {
		eps = *raw.LayerNormEps
	}
	if math.IsNaN(eps) || math.IsInf(eps, 0) || eps <= 0 {
		return Encoder{}, fmt.Errorf("layer_norm_eps must be positive, got %g", eps)
	}

	lnType := EncNormLayerNorm
	switch raw.LayerNormType {
	case "", "layer_norm":
		lnType = EncNormLayerNorm
	case "rms_norm":
		lnType = EncNormRMSNorm
	default:
		return Encoder{}, fmt.Errorf("gte layer_norm_type=%q is not implemented (supported: layer_norm, rms_norm)", raw.LayerNormType)
	}

	var hiddenAct Activation
	switch raw.HiddenAct {
	case "", "gelu":
		hiddenAct = ActGELU
	case "silu":
		hiddenAct = ActSiLU
	default:
		return Encoder{}, fmt.Errorf("gte hidden_act=%q is not implemented (supported: gelu, silu)", raw.HiddenAct)
	}

	posType := EncPosRoPE
	ropeTheta := 0.0
	rotaryDim := 0
	switch raw.PositionEmbeddingType {
	case "", "rope":
		posType = EncPosRoPE
		if headDim%2 != 0 {
			return Encoder{}, fmt.Errorf("gte head_dim must be even for RoPE, got %d", headDim)
		}
		rotaryDim = headDim
		ropeTheta = 10000.0
		if raw.RopeTheta != nil {
			ropeTheta = *raw.RopeTheta
		}
		if math.IsNaN(ropeTheta) || math.IsInf(ropeTheta, 0) || ropeTheta <= 0 {
			return Encoder{}, fmt.Errorf("rope_theta must be positive, got %g", ropeTheta)
		}
	case "absolute":
		posType = EncPosAbsolute
	default:
		return Encoder{}, fmt.Errorf("gte position_embedding_type=%q is not implemented (supported: rope, absolute)", raw.PositionEmbeddingType)
	}

	packQKV := true
	if raw.PackQKV != nil {
		packQKV = *raw.PackQKV
	}
	padTokenID := 0
	if raw.PadTokenID != nil {
		padTokenID = *raw.PadTokenID
	}
	if padTokenID < 0 {
		return Encoder{}, fmt.Errorf("pad_token_id must be non-negative, got %d", padTokenID)
	}
	tieEmbed := true
	if raw.TieWordEmbeddings != nil {
		tieEmbed = *raw.TieWordEmbeddings
	}

	return Encoder{
		ModelType:             raw.ModelType,
		Architectures:         raw.Architectures,
		VocabSize:             raw.VocabSize,
		HiddenSize:            raw.HiddenSize,
		NumHiddenLayers:       raw.NumHiddenLayers,
		NumAttentionHeads:     raw.NumAttentionHeads,
		HeadDim:               headDim,
		IntermediateSize:      raw.IntermediateSize,
		MaxPositionEmbeddings: raw.MaxPositionEmbeddings,
		TypeVocabSize:         typeVocab,
		LayerNormEps:          eps,
		LayerNormType:         lnType,
		HiddenAct:             hiddenAct,
		PadTokenID:            padTokenID,
		PosType:               posType,
		RopeTheta:             ropeTheta,
		RotaryDim:             rotaryDim,
		PackQKV:               packQKV,
		QKVProjBias:           true,
		MLPType:               EncMLPGated,
		MLPFC1Bias:            false,
		MLPFC2Bias:            true,
		TieWordEmbeddings:     tieEmbed,
		NumLabels:             2,
	}, nil
}
