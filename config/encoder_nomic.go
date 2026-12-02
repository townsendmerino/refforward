// Hugging Face config.json parsing for Nomic-BERT (NomicBertConfig:
// nomic-embed-text-v1.5, CodeRankEmbed, nomic-embed-text-v2-moe).

package config

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
)

type rawNomicBertConfig struct {
	ModelType         string   `json:"model_type"`
	Architectures     []string `json:"architectures"`
	VocabSize         int      `json:"vocab_size"`
	PadVocabMultiple  *int     `json:"pad_vocab_size_multiple"`
	NEmbd             int      `json:"n_embd"`
	HiddenSize        int      `json:"hidden_size"`
	NLayer            int      `json:"n_layer"`
	NumHiddenLayers   int      `json:"num_hidden_layers"`
	NHead             int      `json:"n_head"`
	NumAttentionHeads int      `json:"num_attention_heads"`
	NumHeadsKV        *int     `json:"num_heads_kv"`
	NInner            *int     `json:"n_inner"`
	IntermediateSize  *int     `json:"intermediate_size"`
	NPositions        int      `json:"n_positions"`
	MaxPosEmbeddings  int      `json:"max_position_embeddings"`
	MaxTrainedPos     *int     `json:"max_trained_positions"`
	TypeVocabSize     *int     `json:"type_vocab_size"`
	LayerNormEpsilon  *float64 `json:"layer_norm_epsilon"`
	LayerNormEps      *float64 `json:"layer_norm_eps"`
	PadTokenID        *int     `json:"pad_token_id"`
	TieWordEmbeddings *bool    `json:"tie_word_embeddings"`

	ActivationFunction   string   `json:"activation_function"`
	PreNorm              *bool    `json:"prenorm"`
	ParallelBlock        *bool    `json:"parallel_block"`
	UseRMSNorm           *bool    `json:"use_rms_norm"`
	Causal               *bool    `json:"causal"`
	NormMLP              *bool    `json:"norm_mlp"`
	QKVProjBias          *bool    `json:"qkv_proj_bias"`
	MLPFC1Bias           *bool    `json:"mlp_fc1_bias"`
	MLPFC2Bias           *bool    `json:"mlp_fc2_bias"`
	RotaryEmbFraction    *float64 `json:"rotary_emb_fraction"`
	RotaryEmbBase        *float64 `json:"rotary_emb_base"`
	RotaryEmbInterleaved *bool    `json:"rotary_emb_interleaved"`
	RotaryEmbScaleBase   *float64 `json:"rotary_emb_scale_base"`
	RotaryScalingFactor  *float64 `json:"rotary_scaling_factor"`
	RotaryHeadDim        *bool    `json:"rotary_head_dim"`

	// Nomic MoE fields (nomic-embed-text-v2-moe).
	NumExperts                int             `json:"num_experts"`
	MoETopK                   int             `json:"moe_top_k"`
	MoEEveryNLayers           int             `json:"moe_every_n_layers"`
	NumSharedExperts          int             `json:"num_shared_experts"`
	ExpertChoiceRouter        *bool           `json:"expert_choice_router"`
	MoENormalizeExpertWeights json.RawMessage `json:"moe_normalize_expert_weights"`
}

func parseNomicBertEncoder(data []byte) (Encoder, error) {
	var raw rawNomicBertConfig
	if err := json.Unmarshal(data, &raw); err != nil {
		return Encoder{}, fmt.Errorf("parse nomic_bert config JSON: %w", err)
	}

	if raw.PreNorm != nil && *raw.PreNorm {
		return Encoder{}, fmt.Errorf("nomic_bert prenorm=true is not implemented")
	}
	if raw.Causal != nil && *raw.Causal {
		return Encoder{}, fmt.Errorf("nomic_bert causal=true is not implemented")
	}
	if raw.ParallelBlock != nil && *raw.ParallelBlock {
		return Encoder{}, fmt.Errorf("nomic_bert parallel_block=true is not implemented")
	}
	if raw.NormMLP != nil && *raw.NormMLP {
		return Encoder{}, fmt.Errorf("nomic_bert norm_mlp=true is not implemented")
	}
	if raw.RotaryEmbScaleBase != nil {
		return Encoder{}, fmt.Errorf("nomic_bert rotary_emb_scale_base is not implemented")
	}
	if raw.RotaryHeadDim != nil && *raw.RotaryHeadDim {
		return Encoder{}, fmt.Errorf("nomic_bert rotary_head_dim=true is not implemented")
	}
	if raw.NumSharedExperts > 0 {
		return Encoder{}, fmt.Errorf("nomic_bert num_shared_experts=%d is not implemented", raw.NumSharedExperts)
	}
	if raw.ExpertChoiceRouter != nil && *raw.ExpertChoiceRouter {
		return Encoder{}, fmt.Errorf("nomic_bert expert_choice_router=true is not implemented")
	}

	vocabSize := raw.VocabSize
	if vocabSize <= 0 {
		return Encoder{}, fmt.Errorf("vocab_size must be positive, got %d", vocabSize)
	}
	padMult := 1
	if raw.PadVocabMultiple != nil {
		padMult = *raw.PadVocabMultiple
	}
	if padMult <= 0 {
		return Encoder{}, fmt.Errorf("pad_vocab_size_multiple must be positive, got %d", padMult)
	}
	if rem := vocabSize % padMult; rem != 0 {
		vocabSize += padMult - rem
	}

	hidden := raw.NEmbd
	if hidden == 0 {
		hidden = raw.HiddenSize
	}
	if hidden <= 0 {
		return Encoder{}, fmt.Errorf("n_embd/hidden_size must be positive, got %d", hidden)
	}

	nLayers := raw.NLayer
	if nLayers == 0 {
		nLayers = raw.NumHiddenLayers
	}
	if nLayers <= 0 {
		return Encoder{}, fmt.Errorf("n_layer/num_hidden_layers must be positive, got %d", nLayers)
	}

	nHeads := raw.NHead
	if nHeads == 0 {
		nHeads = raw.NumAttentionHeads
	}
	if nHeads <= 0 {
		return Encoder{}, fmt.Errorf("n_head/num_attention_heads must be positive, got %d", nHeads)
	}
	if raw.NumHeadsKV != nil && *raw.NumHeadsKV != nHeads {
		return Encoder{}, fmt.Errorf("nomic_bert num_heads_kv (%d) != n_head (%d) is not implemented", *raw.NumHeadsKV, nHeads)
	}
	if hidden%nHeads != 0 {
		return Encoder{}, fmt.Errorf("hidden_size (%d) must be divisible by num_attention_heads (%d)", hidden, nHeads)
	}
	headDim := hidden / nHeads

	actName := raw.ActivationFunction
	if actName == "" {
		actName = "gelu"
	}
	var mlpType EncoderMLPType
	var hiddenAct Activation
	switch actName {
	case "swiglu":
		mlpType = EncMLPGated
		hiddenAct = ActSiLU
	case "geglu":
		mlpType = EncMLPGated
		hiddenAct = ActGELU
	case "gelu":
		mlpType = EncMLPDense
		hiddenAct = ActGELU
	default:
		return Encoder{}, fmt.Errorf("nomic_bert activation_function=%q is not implemented (supported: gelu, swiglu, geglu)", actName)
	}

	inter := 0
	switch {
	case raw.NInner != nil:
		inter = *raw.NInner
	case raw.IntermediateSize != nil:
		inter = *raw.IntermediateSize
	case mlpType == EncMLPGated:
		// NomciBertGatedMLP default: ceil_to_256(int(8 * n_embd / 3)).
		inter = ((8*hidden/3 + 255) / 256) * 256
	default:
		inter = 4 * hidden
	}
	if inter <= 0 {
		return Encoder{}, fmt.Errorf("n_inner/intermediate_size must be positive, got %d", inter)
	}

	// NomicBertConfig inherits GPT2Config defaults: layer_norm_epsilon=1e-5,
	// type_vocab_size=2, qkv_proj_bias=true, mlp_fc1_bias=true, mlp_fc2_bias=true.
	eps := 1e-5
	if raw.LayerNormEpsilon != nil {
		eps = *raw.LayerNormEpsilon
	} else if raw.LayerNormEps != nil {
		eps = *raw.LayerNormEps
	}
	if math.IsNaN(eps) || math.IsInf(eps, 0) || eps <= 0 {
		return Encoder{}, fmt.Errorf("layer_norm_epsilon must be positive, got %g", eps)
	}

	typeVocab := 2
	if raw.TypeVocabSize != nil {
		typeVocab = *raw.TypeVocabSize
	}
	if typeVocab < 0 {
		return Encoder{}, fmt.Errorf("type_vocab_size must be non-negative, got %d", typeVocab)
	}

	padTokenID := 0
	if raw.PadTokenID != nil {
		padTokenID = *raw.PadTokenID
	}
	if padTokenID < 0 {
		return Encoder{}, fmt.Errorf("pad_token_id must be non-negative, got %d", padTokenID)
	}

	rotFrac := 0.0
	if raw.RotaryEmbFraction != nil {
		rotFrac = *raw.RotaryEmbFraction
	}
	if math.IsNaN(rotFrac) || math.IsInf(rotFrac, 0) || rotFrac < 0 || rotFrac > 1 {
		return Encoder{}, fmt.Errorf("rotary_emb_fraction must be in [0, 1], got %g", rotFrac)
	}

	maxPos := raw.NPositions
	if maxPos == 0 {
		maxPos = raw.MaxPosEmbeddings
	}

	posType := EncPosAbsolute
	rotaryDim := 0
	ropeTheta := 0.0
	ropeInterleaved := false
	ropeScalingFactor := 0.0
	maxTrainedPos := 2048
	if raw.MaxTrainedPos != nil {
		maxTrainedPos = *raw.MaxTrainedPos
	}

	if rotFrac > 0 {
		posType = EncPosRoPE
		if maxPos <= 0 {
			maxPos = 2048
		}
		rotDimF := float64(float64(headDim) * rotFrac)
		rotaryDim = int(math.Floor(rotDimF + 0.5))
		if math.Abs(rotDimF-float64(rotaryDim)) > 1e-9 || rotaryDim <= 0 || rotaryDim%2 != 0 || rotaryDim > headDim {
			return Encoder{}, fmt.Errorf("nomic_bert rotary_emb_dim (%g from head_dim=%d * fraction=%g) must be a positive even integer <= head_dim", rotDimF, headDim, rotFrac)
		}
		ropeTheta = 10000.0
		if raw.RotaryEmbBase != nil {
			ropeTheta = *raw.RotaryEmbBase
		}
		if math.IsNaN(ropeTheta) || math.IsInf(ropeTheta, 0) || ropeTheta <= 0 {
			return Encoder{}, fmt.Errorf("rotary_emb_base must be positive, got %g", ropeTheta)
		}
		if raw.RotaryEmbInterleaved != nil {
			ropeInterleaved = *raw.RotaryEmbInterleaved
		}
		if raw.RotaryScalingFactor != nil && *raw.RotaryScalingFactor != 0 {
			if math.IsNaN(*raw.RotaryScalingFactor) || math.IsInf(*raw.RotaryScalingFactor, 0) || *raw.RotaryScalingFactor < 0 {
				return Encoder{}, fmt.Errorf("rotary_scaling_factor must be non-negative, got %g", *raw.RotaryScalingFactor)
			}
			if rotaryDim <= 2 {
				return Encoder{}, fmt.Errorf("nomic_bert Dynamic NTK requires rotary_emb_dim > 2, got %d", rotaryDim)
			}
			if maxTrainedPos <= 0 {
				return Encoder{}, fmt.Errorf("max_trained_positions must be positive when rotary_scaling_factor is set, got %d", maxTrainedPos)
			}
			ropeScalingFactor = *raw.RotaryScalingFactor
		}
	} else if maxPos <= 0 {
		return Encoder{}, fmt.Errorf("n_positions/max_position_embeddings must be positive when rotary_emb_fraction == 0, got %d", maxPos)
	}

	qkvBias := true
	if raw.QKVProjBias != nil {
		qkvBias = *raw.QKVProjBias
	}
	fc1Bias := true
	if raw.MLPFC1Bias != nil {
		fc1Bias = *raw.MLPFC1Bias
	}
	fc2Bias := true
	if raw.MLPFC2Bias != nil {
		fc2Bias = *raw.MLPFC2Bias
	}
	preNorm := raw.PreNorm != nil && *raw.PreNorm
	lnType := EncNormLayerNorm
	if raw.UseRMSNorm != nil && *raw.UseRMSNorm {
		lnType = EncNormRMSNorm
	}
	tieEmbed := true
	if raw.TieWordEmbeddings != nil {
		tieEmbed = *raw.TieWordEmbeddings
	}

	moeNormP, err := parseMoENormalizeWeights(raw.MoENormalizeExpertWeights)
	if err != nil {
		return Encoder{}, err
	}
	if raw.MoEEveryNLayers < 0 {
		return Encoder{}, fmt.Errorf("moe_every_n_layers must be non-negative, got %d", raw.MoEEveryNLayers)
	}
	if raw.MoEEveryNLayers > 0 {
		if raw.NumExperts <= 0 {
			return Encoder{}, fmt.Errorf("num_experts must be positive when moe_every_n_layers=%d, got %d", raw.MoEEveryNLayers, raw.NumExperts)
		}
		if raw.MoETopK <= 0 || raw.MoETopK > raw.NumExperts {
			return Encoder{}, fmt.Errorf("moe_top_k (%d) must be in [1, num_experts=%d]", raw.MoETopK, raw.NumExperts)
		}
	}

	return Encoder{
		ModelType:                 raw.ModelType,
		Architectures:             raw.Architectures,
		VocabSize:                 vocabSize,
		HiddenSize:                hidden,
		NumHiddenLayers:           nLayers,
		NumAttentionHeads:         nHeads,
		HeadDim:                   headDim,
		IntermediateSize:          inter,
		MaxPositionEmbeddings:     maxPos,
		TypeVocabSize:             typeVocab,
		LayerNormEps:              eps,
		LayerNormType:             lnType,
		PreNorm:                   preNorm,
		HiddenAct:                 hiddenAct,
		PadTokenID:                padTokenID,
		PosType:                   posType,
		RopeTheta:                 ropeTheta,
		RotaryDim:                 rotaryDim,
		RopeInterleaved:           ropeInterleaved,
		RopeScalingFactor:         ropeScalingFactor,
		MaxTrainedPos:             maxTrainedPos,
		PackQKV:                   true,
		QKVProjBias:               qkvBias,
		MLPType:                   mlpType,
		MLPFC1Bias:                fc1Bias,
		MLPFC2Bias:                fc2Bias,
		NumExperts:                raw.NumExperts,
		MoETopK:                   raw.MoETopK,
		MoEEveryNLayers:           raw.MoEEveryNLayers,
		MoENormalizeExpertWeights: moeNormP,
		TieWordEmbeddings:         tieEmbed,
		NumLabels:                 2,
	}, nil
}

// parseMoENormalizeWeights parses Nomic's moe_normalize_expert_weights field,
// which may be omitted, null, false (disabled), or a positive Lp norm order
// (e.g. 1.0 for L1, 2.0 for L2).
func parseMoENormalizeWeights(raw json.RawMessage) (float64, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) || bytes.Equal(trimmed, []byte("false")) {
		return 0, nil
	}
	if bytes.Equal(trimmed, []byte("true")) {
		return 0, fmt.Errorf("moe_normalize_expert_weights=true is ambiguous (specify false or a positive Lp norm order)")
	}
	var p float64
	if err := json.Unmarshal(trimmed, &p); err != nil {
		return 0, fmt.Errorf("parse moe_normalize_expert_weights: %w", err)
	}
	if math.IsNaN(p) || math.IsInf(p, 0) || p < 0 {
		return 0, fmt.Errorf("moe_normalize_expert_weights must be non-negative finite, got %g", p)
	}
	return p, nil
}
