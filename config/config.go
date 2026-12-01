// Package config parses Hugging Face config.json files for architectures
// supported by refforward.
package config

import (
	"cmp"
	"encoding/json"
	"fmt"
	"math"
	"os"
)

// Llama holds the resolved hyperparameters for a Llama-cluster causal decoder
// (llama, qwen2, mistral without sliding window, phi3, internlm2, internlm3,
// or dense granite).
type Llama struct {
	ModelType             string
	VocabSize             int
	HiddenSize            int
	NumHiddenLayers       int
	NumAttentionHeads     int
	NumKeyValueHeads      int
	HeadDim               int
	IntermediateSize      int
	MaxPositionEmbeddings int
	RMSNormEps            float64
	RopeTheta             float64
	RopeType              string
	TieWordEmbeddings     bool
	AttentionBias         bool

	// The forward applies all four scalars unconditionally. Every family but granite
	// gets the identity values (1.0, and the standard 1/sqrt(HeadDim) attention
	// scale), and multiplying or dividing by exactly 1.0 does not change a float64,
	// so the other families need no special case.
	EmbeddingMultiplier float64 // scales token embeddings before the first layer
	AttentionScale      float64 // multiplies q·k before the softmax
	ResidualMultiplier  float64 // scales each attention and MLP output before its residual add
	LogitsScaling       float64 // divides the final logits
}

// rawLlamaConfig mirrors config.json. Pointer fields distinguish "absent" from a zero
// value where the HF default differs from Go's zero.
type rawLlamaConfig struct {
	ModelType             string      `json:"model_type"`
	VocabSize             int         `json:"vocab_size"`
	HiddenSize            int         `json:"hidden_size"`
	NumHiddenLayers       int         `json:"num_hidden_layers"`
	NumAttentionHeads     int         `json:"num_attention_heads"`
	NumKeyValueHeads      int         `json:"num_key_value_heads"`
	HeadDim               int         `json:"head_dim"`
	IntermediateSize      int         `json:"intermediate_size"`
	MaxPositionEmbeddings int         `json:"max_position_embeddings"`
	RMSNormEps            *float64    `json:"rms_norm_eps"`
	RopeTheta             *float64    `json:"rope_theta"`
	RopeScaling           *rawRopeCfg `json:"rope_scaling"`
	RopeParameters        *rawRopeCfg `json:"rope_parameters"`
	PartialRotaryFactor   *float64    `json:"partial_rotary_factor"`
	TieWordEmbeddings     *bool       `json:"tie_word_embeddings"`
	AttentionBias         *bool       `json:"attention_bias"`
	Bias                  *bool       `json:"bias"`
	MLPBias               bool        `json:"mlp_bias"`
	HiddenAct             string      `json:"hidden_act"`
	SlidingWindow         *int        `json:"sliding_window"`
	UseSlidingWindow      *bool       `json:"use_sliding_window"`
	EmbeddingMultiplier   *float64    `json:"embedding_multiplier"`
	AttentionMultiplier   *float64    `json:"attention_multiplier"`
	ResidualMultiplier    *float64    `json:"residual_multiplier"`
	LogitsScaling         *float64    `json:"logits_scaling"`
}

// rawRopeCfg is the rope_scaling object, or its newer name rope_parameters.
type rawRopeCfg struct {
	RopeType            string    `json:"rope_type"`
	Type                string    `json:"type"`
	RopeTheta           *float64  `json:"rope_theta"`
	PartialRotaryFactor *float64  `json:"partial_rotary_factor"`
	Factor              *float64  `json:"factor"`
	ShortFactor         []float64 `json:"short_factor"`
	LongFactor          []float64 `json:"long_factor"`
}

// LoadFile reads and parses a Hugging Face config.json from disk.
func LoadFile(path string) (Llama, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Llama{}, fmt.Errorf("read config %s: %w", path, err)
	}
	cfg, err := Parse(data)
	if err != nil {
		return Llama{}, fmt.Errorf("%s: %w", path, err)
	}
	return cfg, nil
}

// Parse decodes and validates a Hugging Face config.json for the llama cluster.
func Parse(data []byte) (Llama, error) {
	var raw rawLlamaConfig
	if err := json.Unmarshal(data, &raw); err != nil {
		return Llama{}, fmt.Errorf("parse config JSON: %w", err)
	}

	switch raw.ModelType {
	case "llama", "qwen2", "mistral", "phi3", "internlm2", "internlm3", "granite":
	default:
		return Llama{}, fmt.Errorf("unsupported model_type %q (supported: llama, qwen2, mistral, phi3, internlm2, internlm3, granite)", raw.ModelType)
	}

	// Qwen2 configs carry sliding_window even when it is off; HF applies it only when
	// use_sliding_window is true (default false). Other families have no such switch.
	slidingOff := raw.ModelType == "qwen2" && (raw.UseSlidingWindow == nil || !*raw.UseSlidingWindow)
	if raw.SlidingWindow != nil && *raw.SlidingWindow > 0 && !slidingOff {
		return Llama{}, fmt.Errorf("sliding_window=%d is not implemented", *raw.SlidingWindow)
	}
	if raw.HiddenAct != "" && raw.HiddenAct != "silu" {
		return Llama{}, fmt.Errorf("unsupported hidden_act %q (only silu is implemented)", raw.HiddenAct)
	}
	if raw.MLPBias {
		return Llama{}, fmt.Errorf("mlp_bias=true is not implemented")
	}
	if raw.Bias != nil && *raw.Bias {
		return Llama{}, fmt.Errorf("bias=true is not implemented")
	}

	if raw.VocabSize <= 0 {
		return Llama{}, fmt.Errorf("vocab_size must be positive, got %d", raw.VocabSize)
	}
	if raw.HiddenSize <= 0 {
		return Llama{}, fmt.Errorf("hidden_size must be positive, got %d", raw.HiddenSize)
	}
	if raw.NumHiddenLayers <= 0 {
		return Llama{}, fmt.Errorf("num_hidden_layers must be positive, got %d", raw.NumHiddenLayers)
	}
	if raw.NumAttentionHeads <= 0 {
		return Llama{}, fmt.Errorf("num_attention_heads must be positive, got %d", raw.NumAttentionHeads)
	}
	if raw.IntermediateSize <= 0 {
		return Llama{}, fmt.Errorf("intermediate_size must be positive, got %d", raw.IntermediateSize)
	}

	kvHeads := raw.NumKeyValueHeads
	if kvHeads == 0 {
		kvHeads = raw.NumAttentionHeads
	}
	if kvHeads < 0 || raw.NumAttentionHeads%kvHeads != 0 {
		return Llama{}, fmt.Errorf("num_attention_heads (%d) must be a positive multiple of num_key_value_heads (%d)", raw.NumAttentionHeads, kvHeads)
	}

	headDim := raw.HeadDim
	if headDim == 0 {
		if raw.HiddenSize%raw.NumAttentionHeads != 0 {
			return Llama{}, fmt.Errorf("hidden_size (%d) not divisible by num_attention_heads (%d) and head_dim omitted", raw.HiddenSize, raw.NumAttentionHeads)
		}
		headDim = raw.HiddenSize / raw.NumAttentionHeads
	}
	if headDim <= 0 || headDim%2 != 0 {
		return Llama{}, fmt.Errorf("head_dim must be a positive even integer, got %d", headDim)
	}

	eps := 1e-6
	if raw.RMSNormEps != nil {
		eps = *raw.RMSNormEps
	}
	if eps <= 0 {
		return Llama{}, fmt.Errorf("rms_norm_eps must be positive, got %g", eps)
	}

	ropeType, ropeTheta, err := resolveRoPE(&raw)
	if err != nil {
		return Llama{}, err
	}

	// Hugging Face defaults: qwen2 carries QKV bias unless disabled; the other C1
	// families do not. Fused QKV families (phi3, internlm2) do not implement bias.
	attnBias := raw.ModelType == "qwen2"
	if raw.AttentionBias != nil {
		attnBias = *raw.AttentionBias
	}
	if attnBias && (raw.ModelType == "phi3" || raw.ModelType == "internlm2") {
		return Llama{}, fmt.Errorf("attention_bias=true is not implemented for %s", raw.ModelType)
	}

	// Every supported family's HF config class defaults tie_word_embeddings to false,
	// so an omitted field means the checkpoint carries its own LM head. Defaulting to
	// tied would silently reuse the embedding matrix when lm_head.weight is present.
	tieEmbed := raw.TieWordEmbeddings != nil && *raw.TieWordEmbeddings

	embMul, attnScale, residMul, logitsScale, err := resolveGraniteScalars(&raw)
	if err != nil {
		return Llama{}, err
	}
	if attnScale == 0 {
		attnScale = 1.0 / math.Sqrt(float64(headDim))
	}

	return Llama{
		ModelType:             raw.ModelType,
		VocabSize:             raw.VocabSize,
		HiddenSize:            raw.HiddenSize,
		NumHiddenLayers:       raw.NumHiddenLayers,
		NumAttentionHeads:     raw.NumAttentionHeads,
		NumKeyValueHeads:      kvHeads,
		HeadDim:               headDim,
		IntermediateSize:      raw.IntermediateSize,
		MaxPositionEmbeddings: raw.MaxPositionEmbeddings,
		RMSNormEps:            eps,
		RopeTheta:             ropeTheta,
		RopeType:              ropeType,
		TieWordEmbeddings:     tieEmbed,
		AttentionBias:         attnBias,
		EmbeddingMultiplier:   embMul,
		AttentionScale:        attnScale,
		ResidualMultiplier:    residMul,
		LogitsScaling:         logitsScale,
	}, nil
}

// resolveGraniteScalars returns granite's four multipliers, defaulting each to 1.0 as
// HF's GraniteConfig does (so granite's default attention scale is 1.0, not
// 1/sqrt(head_dim)). For other families it returns attnScale 0, which Parse replaces
// with the standard scale, and rejects any multiplier the config sets.
func resolveGraniteScalars(raw *rawLlamaConfig) (embMul, attnScale, residMul, logitsScale float64, err error) {
	if raw.ModelType != "granite" {
		if raw.EmbeddingMultiplier != nil {
			return 0, 0, 0, 0, fmt.Errorf("embedding_multiplier is only implemented for granite, not %q", raw.ModelType)
		}
		if raw.AttentionMultiplier != nil {
			return 0, 0, 0, 0, fmt.Errorf("attention_multiplier is only implemented for granite, not %q", raw.ModelType)
		}
		if raw.ResidualMultiplier != nil {
			return 0, 0, 0, 0, fmt.Errorf("residual_multiplier is only implemented for granite, not %q", raw.ModelType)
		}
		if raw.LogitsScaling != nil {
			return 0, 0, 0, 0, fmt.Errorf("logits_scaling is only implemented for granite, not %q", raw.ModelType)
		}
		return 1.0, 0, 1.0, 1.0, nil
	}

	embMul = 1.0
	if raw.EmbeddingMultiplier != nil {
		embMul = *raw.EmbeddingMultiplier
	}
	attnScale = 1.0
	if raw.AttentionMultiplier != nil {
		attnScale = *raw.AttentionMultiplier
	}
	residMul = 1.0
	if raw.ResidualMultiplier != nil {
		residMul = *raw.ResidualMultiplier
	}
	logitsScale = 1.0
	if raw.LogitsScaling != nil {
		logitsScale = *raw.LogitsScaling
	}

	for _, sc := range []struct {
		name string
		val  float64
	}{
		{"embedding_multiplier", embMul},
		{"attention_multiplier", attnScale},
		{"residual_multiplier", residMul},
		{"logits_scaling", logitsScale},
	} {
		if math.IsNaN(sc.val) || math.IsInf(sc.val, 0) || sc.val <= 0 {
			return 0, 0, 0, 0, fmt.Errorf("%s must be a positive finite number, got %g", sc.name, sc.val)
		}
	}
	return embMul, attnScale, residMul, logitsScale, nil
}

// resolveRoPE returns the RoPE kind ("default" or "dynamic") and base theta.
//
// HF configs may state theta at the top level, in rope_parameters (transformers
// 5.x) or in rope_scaling, and may name the kind in either object as "rope_type" or
// the older "type". Values that disagree are an error rather than a silent choice.
func resolveRoPE(raw *rawLlamaConfig) (string, float64, error) {
	if raw.PartialRotaryFactor != nil && *raw.PartialRotaryFactor != 1.0 {
		return "", 0, fmt.Errorf("partial_rotary_factor=%g is not implemented", *raw.PartialRotaryFactor)
	}

	kindScaling, err := checkRopeKind("rope_scaling", raw.RopeScaling, raw.MaxPositionEmbeddings)
	if err != nil {
		return "", 0, err
	}
	kindParams, err := checkRopeKind("rope_parameters", raw.RopeParameters, raw.MaxPositionEmbeddings)
	if err != nil {
		return "", 0, err
	}
	if kindScaling != "" && kindParams != "" && kindScaling != kindParams {
		return "", 0, fmt.Errorf("conflicting rope_scaling kind %q and rope_parameters kind %q", kindScaling, kindParams)
	}
	ropeType := cmp.Or(kindParams, kindScaling, "default")

	theta := 10000.0
	if raw.RopeTheta != nil {
		theta = *raw.RopeTheta
	}
	if raw.RopeParameters != nil && raw.RopeParameters.RopeTheta != nil {
		if raw.RopeTheta != nil && *raw.RopeTheta != *raw.RopeParameters.RopeTheta {
			return "", 0, fmt.Errorf("conflicting rope_theta (%g) and rope_parameters.rope_theta (%g)", *raw.RopeTheta, *raw.RopeParameters.RopeTheta)
		}
		theta = *raw.RopeParameters.RopeTheta
	}
	if raw.RopeScaling != nil && raw.RopeScaling.RopeTheta != nil {
		if (raw.RopeTheta != nil && *raw.RopeTheta != *raw.RopeScaling.RopeTheta) ||
			(raw.RopeParameters != nil && raw.RopeParameters.RopeTheta != nil && *raw.RopeParameters.RopeTheta != *raw.RopeScaling.RopeTheta) {
			return "", 0, fmt.Errorf("conflicting rope_theta (%g) and rope_scaling.rope_theta (%g)", theta, *raw.RopeScaling.RopeTheta)
		}
		theta = *raw.RopeScaling.RopeTheta
	}
	if math.IsNaN(theta) || math.IsInf(theta, 0) || theta <= 0 {
		return "", 0, fmt.Errorf("rope_theta must be positive, got %g", theta)
	}
	return ropeType, theta, nil
}

// checkRopeKind returns the kind named by one rope object, rejecting every variant
// the forward does not implement (longrope, yarn, llama3, partial rotary, ...).
// "dynamic" (NTK) is accepted because it is plain RoPE until the sequence exceeds
// maxPos; the forward refuses longer sequences.
func checkRopeKind(field string, rc *rawRopeCfg, maxPos int) (string, error) {
	if rc == nil {
		return "", nil
	}
	if rc.PartialRotaryFactor != nil && *rc.PartialRotaryFactor != 1.0 {
		return "", fmt.Errorf("%s.partial_rotary_factor=%g is not implemented", field, *rc.PartialRotaryFactor)
	}
	if len(rc.ShortFactor) > 0 || len(rc.LongFactor) > 0 {
		return "", fmt.Errorf("%s longrope short_factor/long_factor is not implemented", field)
	}
	kind := cmp.Or(rc.RopeType, rc.Type)
	switch kind {
	case "", "default":
		return kind, nil
	case "dynamic":
		if maxPos <= 0 {
			return "", fmt.Errorf("%s kind %q requires positive max_position_embeddings, got %d", field, kind, maxPos)
		}
		if rc.Factor == nil || math.IsNaN(*rc.Factor) || math.IsInf(*rc.Factor, 0) || *rc.Factor <= 0 {
			return "", fmt.Errorf("%s kind %q requires positive factor", field, kind)
		}
		return kind, nil
	default:
		return "", fmt.Errorf("%s kind %q is not implemented", field, kind)
	}
}
