// Package config parses Hugging Face config.json files for architectures
// supported by refforward.
package config

import (
	"cmp"
	"encoding/json"
	"fmt"
	"os"
)

// Llama holds the resolved hyperparameters for a Llama-cluster causal decoder
// (llama, qwen2, or mistral without sliding window).
type Llama struct {
	ModelType         string
	VocabSize         int
	HiddenSize        int
	NumHiddenLayers   int
	NumAttentionHeads int
	NumKeyValueHeads  int
	HeadDim           int
	IntermediateSize  int
	RMSNormEps        float64
	RopeTheta         float64
	TieWordEmbeddings bool
	AttentionBias     bool
}

type rawLlamaConfig struct {
	ModelType           string      `json:"model_type"`
	VocabSize           int         `json:"vocab_size"`
	HiddenSize          int         `json:"hidden_size"`
	NumHiddenLayers     int         `json:"num_hidden_layers"`
	NumAttentionHeads   int         `json:"num_attention_heads"`
	NumKeyValueHeads    int         `json:"num_key_value_heads"`
	HeadDim             int         `json:"head_dim"`
	IntermediateSize    int         `json:"intermediate_size"`
	RMSNormEps          *float64    `json:"rms_norm_eps"`
	RopeTheta           *float64    `json:"rope_theta"`
	RopeScaling         *rawRopeCfg `json:"rope_scaling"`
	RopeParameters      *rawRopeCfg `json:"rope_parameters"`
	PartialRotaryFactor *float64    `json:"partial_rotary_factor"`
	TieWordEmbeddings   *bool       `json:"tie_word_embeddings"`
	AttentionBias       *bool       `json:"attention_bias"`
	MLPBias             bool        `json:"mlp_bias"`
	HiddenAct           string      `json:"hidden_act"`
	SlidingWindow       *int        `json:"sliding_window"`
	UseSlidingWindow    *bool       `json:"use_sliding_window"`
}

type rawRopeCfg struct {
	RopeType            string   `json:"rope_type"`
	Type                string   `json:"type"`
	RopeTheta           *float64 `json:"rope_theta"`
	PartialRotaryFactor *float64 `json:"partial_rotary_factor"`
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
	case "llama", "qwen2", "mistral":
	default:
		return Llama{}, fmt.Errorf("unsupported model_type %q (supported: llama, qwen2, mistral)", raw.ModelType)
	}

	// Qwen2 configs carry sliding_window even when it is off; HF applies it only when
	// use_sliding_window is true (default false). Mistral has no such switch.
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

	ropeTheta, err := resolveRoPE(&raw)
	if err != nil {
		return Llama{}, err
	}

	// Hugging Face defaults: qwen2 carries QKV bias unless disabled; llama/mistral do not.
	attnBias := raw.ModelType == "qwen2"
	if raw.AttentionBias != nil {
		attnBias = *raw.AttentionBias
	}

	// Hugging Face defaults: mistral leaves embeddings untied; llama/qwen2 default to tied.
	tieEmbed := raw.ModelType != "mistral"
	if raw.TieWordEmbeddings != nil {
		tieEmbed = *raw.TieWordEmbeddings
	}

	return Llama{
		ModelType:         raw.ModelType,
		VocabSize:         raw.VocabSize,
		HiddenSize:        raw.HiddenSize,
		NumHiddenLayers:   raw.NumHiddenLayers,
		NumAttentionHeads: raw.NumAttentionHeads,
		NumKeyValueHeads:  kvHeads,
		HeadDim:           headDim,
		IntermediateSize:  raw.IntermediateSize,
		RMSNormEps:        eps,
		RopeTheta:         ropeTheta,
		TieWordEmbeddings: tieEmbed,
		AttentionBias:     attnBias,
	}, nil
}

func resolveRoPE(raw *rawLlamaConfig) (float64, error) {
	if raw.PartialRotaryFactor != nil && *raw.PartialRotaryFactor != 1.0 {
		return 0, fmt.Errorf("partial_rotary_factor=%g is not implemented", *raw.PartialRotaryFactor)
	}

	if err := checkRopeKind("rope_scaling", raw.RopeScaling); err != nil {
		return 0, err
	}
	if err := checkRopeKind("rope_parameters", raw.RopeParameters); err != nil {
		return 0, err
	}

	theta := 10000.0
	if raw.RopeTheta != nil {
		theta = *raw.RopeTheta
	}
	if raw.RopeParameters != nil && raw.RopeParameters.RopeTheta != nil {
		if raw.RopeTheta != nil && *raw.RopeTheta != *raw.RopeParameters.RopeTheta {
			return 0, fmt.Errorf("conflicting rope_theta (%g) and rope_parameters.rope_theta (%g)", *raw.RopeTheta, *raw.RopeParameters.RopeTheta)
		}
		theta = *raw.RopeParameters.RopeTheta
	}
	if theta <= 0 {
		return 0, fmt.Errorf("rope_theta must be positive, got %g", theta)
	}
	return theta, nil
}

func checkRopeKind(field string, rc *rawRopeCfg) error {
	if rc == nil {
		return nil
	}
	if rc.PartialRotaryFactor != nil && *rc.PartialRotaryFactor != 1.0 {
		return fmt.Errorf("%s.partial_rotary_factor=%g is not implemented", field, *rc.PartialRotaryFactor)
	}
	kind := cmp.Or(rc.RopeType, rc.Type)
	if kind != "" && kind != "default" {
		return fmt.Errorf("%s kind %q is not implemented", field, kind)
	}
	return nil
}
