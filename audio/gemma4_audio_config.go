// Config parsing and validation for the Gemma 4 conformer audio tower
// (Gemma4AudioConfig in HF configuration_gemma4.py).

package audio

import (
	"encoding/json"
	"fmt"
	"math"
)

// Gemma4AudioConfig holds the resolved hyperparameters for Gemma4AudioModel
// and its optional Gemma4MultimodalEmbedder projection.
type Gemma4AudioConfig struct {
	HiddenSize                  int
	NumHiddenLayers             int
	NumAttentionHeads           int
	HiddenAct                   string
	SubsamplingConvChannels     [2]int
	ConvKernelSize              int
	ResidualWeight              float64
	AttentionChunkSize          int
	AttentionContextLeft        int
	AttentionContextRight       int
	AttentionLogitCap           float64
	AttentionInvalidLogitsValue float64
	UseClippedLinears           bool
	RMSNormEps                  float64
	GradientClipping            float64
	OutputProjDims              int
	TextHiddenSize              int // optional; from text_config.hidden_size when present
}

type rawGemma4AudioConfig struct {
	ModelType                   string   `json:"model_type"`
	HiddenSize                  *int     `json:"hidden_size"`
	NumHiddenLayers             *int     `json:"num_hidden_layers"`
	NumAttentionHeads           *int     `json:"num_attention_heads"`
	HiddenAct                   string   `json:"hidden_act"`
	SubsamplingConvChannels     []int    `json:"subsampling_conv_channels"`
	ConvKernelSize              *int     `json:"conv_kernel_size"`
	ResidualWeight              *float64 `json:"residual_weight"`
	AttentionChunkSize          *int     `json:"attention_chunk_size"`
	AttentionContextLeft        *int     `json:"attention_context_left"`
	AttentionContextRight       *int     `json:"attention_context_right"`
	AttentionLogitCap           *float64 `json:"attention_logit_cap"`
	AttentionInvalidLogitsValue *float64 `json:"attention_invalid_logits_value"`
	UseClippedLinears           *bool    `json:"use_clipped_linears"`
	RMSNormEps                  *float64 `json:"rms_norm_eps"`
	GradientClipping            *float64 `json:"gradient_clipping"`
	OutputProjDims              *int     `json:"output_proj_dims"`
}

type rawGemma4TextConfig struct {
	HiddenSize *int `json:"hidden_size"`
}

type rawGemma4TopConfig struct {
	ModelType   string                `json:"model_type"`
	AudioConfig *rawGemma4AudioConfig `json:"audio_config"`
	TextConfig  *rawGemma4TextConfig  `json:"text_config"`
}

func optFloat64(p *float64, def float64) float64 {
	if p == nil {
		return def
	}
	return *p
}

func optBool(p *bool, def bool) bool {
	if p == nil {
		return def
	}
	return *p
}

// ParseGemma4AudioConfig parses and validates the audio-tower fields of a
// Gemma 4 config.json, accepting both standalone gemma4_audio configs and
// composite configs (model_type "gemma4" or "embedding_gemma2") containing an
// audio_config section.
func ParseGemma4AudioConfig(data []byte) (Gemma4AudioConfig, error) {
	var top rawGemma4TopConfig
	if err := json.Unmarshal(data, &top); err != nil {
		return Gemma4AudioConfig{}, fmt.Errorf("parse gemma4_audio config.json: %w", err)
	}

	var ac *rawGemma4AudioConfig
	switch top.ModelType {
	case "gemma4_audio":
		var standalone rawGemma4AudioConfig
		if err := json.Unmarshal(data, &standalone); err != nil {
			return Gemma4AudioConfig{}, fmt.Errorf("parse gemma4_audio config.json: %w", err)
		}
		ac = &standalone
	case "gemma4", "embedding_gemma2":
		if top.AudioConfig == nil {
			return Gemma4AudioConfig{}, fmt.Errorf("model_type %q config is missing audio_config", top.ModelType)
		}
		ac = top.AudioConfig
	default:
		return Gemma4AudioConfig{}, fmt.Errorf("unsupported model_type %q (want \"gemma4_audio\", \"gemma4\", or \"embedding_gemma2\")", top.ModelType)
	}

	if ac.ModelType != "" && ac.ModelType != "gemma4_audio" {
		return Gemma4AudioConfig{}, fmt.Errorf("unsupported audio_config.model_type %q (want \"gemma4_audio\")", ac.ModelType)
	}

	act := ac.HiddenAct
	if act == "" {
		act = "silu"
	}
	if err := validateActivation(act); err != nil {
		return Gemma4AudioConfig{}, fmt.Errorf("hidden_act: %w", err)
	}

	subCh := [2]int{128, 32}
	if ac.SubsamplingConvChannels != nil {
		if len(ac.SubsamplingConvChannels) != 2 {
			return Gemma4AudioConfig{}, fmt.Errorf("subsampling_conv_channels must have length 2, got %d", len(ac.SubsamplingConvChannels))
		}
		subCh = [2]int{ac.SubsamplingConvChannels[0], ac.SubsamplingConvChannels[1]}
	}

	var textHidden int
	if top.TextConfig != nil && top.TextConfig.HiddenSize != nil {
		textHidden = *top.TextConfig.HiddenSize
		if textHidden <= 0 {
			return Gemma4AudioConfig{}, fmt.Errorf("text_config.hidden_size must be positive, got %d", textHidden)
		}
	}

	cfg := Gemma4AudioConfig{
		HiddenSize:                  optInt(ac.HiddenSize, 1024),
		NumHiddenLayers:             optInt(ac.NumHiddenLayers, 12),
		NumAttentionHeads:           optInt(ac.NumAttentionHeads, 8),
		HiddenAct:                   act,
		SubsamplingConvChannels:     subCh,
		ConvKernelSize:              optInt(ac.ConvKernelSize, 5),
		ResidualWeight:              optFloat64(ac.ResidualWeight, 0.5),
		AttentionChunkSize:          optInt(ac.AttentionChunkSize, 12),
		AttentionContextLeft:        optInt(ac.AttentionContextLeft, 13),
		AttentionContextRight:       optInt(ac.AttentionContextRight, 0),
		AttentionLogitCap:           optFloat64(ac.AttentionLogitCap, 50.0),
		AttentionInvalidLogitsValue: optFloat64(ac.AttentionInvalidLogitsValue, -1.0e9),
		UseClippedLinears:           optBool(ac.UseClippedLinears, true),
		RMSNormEps:                  optFloat64(ac.RMSNormEps, 1e-6),
		GradientClipping:            optFloat64(ac.GradientClipping, 1e10),
		OutputProjDims:              optInt(ac.OutputProjDims, 1536),
		TextHiddenSize:              textHidden,
	}
	if err := cfg.validate(); err != nil {
		return Gemma4AudioConfig{}, err
	}
	return cfg, nil
}

func (c Gemma4AudioConfig) validate() error {
	switch {
	case c.HiddenSize <= 0 || c.HiddenSize%2 != 0:
		return fmt.Errorf("hidden_size must be a positive even integer, got %d", c.HiddenSize)
	case c.NumHiddenLayers <= 0:
		return fmt.Errorf("num_hidden_layers must be positive, got %d", c.NumHiddenLayers)
	case c.NumAttentionHeads <= 0 || c.HiddenSize%c.NumAttentionHeads != 0:
		return fmt.Errorf("hidden_size (%d) must be divisible by positive num_attention_heads (%d)", c.HiddenSize, c.NumAttentionHeads)
	case c.SubsamplingConvChannels[0] < 4 || c.SubsamplingConvChannels[1] <= 0:
		return fmt.Errorf("subsampling_conv_channels must have ch0 >= 4 and ch1 > 0, got %v", c.SubsamplingConvChannels)
	case c.ConvKernelSize <= 0:
		return fmt.Errorf("conv_kernel_size must be positive, got %d", c.ConvKernelSize)
	case math.IsNaN(c.ResidualWeight) || math.IsInf(c.ResidualWeight, 0):
		return fmt.Errorf("residual_weight must be finite, got %g", c.ResidualWeight)
	case c.AttentionChunkSize <= 0:
		return fmt.Errorf("attention_chunk_size must be positive, got %d", c.AttentionChunkSize)
	case c.AttentionContextLeft <= 0:
		return fmt.Errorf("attention_context_left must be positive, got %d", c.AttentionContextLeft)
	case c.AttentionContextRight < 0:
		return fmt.Errorf("attention_context_right must be non-negative, got %d", c.AttentionContextRight)
	case math.IsNaN(c.AttentionLogitCap) || math.IsInf(c.AttentionLogitCap, 0) || c.AttentionLogitCap <= 0:
		return fmt.Errorf("attention_logit_cap must be positive finite, got %g", c.AttentionLogitCap)
	case math.IsNaN(c.AttentionInvalidLogitsValue) || math.IsInf(c.AttentionInvalidLogitsValue, 0):
		return fmt.Errorf("attention_invalid_logits_value must be finite, got %g", c.AttentionInvalidLogitsValue)
	case math.IsNaN(c.RMSNormEps) || math.IsInf(c.RMSNormEps, 0) || c.RMSNormEps <= 0:
		return fmt.Errorf("rms_norm_eps must be positive finite, got %g", c.RMSNormEps)
	case math.IsNaN(c.GradientClipping) || math.IsInf(c.GradientClipping, 0) || c.GradientClipping <= 0:
		return fmt.Errorf("gradient_clipping must be positive finite, got %g", c.GradientClipping)
	case c.OutputProjDims <= 0:
		return fmt.Errorf("output_proj_dims must be positive, got %d", c.OutputProjDims)
	default:
		return nil
	}
}

func (c Gemma4AudioConfig) contextSize() int {
	return c.AttentionChunkSize + (c.AttentionContextLeft - 1) + c.AttentionContextRight
}

func (c Gemma4AudioConfig) projInputDim() int {
	return (c.SubsamplingConvChannels[0] / 4) * c.SubsamplingConvChannels[1]
}
