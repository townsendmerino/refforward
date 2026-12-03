// Voxtral audio encoder and multimodal projector (VoxtralEncoderConfig,
// VoxtralEncoder, VoxtralMultiModalProjector, VoxtralModel.get_audio_features
// in HF modeling_voxtral.py). The audio encoder reuses conv1dEncoder.

package audio

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/townsendmerino/refforward/safetensors"
)

// VoxtralConfig holds the resolved hyperparameters for Voxtral's audio tower
// and multimodal projector.
type VoxtralConfig struct {
	NumMelBins         int
	AudioHiddenSize    int
	AudioInterSize     int
	AudioLayers        int
	AudioHeads         int
	MaxSourcePositions int
	AudioActivation    string
	ProjectorAct       string
	TextHiddenSize     int
}

type rawVoxtralAudioConfig struct {
	ModelType          string `json:"model_type"`
	NumMelBins         *int   `json:"num_mel_bins"`
	HiddenSize         *int   `json:"hidden_size"`
	IntermediateSize   *int   `json:"intermediate_size"`
	NumHiddenLayers    *int   `json:"num_hidden_layers"`
	NumAttentionHeads  *int   `json:"num_attention_heads"`
	NumKeyValueHeads   *int   `json:"num_key_value_heads"`
	HeadDim            *int   `json:"head_dim"`
	MaxSourcePositions *int   `json:"max_source_positions"`
	ActivationFunction string `json:"activation_function"`
}

type rawVoxtralTextConfig struct {
	HiddenSize *int `json:"hidden_size"`
}

type rawVoxtralConfig struct {
	ModelType          string                 `json:"model_type"`
	HiddenSize         *int                   `json:"hidden_size"`
	ProjectorHiddenAct string                 `json:"projector_hidden_act"`
	AudioConfig        *rawVoxtralAudioConfig `json:"audio_config"`
	TextConfig         *rawVoxtralTextConfig  `json:"text_config"`
}

// ParseVoxtralConfig parses and validates the audio-tower and projector fields
// of a Voxtral config.json.
func ParseVoxtralConfig(data []byte) (VoxtralConfig, error) {
	var raw rawVoxtralConfig
	if err := json.Unmarshal(data, &raw); err != nil {
		return VoxtralConfig{}, fmt.Errorf("parse voxtral config.json: %w", err)
	}
	if raw.ModelType != "voxtral" {
		return VoxtralConfig{}, fmt.Errorf("unsupported model_type %q (want \"voxtral\")", raw.ModelType)
	}

	ac := raw.AudioConfig
	if ac == nil {
		ac = &rawVoxtralAudioConfig{}
	}
	if ac.ModelType != "" && ac.ModelType != "voxtral_encoder" {
		return VoxtralConfig{}, fmt.Errorf("unsupported audio_config.model_type %q (want \"voxtral_encoder\")", ac.ModelType)
	}

	audioAct := ac.ActivationFunction
	if audioAct == "" {
		audioAct = "gelu"
	}
	if err := validateActivation(audioAct); err != nil {
		return VoxtralConfig{}, fmt.Errorf("audio_config: %w", err)
	}

	projAct := raw.ProjectorHiddenAct
	if projAct == "" {
		projAct = "gelu"
	}
	if err := validateActivation(projAct); err != nil {
		return VoxtralConfig{}, fmt.Errorf("projector_hidden_act: %w", err)
	}

	textHidden := 3072
	if raw.TextConfig != nil && raw.TextConfig.HiddenSize != nil {
		textHidden = *raw.TextConfig.HiddenSize
	} else if raw.HiddenSize != nil {
		textHidden = *raw.HiddenSize
	}

	cfg := VoxtralConfig{
		NumMelBins:         optInt(ac.NumMelBins, 128),
		AudioHiddenSize:    optInt(ac.HiddenSize, 1280),
		AudioInterSize:     optInt(ac.IntermediateSize, 5120),
		AudioLayers:        optInt(ac.NumHiddenLayers, 32),
		AudioHeads:         optInt(ac.NumAttentionHeads, 20),
		MaxSourcePositions: optInt(ac.MaxSourcePositions, 1500),
		AudioActivation:    audioAct,
		ProjectorAct:       projAct,
		TextHiddenSize:     textHidden,
	}

	if ac.NumKeyValueHeads != nil && *ac.NumKeyValueHeads != cfg.AudioHeads {
		return VoxtralConfig{}, fmt.Errorf("audio_config.num_key_value_heads (%d) != num_attention_heads (%d): GQA is not implemented for voxtral_encoder", *ac.NumKeyValueHeads, cfg.AudioHeads)
	}
	if ac.HeadDim != nil && cfg.AudioHeads > 0 && *ac.HeadDim != cfg.AudioHiddenSize/cfg.AudioHeads {
		return VoxtralConfig{}, fmt.Errorf("audio_config.head_dim (%d) != hidden_size/num_attention_heads (%d)", *ac.HeadDim, cfg.AudioHiddenSize/cfg.AudioHeads)
	}

	if err := cfg.validate(); err != nil {
		return VoxtralConfig{}, err
	}
	return cfg, nil
}

func (c VoxtralConfig) validate() error {
	switch {
	case c.NumMelBins <= 0:
		return fmt.Errorf("num_mel_bins must be positive, got %d", c.NumMelBins)
	case c.AudioHiddenSize <= 0:
		return fmt.Errorf("audio_config.hidden_size must be positive, got %d", c.AudioHiddenSize)
	case c.AudioInterSize <= 0:
		return fmt.Errorf("audio_config.intermediate_size must be positive, got %d", c.AudioInterSize)
	case c.AudioLayers <= 0:
		return fmt.Errorf("audio_config.num_hidden_layers must be positive, got %d", c.AudioLayers)
	case c.AudioHeads <= 0 || c.AudioHiddenSize%c.AudioHeads != 0:
		return fmt.Errorf("audio_config.hidden_size (%d) must be divisible by positive num_attention_heads (%d)", c.AudioHiddenSize, c.AudioHeads)
	case c.MaxSourcePositions <= 0:
		return fmt.Errorf("audio_config.max_source_positions must be positive, got %d", c.MaxSourcePositions)
	case (c.MaxSourcePositions*c.AudioHiddenSize)%c.AudioInterSize != 0:
		return fmt.Errorf("max_source_positions*audio_hidden_size (%d) must be divisible by audio intermediate_size (%d)", c.MaxSourcePositions*c.AudioHiddenSize, c.AudioInterSize)
	case c.TextHiddenSize <= 0:
		return fmt.Errorf("text_config.hidden_size must be positive, got %d", c.TextHiddenSize)
	default:
		return nil
	}
}

// VoxtralAudioModel holds the loaded Voxtral audio tower and multimodal
// projector backed by a memory-mapped safetensors.Store. Call Close when done.
type VoxtralAudioModel struct {
	cfg       VoxtralConfig
	store     *safetensors.Store
	encoder   *conv1dEncoder
	projLin1W weightMatrix // [textHiddenSize, audioInterSize], no bias
	projLin2W weightMatrix // [textHiddenSize, textHiddenSize], no bias
}

// LoadVoxtralAudio loads the audio_tower and multi_modal_projector weights
// from a Voxtral checkpoint directory.
func LoadVoxtralAudio(dir string) (*VoxtralAudioModel, error) {
	cfgRaw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("read config.json: %w", err)
	}
	cfg, err := ParseVoxtralConfig(cfgRaw)
	if err != nil {
		return nil, err
	}
	store, err := safetensors.OpenDir(dir)
	if err != nil {
		return nil, fmt.Errorf("open safetensors: %w", err)
	}
	ok := false
	defer func() {
		if !ok {
			_ = store.Close()
		}
	}()

	pfx := ""
	if store.Has("model.audio_tower.conv1.weight") {
		pfx = "model."
	}

	enc, err := loadConv1dEncoder(store, pfx+"audio_tower.", conv1dEncoderSpec{
		numMelBins:         cfg.NumMelBins,
		embedDim:           cfg.AudioHiddenSize,
		numLayers:          cfg.AudioLayers,
		numHeads:           cfg.AudioHeads,
		ffnDim:             cfg.AudioInterSize,
		maxSourcePositions: cfg.MaxSourcePositions,
		activation:         cfg.AudioActivation,
	})
	if err != nil {
		return nil, err
	}

	v1, err := viewTensor(store, pfx+"multi_modal_projector.linear_1.weight", cfg.TextHiddenSize, cfg.AudioInterSize)
	if err != nil {
		return nil, err
	}
	v2, err := viewTensor(store, pfx+"multi_modal_projector.linear_2.weight", cfg.TextHiddenSize, cfg.TextHiddenSize)
	if err != nil {
		return nil, err
	}

	ok = true
	return &VoxtralAudioModel{
		cfg:       cfg,
		store:     store,
		encoder:   enc,
		projLin1W: contigMatrix(v1),
		projLin2W: contigMatrix(v2),
	}, nil
}

// Config returns the resolved VoxtralConfig.
func (m *VoxtralAudioModel) Config() VoxtralConfig {
	return m.cfg
}

// Close releases the underlying safetensors memory mappings.
func (m *VoxtralAudioModel) Close() error {
	if m == nil || m.store == nil {
		return nil
	}
	return m.store.Close()
}

// EncodeWindow runs VoxtralEncoder on a single log-mel window of shape
// [num_mel_bins][2*max_source_positions], returning
// [max_source_positions][audio_hidden_size].
func (m *VoxtralAudioModel) EncodeWindow(features [][]float64) ([][]float64, error) {
	return m.encoder.encode(features)
}

// AudioFeatures runs VoxtralModel.get_audio_features over one or more log-mel
// windows (each [num_mel_bins][2*max_source_positions]): encodes each window,
// reshapes the concatenated frames to [total_tokens][audio_intermediate_size],
// and applies VoxtralMultiModalProjector (linear_1 -> act -> linear_2).
func (m *VoxtralAudioModel) AudioFeatures(windows [][][]float64) ([][]float64, error) {
	if len(windows) == 0 {
		return nil, fmt.Errorf("windows must be non-empty")
	}
	c := m.cfg
	tokensPerWin := (c.MaxSourcePositions * c.AudioHiddenSize) / c.AudioInterSize
	stacked := make([][]float64, 0, len(windows)*tokensPerWin)
	for wi, win := range windows {
		enc, err := m.encoder.encode(win)
		if err != nil {
			return nil, fmt.Errorf("window %d: %w", wi, err)
		}
		flat := make([]float64, 0, c.MaxSourcePositions*c.AudioHiddenSize)
		for _, row := range enc {
			flat = append(flat, row...)
		}
		for t := range tokensPerWin {
			stacked = append(stacked, flat[t*c.AudioInterSize:(t+1)*c.AudioInterSize])
		}
	}
	mid := linearBatch(stacked, m.projLin1W, nil, c.TextHiddenSize, c.AudioInterSize)
	for pos := range mid {
		row := mid[pos]
		for i, v := range row {
			row[i] = applyAct(v, c.ProjectorAct)
		}
	}
	return linearBatch(mid, m.projLin2W, nil, c.TextHiddenSize, c.TextHiddenSize), nil
}
