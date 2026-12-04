package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/townsendmerino/refforward/audio"
)

// detectAudioKind infers the audio architecture from ckptDir/config.json.
func detectAudioKind(ckptDir string) (audioKind, error) {
	raw, err := os.ReadFile(filepath.Join(ckptDir, "config.json"))
	if err != nil {
		return "", fmt.Errorf("read config.json: %w", err)
	}
	var top struct {
		ModelType   string `json:"model_type"`
		AudioConfig *struct {
			ModelType string `json:"model_type"`
		} `json:"audio_config"`
		ThinkerConfig *struct {
			ModelType   string `json:"model_type"`
			AudioConfig *struct {
				ModelType string `json:"model_type"`
			} `json:"audio_config"`
		} `json:"thinker_config"`
	}
	if err := json.Unmarshal(raw, &top); err != nil {
		return "", fmt.Errorf("parse config.json: %w", err)
	}

	switch top.ModelType {
	case "whisper":
		return akindWhisper, nil
	case "qwen3_asr", "qwen3_asr_thinker", "qwen3_asr_encoder":
		return akindQwen3ASR, nil
	case "voxtral", "voxtral_encoder":
		return akindVoxtral, nil
	case "gemma4_audio":
		return akindGemma4Audio, nil
	}

	var audioMT string
	switch {
	case top.AudioConfig != nil && top.AudioConfig.ModelType != "":
		audioMT = top.AudioConfig.ModelType
	case top.ThinkerConfig != nil && top.ThinkerConfig.AudioConfig != nil && top.ThinkerConfig.AudioConfig.ModelType != "":
		audioMT = top.ThinkerConfig.AudioConfig.ModelType
	}
	switch audioMT {
	case "gemma4_audio":
		return akindGemma4Audio, nil
	case "qwen3_asr_encoder":
		return akindQwen3ASR, nil
	case "voxtral_encoder":
		return akindVoxtral, nil
	}
	return "", fmt.Errorf("cannot infer audio kind from config.json (model_type=%q, audio_config.model_type=%q); pass -kind", top.ModelType, audioMT)
}

// readAudioTokenID reads audio_token_id from a multimodal audio checkpoint's
// config.json (supporting both top-level and thinker_config layouts).
func readAudioTokenID(ckptDir string) (int, bool, error) {
	raw, err := os.ReadFile(filepath.Join(ckptDir, "config.json"))
	if err != nil {
		return 0, false, fmt.Errorf("read config.json: %w", err)
	}
	var cfg struct {
		AudioTokenID  *int `json:"audio_token_id"`
		ThinkerConfig *struct {
			AudioTokenID *int `json:"audio_token_id"`
		} `json:"thinker_config"`
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return 0, false, fmt.Errorf("parse config.json: %w", err)
	}
	if cfg.AudioTokenID != nil {
		return *cfg.AudioTokenID, true, nil
	}
	if cfg.ThinkerConfig != nil && cfg.ThinkerConfig.AudioTokenID != nil {
		return *cfg.ThinkerConfig.AudioTokenID, true, nil
	}
	return 0, false, nil
}

func validateWhisperMeta(meta orderedObject, cfg audio.WhisperConfig) error {
	for _, f := range meta {
		switch f.Key {
		case "d_model":
			if err := checkMetaInt(f, cfg.DModel); err != nil {
				return err
			}
		case "num_mel_bins", "mels":
			if err := checkMetaInt(f, cfg.NumMelBins); err != nil {
				return err
			}
		case "max_source_positions":
			if err := checkMetaInt(f, cfg.MaxSourcePositions); err != nil {
				return err
			}
		case "encoder_layers":
			if err := checkMetaInt(f, cfg.EncoderLayers); err != nil {
				return err
			}
		case "decoder_layers":
			if err := checkMetaInt(f, cfg.DecoderLayers); err != nil {
				return err
			}
		case "vocab_size":
			if err := checkMetaInt(f, cfg.VocabSize); err != nil {
				return err
			}
		case "start":
			if err := checkMetaInt(f, cfg.DecoderStartTokenID); err != nil {
				return err
			}
		}
	}
	return nil
}

func validateWhisperEncoderCaseMeta(caseName string, cObj orderedObject, frames, dModel int) error {
	for _, f := range cObj {
		switch f.Key {
		case "frames":
			if err := checkNestedMetaInt("cases."+caseName, f, frames); err != nil {
				return err
			}
		case "d_model":
			if err := checkNestedMetaInt("cases."+caseName, f, dModel); err != nil {
				return err
			}
		}
	}
	return nil
}

func validateWhisperDecoderCaseMeta(caseName string, cObj orderedObject, encFrames, dModel, nTokens int, hasLogits bool) error {
	for _, f := range cObj {
		switch f.Key {
		case "frames":
			if err := checkNestedMetaInt("cases."+caseName, f, encFrames); err != nil {
				return err
			}
		case "d_model":
			if err := checkNestedMetaInt("cases."+caseName, f, dModel); err != nil {
				return err
			}
		case "n_tokens":
			if hasLogits {
				if err := checkNestedMetaInt("cases."+caseName, f, nTokens); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

func validateQwen3ASRMeta(meta orderedObject, cfg audio.Qwen3ASRConfig) error {
	for _, f := range meta {
		switch f.Key {
		case "d_model":
			if err := checkMetaInt(f, cfg.DModel); err != nil {
				return err
			}
		case "out_dim", "output_dim":
			if err := checkMetaInt(f, cfg.OutputDim); err != nil {
				return err
			}
		case "num_mel_bins":
			if err := checkMetaInt(f, cfg.NumMelBins); err != nil {
				return err
			}
		}
	}
	return nil
}

func validateQwen3ASRCaseMeta(caseName string, cObj orderedObject, cfg audio.Qwen3ASRConfig, tLen, valid, tokens int) error {
	for _, f := range cObj {
		switch f.Key {
		case "d_model":
			if err := checkNestedMetaInt("cases."+caseName, f, cfg.DModel); err != nil {
				return err
			}
		case "out_dim":
			if err := checkNestedMetaInt("cases."+caseName, f, cfg.OutputDim); err != nil {
				return err
			}
		case "T":
			if err := checkNestedMetaInt("cases."+caseName, f, tLen); err != nil {
				return err
			}
		case "valid":
			if err := checkNestedMetaInt("cases."+caseName, f, valid); err != nil {
				return err
			}
		case "tokens":
			if err := checkNestedMetaInt("cases."+caseName, f, tokens); err != nil {
				return err
			}
		}
	}
	return nil
}

func validateVoxtralMeta(meta orderedObject, cfg audio.VoxtralConfig, audioTokenID int, hasAudioToken bool) error {
	for _, f := range meta {
		switch f.Key {
		case "audio_token":
			if hasAudioToken {
				if err := checkMetaInt(f, audioTokenID); err != nil {
					return err
				}
			}
		case "audio_hidden":
			if err := checkMetaInt(f, cfg.AudioHiddenSize); err != nil {
				return err
			}
		case "text_hidden":
			if err := checkMetaInt(f, cfg.TextHiddenSize); err != nil {
				return err
			}
		case "num_mel_bins":
			if err := checkMetaInt(f, cfg.NumMelBins); err != nil {
				return err
			}
		}
	}
	return nil
}

func validateVoxtralCaseMeta(caseName string, cObj orderedObject, nWindows, encFrames, audioTokens int) error {
	for _, f := range cObj {
		switch f.Key {
		case "windows":
			if err := checkNestedMetaInt("cases."+caseName, f, nWindows); err != nil {
				return err
			}
		case "frames":
			if err := checkNestedMetaInt("cases."+caseName, f, encFrames); err != nil {
				return err
			}
		case "audio_tokens":
			if err := checkNestedMetaInt("cases."+caseName, f, audioTokens); err != nil {
				return err
			}
		}
	}
	return nil
}

func validateGemma4AudioMeta(meta orderedObject, cfg audio.Gemma4AudioConfig) error {
	for _, f := range meta {
		switch f.Key {
		case "audio_hidden":
			if err := checkMetaInt(f, cfg.HiddenSize); err != nil {
				return err
			}
		case "text_hidden":
			if cfg.TextHiddenSize > 0 {
				if err := checkMetaInt(f, cfg.TextHiddenSize); err != nil {
					return err
				}
			}
		case "layers":
			if err := checkMetaInt(f, cfg.NumHiddenLayers); err != nil {
				return err
			}
		case "output_proj_dims":
			if err := checkMetaInt(f, cfg.OutputProjDims); err != nil {
				return err
			}
		}
	}
	return nil
}
