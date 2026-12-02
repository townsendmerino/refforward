package main

import (
	"encoding/json"
	"fmt"

	"github.com/townsendmerino/refforward/config"
)

// validateMeta checks any known checkpoint or input-shape fields present in meta
// against the loaded encoder config and case count, failing loudly on mismatch
// rather than copying a stale or wrong value into the golden.
func validateMeta(meta orderedObject, cfg config.Encoder, nCases int) error {
	for _, f := range meta {
		switch f.Key {
		case "hidden":
			if err := checkMetaInt(f, cfg.HiddenSize); err != nil {
				return err
			}
		case "embedding_dim":
			if err := checkMetaInt(f, cfg.OutputDim()); err != nil {
				return err
			}
		case "layers":
			if err := checkMetaInt(f, cfg.NumHiddenLayers); err != nil {
				return err
			}
		case "heads":
			if err := checkMetaInt(f, cfg.NumAttentionHeads); err != nil {
				return err
			}
		case "intermediate":
			if err := checkMetaInt(f, cfg.IntermediateSize); err != nil {
				return err
			}
		case "max_pos":
			if err := checkMetaInt(f, cfg.MaxPositionEmbeddings); err != nil {
				return err
			}
		case "type_vocab":
			if err := checkMetaInt(f, cfg.TypeVocabSize); err != nil {
				return err
			}
		case "ln_eps":
			if err := checkMetaFloat(f, cfg.LayerNormEps); err != nil {
				return err
			}
		case "pad_token_id":
			if err := checkMetaInt(f, cfg.PadTokenID); err != nil {
				return err
			}
		case "pos_offset":
			if err := checkMetaInt(f, cfg.PositionOffset); err != nil {
				return err
			}
		case "model_type":
			if err := checkMetaString(f, cfg.ModelType); err != nil {
				return err
			}
		case "labels":
			if err := checkMetaInt(f, cfg.NumLabels); err != nil {
				return err
			}
		case "vocab":
			if err := checkMetaInt(f, cfg.VocabSize); err != nil {
				return err
			}
		case "vocab_size":
			// Tokenizer vocab_size may be smaller than the checkpoint's padded
			// embedding table (e.g. CodeRankEmbed pads 30522 to 30528).
			var got int
			if err := json.Unmarshal(f.Raw, &got); err != nil {
				return fmt.Errorf("meta.%s: expected integer: %w", f.Key, err)
			}
			if got <= 0 || got > cfg.VocabSize {
				return fmt.Errorf("meta.%s = %d out of checkpoint vocab range [1, %d]", f.Key, got, cfg.VocabSize)
			}
		case "n_cases":
			if err := checkMetaInt(f, nCases); err != nil {
				return err
			}
		case "num_experts":
			if err := checkMetaInt(f, cfg.NumExperts); err != nil {
				return err
			}
		case "moe_top_k":
			if err := checkMetaInt(f, cfg.MoETopK); err != nil {
				return err
			}
		case "moe_every_n_layers":
			if err := checkMetaInt(f, cfg.MoEEveryNLayers); err != nil {
				return err
			}
		case "rotary_base", "rope_theta":
			if err := checkMetaFloat(f, cfg.RopeTheta); err != nil {
				return err
			}
		case "pooling":
			if cfg.Pooling == config.PoolNone {
				return fmt.Errorf("meta.pooling is set, but checkpoint declares no sentence-transformers pooling")
			}
			if err := checkMetaString(f, cfg.Pooling.String()); err != nil {
				return err
			}
		case "act":
			if err := checkMetaString(f, encoderActName(cfg)); err != nil {
				return err
			}
		case "pos":
			if err := checkMetaString(f, encoderPosName(cfg)); err != nil {
				return err
			}
		}
	}
	return nil
}

func checkMetaInt(f jsonField, want int) error {
	var got int
	if err := json.Unmarshal(f.Raw, &got); err != nil {
		return fmt.Errorf("meta.%s: expected integer: %w", f.Key, err)
	}
	if got != want {
		return fmt.Errorf("meta.%s = %d, checkpoint has %d", f.Key, got, want)
	}
	return nil
}

func checkMetaFloat(f jsonField, want float64) error {
	var got float64
	if err := json.Unmarshal(f.Raw, &got); err != nil {
		return fmt.Errorf("meta.%s: expected number: %w", f.Key, err)
	}
	if got != want {
		return fmt.Errorf("meta.%s = %g, checkpoint has %g", f.Key, got, want)
	}
	return nil
}

func checkMetaString(f jsonField, want string) error {
	var got string
	if err := json.Unmarshal(f.Raw, &got); err != nil {
		return fmt.Errorf("meta.%s: expected string: %w", f.Key, err)
	}
	if got != want {
		return fmt.Errorf("meta.%s = %q, checkpoint has %q", f.Key, got, want)
	}
	return nil
}

func encoderActName(cfg config.Encoder) string {
	if cfg.MLPType == config.EncMLPGated {
		if cfg.HiddenAct == config.ActSiLU {
			return "swiglu"
		}
		return "geglu"
	}
	if cfg.HiddenAct == config.ActSiLU {
		return "silu"
	}
	return "gelu"
}

func encoderPosName(cfg config.Encoder) string {
	if cfg.PosType == config.EncPosRoPE {
		return "rope"
	}
	return "absolute"
}
