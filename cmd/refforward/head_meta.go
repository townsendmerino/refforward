package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"

	"github.com/townsendmerino/refforward/heads"
)

// detectHeadKind infers the head architecture from the files in ckptDir.
func detectHeadKind(ckptDir string) (headKind, error) {
	if _, err := os.Stat(filepath.Join(ckptDir, "joint_head_config.json")); err == nil {
		return hkindClef, nil
	}
	if _, err := os.Stat(filepath.Join(ckptDir, "judge_config.json")); err == nil {
		return hkindJEV, nil
	}
	cfgPath := filepath.Join(ckptDir, "config.json")
	raw, err := os.ReadFile(cfgPath)
	if err != nil {
		return "", fmt.Errorf("detect head kind in %s: no joint_head_config.json, judge_config.json, or config.json", ckptDir)
	}
	var probe struct {
		MarkovRank   int              `json:"markov_rank"`
		BlockSize    int              `json:"block_size"`
		DFlashConfig *json.RawMessage `json:"dflash_config"`
	}
	if err := json.Unmarshal(raw, &probe); err != nil {
		return "", fmt.Errorf("parse %s: %w", cfgPath, err)
	}
	if probe.MarkovRank > 0 {
		return hkindDSpark, nil
	}
	if probe.BlockSize > 0 || probe.DFlashConfig != nil {
		return hkindDFlash, nil
	}
	return "", fmt.Errorf("cannot detect head kind from %s (set -kind explicitly)", cfgPath)
}

// validateClefMeta validates known ClefHead config fields in meta against cfg.
func validateClefMeta(meta orderedObject, cfg heads.ClefConfig) error {
	for _, f := range meta {
		switch f.Key {
		case "head":
			var obj orderedObject
			if err := json.Unmarshal(f.Raw, &obj); err != nil {
				return fmt.Errorf("meta.head: expected JSON object: %w", err)
			}
			for _, sf := range obj {
				if err := checkClefConfigField("head", sf, cfg); err != nil {
					return err
				}
			}
		case "hidden_size", "width", "routing_layers", "layers", "heads", "feedforward":
			if err := checkClefConfigField("", f, cfg); err != nil {
				return err
			}
		}
	}
	return nil
}

func checkClefConfigField(parent string, f jsonField, cfg heads.ClefConfig) error {
	want := 0
	switch f.Key {
	case "hidden_size":
		want = cfg.HiddenSize
	case "width":
		want = cfg.Width
	case "routing_layers":
		want = cfg.RoutingLayers
	case "layers":
		want = cfg.Layers
	case "heads":
		want = cfg.Heads
	case "feedforward":
		want = cfg.Feedforward
	default:
		return nil
	}
	if parent != "" {
		return checkNestedMetaInt(parent, f, want)
	}
	return checkMetaInt(f, want)
}

// validateJEVMeta validates known JEVHead config fields in meta against cfg.
func validateJEVMeta(meta orderedObject, cfg heads.JEVConfig) error {
	for _, f := range meta {
		switch f.Key {
		case "hidden_size":
			if err := checkMetaInt(f, cfg.HiddenSize); err != nil {
				return err
			}
		case "num_slots":
			if err := checkMetaInt(f, cfg.NumSlots); err != nil {
				return err
			}
		case "weights_mode":
			if cfg.WeightsMode != "" {
				if err := checkMetaString(f, cfg.WeightsMode); err != nil {
					return err
				}
			}
		case "template_version":
			if cfg.TemplateVersion != "" {
				if err := checkMetaString(f, cfg.TemplateVersion); err != nil {
					return err
				}
			}
		case "kinds":
			var got []string
			if err := json.Unmarshal(f.Raw, &got); err != nil {
				return fmt.Errorf("meta.kinds: expected string array: %w", err)
			}
			if len(cfg.Kinds) > 0 && !slices.Equal(got, cfg.Kinds) {
				return fmt.Errorf("meta.kinds = %v, checkpoint has %v", got, cfg.Kinds)
			}
		}
	}
	return nil
}

// validateBlockDraftMeta validates top-level metadata fields against a loaded
// DFlash or DSpark BlockDraftConfig.
func validateBlockDraftMeta(meta orderedObject, cfg heads.BlockDraftConfig) error {
	for _, f := range meta {
		switch f.Key {
		case "block_size":
			if err := checkMetaInt(f, cfg.BlockSize); err != nil {
				return err
			}
		case "mask_token_id":
			if cfg.MaskTokenID >= 0 {
				if err := checkMetaInt(f, cfg.MaskTokenID); err != nil {
					return err
				}
			}
		case "hidden_size":
			if err := checkMetaInt(f, cfg.HiddenSize); err != nil {
				return err
			}
		case "num_hidden_layers":
			if err := checkMetaInt(f, cfg.NumHiddenLayers); err != nil {
				return err
			}
		case "target_layer_ids":
			var got []int
			if err := json.Unmarshal(f.Raw, &got); err != nil {
				return fmt.Errorf("meta.target_layer_ids: expected integer array: %w", err)
			}
			if !slices.Equal(got, cfg.TargetLayerIDs) {
				return fmt.Errorf("meta.target_layer_ids = %v, checkpoint has %v", got, cfg.TargetLayerIDs)
			}
		}
	}
	return nil
}

// validateBlockDraftTraceMeta validates per-trace protocol fields against cfg.
func validateBlockDraftTraceMeta(trace orderedObject, cfg heads.BlockDraftConfig, isDSpark bool) error {
	for _, f := range trace {
		switch f.Key {
		case "block_size":
			if err := checkMetaInt(f, cfg.BlockSize); err != nil {
				return err
			}
		case "mask_token_id":
			if cfg.MaskTokenID >= 0 {
				if err := checkMetaInt(f, cfg.MaskTokenID); err != nil {
					return err
				}
			}
		case "target_layer_ids":
			var got []int
			if err := json.Unmarshal(f.Raw, &got); err != nil {
				return fmt.Errorf("trace.target_layer_ids: expected integer array: %w", err)
			}
			if !slices.Equal(got, cfg.TargetLayerIDs) {
				return fmt.Errorf("trace.target_layer_ids = %v, checkpoint has %v", got, cfg.TargetLayerIDs)
			}
		case "logits_start":
			if isDSpark {
				if err := checkMetaInt(f, 0); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

// checkDraftedTokenGuard refuses to pass through a non-empty drafted_text
// string unless drafted_ids was computed and matches expect_drafted_ids.
func checkDraftedTokenGuard(trace orderedObject, hasExpect bool, expect []int, hasComputed bool, got []int) error {
	if raw, ok := trace.get("drafted_text"); ok {
		var txt string
		if err := json.Unmarshal(raw, &txt); err != nil {
			return fmt.Errorf("trace.drafted_text: expected string: %w", err)
		}
		if txt != "" {
			if !hasComputed {
				return fmt.Errorf("trace.drafted_text is %q, but drafted_ids was not computed", txt)
			}
			if !hasExpect {
				return fmt.Errorf("trace.drafted_text is %q, but trace omits expect_drafted_ids", txt)
			}
		}
		if hasExpect {
			if !hasComputed {
				return fmt.Errorf("expect_drafted_ids is set, but drafted_ids was not computed")
			}
			if !slices.Equal(got, expect) {
				return fmt.Errorf("computed drafted_ids %v != expect_drafted_ids %v for drafted_text %q", got, expect, txt)
			}
		}
	} else if hasExpect {
		if !hasComputed {
			return fmt.Errorf("expect_drafted_ids is set, but drafted_ids was not computed")
		}
		if !slices.Equal(got, expect) {
			return fmt.Errorf("computed drafted_ids %v != expect_drafted_ids %v", got, expect)
		}
	}
	return nil
}
