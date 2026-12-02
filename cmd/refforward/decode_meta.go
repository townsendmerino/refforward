package main

import (
	"encoding/json"
	"fmt"
	"slices"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/forward"
)

// validateDecodeMeta checks known checkpoint-shape fields present in meta
// against the loaded decoder config so stale metadata fails loudly instead of
// being copied silently into the golden.
func validateDecodeMeta(meta orderedObject, cfg config.Llama) error {
	for _, f := range meta {
		switch f.Key {
		case "vocab_size":
			if err := checkMetaInt(f, cfg.VocabSize); err != nil {
				return err
			}
		case "sliding_window", "window":
			want := checkpointSlidingWindow(cfg)
			if err := checkMetaInt(f, want); err != nil {
				return err
			}
		case "groups":
			if cfg.NumKeyValueHeads > 0 {
				if err := checkMetaInt(f, cfg.NumAttentionHeads/cfg.NumKeyValueHeads); err != nil {
					return err
				}
			}
		case "config", "text_config":
			if err := validateNestedConfig(f.Key, f.Raw, cfg); err != nil {
				return err
			}
		case "ffn_widths":
			var got []int
			if err := json.Unmarshal(f.Raw, &got); err != nil {
				return fmt.Errorf("meta.ffn_widths: expected integer array: %w", err)
			}
			if len(got) != len(cfg.Layers) {
				return fmt.Errorf("meta.ffn_widths len = %d, checkpoint has %d layers", len(got), len(cfg.Layers))
			}
			for l, w := range got {
				want := cfg.Layers[l].IntermediateSize
				if want == 0 {
					want = cfg.IntermediateSize
				}
				if w != want {
					return fmt.Errorf("meta.ffn_widths[%d] = %d, checkpoint has %d", l, w, want)
				}
			}
		}
	}
	return nil
}

func checkpointSlidingWindow(cfg config.Llama) int {
	for _, lc := range cfg.Layers {
		if lc.SlidingWindow > 0 {
			return lc.SlidingWindow
		}
	}
	return 0
}

func validateNestedConfig(name string, raw json.RawMessage, cfg config.Llama) error {
	var obj orderedObject
	if err := json.Unmarshal(raw, &obj); err != nil {
		return fmt.Errorf("meta.%s: expected JSON object: %w", name, err)
	}
	for _, f := range obj {
		switch f.Key {
		case "vocab_size":
			if err := checkNestedMetaInt(name, f, cfg.VocabSize); err != nil {
				return err
			}
		case "hidden_size":
			if err := checkNestedMetaInt(name, f, cfg.HiddenSize); err != nil {
				return err
			}
		case "num_hidden_layers":
			if err := checkNestedMetaInt(name, f, cfg.NumHiddenLayers); err != nil {
				return err
			}
		}
	}
	return nil
}

func checkNestedMetaInt(parent string, f jsonField, want int) error {
	var got int
	if err := json.Unmarshal(f.Raw, &got); err != nil {
		return fmt.Errorf("meta.%s.%s: expected integer: %w", parent, f.Key, err)
	}
	if got != want {
		return fmt.Errorf("meta.%s.%s = %d, checkpoint has %d", parent, f.Key, got, want)
	}
	return nil
}

// checkDecodedTokenGuards refuses to pass through tokenizer-derived strings
// (argmax_token, continuation_text) unless the inputs bind them to expected
// token IDs and the forward pass reproduces those exact IDs.
func checkDecodedTokenGuards(
	meta orderedObject,
	hasExpectArgmax bool, expectArgmax int,
	hasExpectCont bool, expectCont []int,
	gotArgmax int,
	hasCont bool, gotCont []int,
) error {
	if raw, ok := meta.get("argmax_token"); ok {
		var tok string
		if err := json.Unmarshal(raw, &tok); err != nil {
			return fmt.Errorf("meta.argmax_token: expected string: %w", err)
		}
		if tok != "" && !hasExpectArgmax {
			return fmt.Errorf("meta.argmax_token is %q, but inputs file omits expect_argmax", tok)
		}
		if hasExpectArgmax && gotArgmax != expectArgmax {
			return fmt.Errorf("computed argmax %d != expect_argmax %d for meta.argmax_token %q", gotArgmax, expectArgmax, tok)
		}
	} else if hasExpectArgmax && gotArgmax != expectArgmax {
		return fmt.Errorf("computed argmax %d != expect_argmax %d", gotArgmax, expectArgmax)
	}

	if raw, ok := meta.get("continuation_text"); ok {
		var txt string
		if err := json.Unmarshal(raw, &txt); err != nil {
			return fmt.Errorf("meta.continuation_text: expected string: %w", err)
		}
		if txt != "" && !hasExpectCont {
			return fmt.Errorf("meta.continuation_text is %q, but inputs file omits expect_continuation_ids", txt)
		}
		if hasExpectCont {
			if !hasCont {
				return fmt.Errorf("expect_continuation_ids is set, but no greedy continuation was computed")
			}
			if !slices.Equal(gotCont, expectCont) {
				return fmt.Errorf("computed continuation_ids %v != expect_continuation_ids %v for meta.continuation_text %q",
					gotCont, expectCont, txt)
			}
		}
	} else if hasExpectCont {
		if !hasCont {
			return fmt.Errorf("expect_continuation_ids is set, but no greedy continuation was computed")
		}
		if !slices.Equal(gotCont, expectCont) {
			return fmt.Errorf("computed continuation_ids %v != expect_continuation_ids %v", gotCont, expectCont)
		}
	}
	return nil
}

func resolveDecodeIDsField(flagSet bool, flagVal string, inSet bool, inVal string) (string, error) {
	if flagSet {
		if flagVal == "" {
			return "", fmt.Errorf("-ids-field must be non-empty")
		}
		if inSet && inVal != flagVal {
			return "", fmt.Errorf("-ids-field %q disagrees with inputs ids_field %q", flagVal, inVal)
		}
		return flagVal, nil
	}
	if inSet {
		return inVal, nil
	}
	return defaultDecodeIDsField, nil
}

func resolveDecodeNNew(meta orderedObject, flagSet bool, flagVal int) (int, error) {
	raw, hasMetaNNew := meta.get("n_new")
	if !hasMetaNNew {
		return flagVal, nil
	}
	var metaNNew int
	if err := json.Unmarshal(raw, &metaNNew); err != nil {
		return 0, fmt.Errorf("meta.n_new: expected integer: %w", err)
	}
	if metaNNew < 0 {
		return 0, fmt.Errorf("meta.n_new must be non-negative, got %d", metaNNew)
	}
	if flagSet && flagVal != metaNNew {
		return 0, fmt.Errorf("-n-new %d disagrees with meta.n_new %d", flagVal, metaNNew)
	}
	return metaNNew, nil
}

func parseMetaIntSlice(meta orderedObject, key string) ([]int, error) {
	raw, ok := meta.get(key)
	if !ok {
		return nil, fmt.Errorf("meta missing required %q", key)
	}
	var ids []int
	if err := json.Unmarshal(raw, &ids); err != nil {
		return nil, fmt.Errorf("meta.%s: %w", key, err)
	}
	return ids, nil
}

func parseMetaEmbedInputs(meta orderedObject, seqLen int) ([][3]int, []forward.EmbedPatch, error) {
	var positions [][3]int
	if raw, ok := meta.get("positions"); ok {
		if err := json.Unmarshal(raw, &positions); err != nil {
			return nil, nil, fmt.Errorf("meta.positions: %w", err)
		}
		if len(positions) != seqLen {
			return nil, nil, fmt.Errorf("meta.positions length (%d) != prompt length (%d)", len(positions), seqLen)
		}
	}

	var patches []forward.EmbedPatch
	if raw, ok := meta.get("image_features"); ok {
		var feats [][]float64
		if err := json.Unmarshal(raw, &feats); err != nil {
			return nil, nil, fmt.Errorf("meta.image_features: %w", err)
		}
		startRaw, ok := meta.get("image_start")
		if !ok {
			return nil, nil, fmt.Errorf("meta.image_features requires meta.image_start")
		}
		var start int
		if err := json.Unmarshal(startRaw, &start); err != nil {
			return nil, nil, fmt.Errorf("meta.image_start: %w", err)
		}
		if nRaw, ok := meta.get("n_image_tokens"); ok {
			var nTok int
			if err := json.Unmarshal(nRaw, &nTok); err != nil {
				return nil, nil, fmt.Errorf("meta.n_image_tokens: %w", err)
			}
			if nTok != len(feats) {
				return nil, nil, fmt.Errorf("meta.n_image_tokens (%d) != len(meta.image_features) (%d)", nTok, len(feats))
			}
		}
		patches = append(patches, forward.EmbedPatch{Start: start, Vectors: feats})
	}
	return positions, patches, nil
}
