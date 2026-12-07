package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"strings"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/forward"
)

// runDecodeMulti handles multi-prompt decode inputs:
//   - "layouts": multi-image layout maps (interleaved/adjacent) with spans,
//     optional per-layout or top-level image_features, optional [3][seq]
//     position_ids, full [seq][vocab] logits, continuation_ids, and (for
//     bidirectional-vision models) second_causal_logits + max_abs_diff.
//   - "sections": named prompt sections (e.g. "text" and "image" for
//     qwen3vlmoe_tiny) with ids, optional [seq][3] positions, optional merged
//     features + deepstack layers, emitting flat [seq*vocab] logits.
func runDecodeMulti(
	model *forward.Model,
	meta orderedObject,
	in parsedDecodeInputs,
	nNew int,
	outPath string,
	progress forward.ProgressFunc,
	stderr io.Writer,
) error {
	if in.hasLayouts && in.hasSections {
		return fmt.Errorf("inputs cannot specify both layouts and sections")
	}
	cfg := model.Config()
	var emitted orderedObject
	if in.hasLayouts {
		layoutsOut, err := evalDecodeLayouts(model, cfg, meta, in.layouts, nNew, progress)
		if err != nil {
			return err
		}
		rawLayouts, err := json.Marshal(layoutsOut)
		if err != nil {
			return fmt.Errorf("marshal layouts: %w", err)
		}
		emitted = append(emitted, jsonField{Key: "layouts", Raw: rawLayouts})
	} else {
		secFields, err := evalDecodeSections(model, cfg, meta, in.sections, progress)
		if err != nil {
			return err
		}
		emitted = append(emitted, secFields...)
	}

	outObj, err := assembleDecodeOutput(meta, emitted, in.keyOrder)
	if err != nil {
		return err
	}
	if err := writeJSON(outPath, strings.HasSuffix(outPath, ".gz"), outObj); err != nil {
		return err
	}
	fmt.Fprintf(stderr, "wrote %s\n", outPath)
	return nil
}

func evalDecodeLayouts(
	model *forward.Model,
	cfg config.Llama,
	meta orderedObject,
	layouts orderedObject,
	nNew int,
	progress forward.ProgressFunc,
) (orderedObject, error) {
	var topFeats [][]float64
	if raw, ok := meta.get("image_features"); ok {
		if err := json.Unmarshal(raw, &topFeats); err != nil {
			return nil, fmt.Errorf("meta.image_features: %w", err)
		}
	}

	out := make(orderedObject, 0, len(layouts))
	for _, lf := range layouts {
		var lObj orderedObject
		if err := json.Unmarshal(lf.Raw, &lObj); err != nil {
			return nil, fmt.Errorf("layouts.%s: %w", lf.Key, err)
		}
		ids, err := parseMetaIntSlice(lObj, "input_ids")
		if err != nil {
			return nil, fmt.Errorf("layouts.%s: %w", lf.Key, err)
		}
		spansRaw, ok := lObj.get("spans")
		if !ok {
			return nil, fmt.Errorf("layouts.%s: missing spans", lf.Key)
		}
		var spans [][2]int
		if err := json.Unmarshal(spansRaw, &spans); err != nil {
			return nil, fmt.Errorf("layouts.%s.spans: %w", lf.Key, err)
		}

		featsPerImage := topFeats
		if raw, ok := lObj.get("image_features"); ok {
			var lfFeats [][]float64
			if err := json.Unmarshal(raw, &lfFeats); err != nil {
				return nil, fmt.Errorf("layouts.%s.image_features: %w", lf.Key, err)
			}
			featsPerImage = lfFeats
		}
		if len(featsPerImage) != len(spans) {
			return nil, fmt.Errorf("layouts.%s: len(image_features)=%d != len(spans)=%d", lf.Key, len(featsPerImage), len(spans))
		}

		patches := make([]forward.EmbedPatch, len(spans))
		for i, sp := range spans {
			vecs, err := reshapeFlatFeatures(featsPerImage[i], sp[1], cfg.HiddenSize)
			if err != nil {
				return nil, fmt.Errorf("layouts.%s.image_features[%d]: %w", lf.Key, i, err)
			}
			patches[i] = forward.EmbedPatch{
				Start:         sp[0],
				Vectors:       vecs,
				Bidirectional: cfg.BidirectionalVision,
			}
		}

		positions, err := parseLayoutPositions(lObj, len(ids))
		if err != nil {
			return nil, fmt.Errorf("layouts.%s: %w", lf.Key, err)
		}

		allLogits, err := model.AllLogitsWithEmbeds(ids, positions, patches, progress)
		if err != nil {
			return nil, fmt.Errorf("layouts.%s all_logits: %w", lf.Key, err)
		}
		_, cont, err := model.GreedyContinueWithEmbeds(ids, positions, patches, nNew, progress)
		if err != nil {
			return nil, fmt.Errorf("layouts.%s continuation: %w", lf.Key, err)
		}

		var secCausal [][]float64
		var secMaxDiff float64
		hasSecondCausal := cfg.BidirectionalVision && len(patches) >= 2
		if hasSecondCausal {
			badPatches := append([]forward.EmbedPatch(nil), patches...)
			badPatches[1].Bidirectional = false
			secCausal, err = model.AllLogitsWithEmbeds(ids, positions, badPatches, progress)
			if err != nil {
				return nil, fmt.Errorf("layouts.%s second_causal_logits: %w", lf.Key, err)
			}
			for pos := range allLogits {
				for v := range allLogits[pos] {
					if d := math.Abs(allLogits[pos][v] - secCausal[pos][v]); d > secMaxDiff {
						secMaxDiff = d
					}
				}
			}
		}

		var keyOrder []string
		if koRaw, ok := lObj.get("key_order"); ok {
			if err := json.Unmarshal(koRaw, &keyOrder); err != nil {
				return nil, fmt.Errorf("layouts.%s.key_order: %w", lf.Key, err)
			}
		}
		cleanMeta := make(orderedObject, 0, len(lObj))
		for _, f := range lObj {
			if f.Key != "key_order" {
				cleanMeta = append(cleanMeta, f)
			}
		}
		var lEmit orderedObject
		appendJSON := func(key string, val any) error {
			b, err := json.Marshal(val)
			if err != nil {
				return err
			}
			lEmit = append(lEmit, jsonField{Key: key, Raw: b})
			return nil
		}
		if err := appendJSON("logits", allLogits); err != nil {
			return nil, err
		}
		if hasSecondCausal {
			if err := appendJSON("second_causal_logits", secCausal); err != nil {
				return nil, err
			}
			if err := appendJSON("second_causal_max_abs_diff", secMaxDiff); err != nil {
				return nil, err
			}
		}
		if err := appendJSON("continuation_ids", cont); err != nil {
			return nil, err
		}

		lOut, err := assembleDecodeOutput(cleanMeta, lEmit, keyOrder)
		if err != nil {
			return nil, fmt.Errorf("layouts.%s: %w", lf.Key, err)
		}
		rawOut, err := json.Marshal(lOut)
		if err != nil {
			return nil, err
		}
		out = append(out, jsonField{Key: lf.Key, Raw: rawOut})
	}
	return out, nil
}

func evalDecodeSections(
	model *forward.Model,
	cfg config.Llama,
	meta orderedObject,
	sections orderedObject,
	progress forward.ProgressFunc,
) (orderedObject, error) {
	var imageToken int
	hasImageToken := false
	if raw, ok := meta.get("image_token"); ok {
		if err := json.Unmarshal(raw, &imageToken); err != nil {
			return nil, fmt.Errorf("meta.image_token: %w", err)
		}
		hasImageToken = true
	}

	out := make(orderedObject, 0, len(sections))
	for _, sf := range sections {
		var sObj orderedObject
		if err := json.Unmarshal(sf.Raw, &sObj); err != nil {
			return nil, fmt.Errorf("sections.%s: %w", sf.Key, err)
		}
		ids, err := parseMetaIntSlice(sObj, "ids")
		if err != nil {
			return nil, fmt.Errorf("sections.%s: %w", sf.Key, err)
		}
		positions, err := parseLayoutPositions(sObj, len(ids))
		if err != nil {
			return nil, fmt.Errorf("sections.%s: %w", sf.Key, err)
		}

		var patches []forward.EmbedPatch
		if mergedRaw, ok := sObj.get("merged"); ok {
			if !hasImageToken {
				return nil, fmt.Errorf("sections.%s: merged requires meta.image_token", sf.Key)
			}
			var flatMerged []float64
			if err := json.Unmarshal(mergedRaw, &flatMerged); err != nil {
				return nil, fmt.Errorf("sections.%s.merged: %w", sf.Key, err)
			}
			start, count, err := findSingleTokenSpan(ids, imageToken)
			if err != nil {
				return nil, fmt.Errorf("sections.%s: %w", sf.Key, err)
			}
			vecs, err := reshapeFlatFeatures(flatMerged, count, cfg.HiddenSize)
			if err != nil {
				return nil, fmt.Errorf("sections.%s.merged: %w", sf.Key, err)
			}
			var deepStack [][][]float64
			if dsRaw, ok := sObj.get("deepstack"); ok {
				var flatDS [][]float64
				if err := json.Unmarshal(dsRaw, &flatDS); err != nil {
					return nil, fmt.Errorf("sections.%s.deepstack: %w", sf.Key, err)
				}
				deepStack = make([][][]float64, len(flatDS))
				for l, flat := range flatDS {
					lVecs, err := reshapeFlatFeatures(flat, count, cfg.HiddenSize)
					if err != nil {
						return nil, fmt.Errorf("sections.%s.deepstack[%d]: %w", sf.Key, l, err)
					}
					deepStack[l] = lVecs
				}
			}
			patches = append(patches, forward.EmbedPatch{
				Start:         start,
				Vectors:       vecs,
				Bidirectional: cfg.BidirectionalVision,
				DeepStack:     deepStack,
			})
		}

		allLogits, err := model.AllLogitsWithEmbeds(ids, positions, patches, progress)
		if err != nil {
			return nil, fmt.Errorf("sections.%s all_logits: %w", sf.Key, err)
		}
		flatLogits := make([]float64, 0, len(allLogits)*cfg.VocabSize)
		for _, row := range allLogits {
			flatLogits = append(flatLogits, row...)
		}

		var keyOrder []string
		if koRaw, ok := sObj.get("key_order"); ok {
			if err := json.Unmarshal(koRaw, &keyOrder); err != nil {
				return nil, fmt.Errorf("sections.%s.key_order: %w", sf.Key, err)
			}
		}
		cleanMeta := make(orderedObject, 0, len(sObj))
		for _, f := range sObj {
			if f.Key != "key_order" {
				cleanMeta = append(cleanMeta, f)
			}
		}
		rawLogits, err := json.Marshal(flatLogits)
		if err != nil {
			return nil, err
		}
		sOut, err := assembleDecodeOutput(cleanMeta, orderedObject{{Key: "logits", Raw: rawLogits}}, keyOrder)
		if err != nil {
			return nil, fmt.Errorf("sections.%s: %w", sf.Key, err)
		}
		rawOut, err := json.Marshal(sOut)
		if err != nil {
			return nil, err
		}
		out = append(out, jsonField{Key: sf.Key, Raw: rawOut})
	}
	return out, nil
}

func parseLayoutPositions(obj orderedObject, seqLen int) ([][3]int, error) {
	if raw, ok := obj.get("positions"); ok && !bytes.Equal(bytes.TrimSpace(raw), []byte("null")) {
		var pos [][3]int
		if err := json.Unmarshal(raw, &pos); err != nil {
			return nil, fmt.Errorf("positions: %w", err)
		}
		if len(pos) != seqLen {
			return nil, fmt.Errorf("positions length (%d) != sequence length (%d)", len(pos), seqLen)
		}
		return pos, nil
	}
	if raw, ok := obj.get("position_ids"); ok && !bytes.Equal(bytes.TrimSpace(raw), []byte("null")) {
		var streams [][]int
		if err := json.Unmarshal(raw, &streams); err != nil {
			return nil, fmt.Errorf("position_ids: %w", err)
		}
		if len(streams) != 3 {
			return nil, fmt.Errorf("position_ids must have 3 streams, got %d", len(streams))
		}
		for s := range 3 {
			if len(streams[s]) != seqLen {
				return nil, fmt.Errorf("position_ids[%d] length (%d) != sequence length (%d)", s, len(streams[s]), seqLen)
			}
		}
		pos := make([][3]int, seqLen)
		for i := range seqLen {
			pos[i] = [3]int{streams[0][i], streams[1][i], streams[2][i]}
		}
		return pos, nil
	}
	return nil, nil
}

func reshapeFlatFeatures(flat []float64, nTok, hiddenSize int) ([][]float64, error) {
	want := nTok * hiddenSize
	if len(flat) != want {
		return nil, fmt.Errorf("length %d != %d * %d (%d)", len(flat), nTok, hiddenSize, want)
	}
	vecs := make([][]float64, nTok)
	for i := range nTok {
		vecs[i] = flat[i*hiddenSize : (i+1)*hiddenSize]
	}
	return vecs, nil
}

func findSingleTokenSpan(ids []int, tok int) (start, count int, err error) {
	start = -1
	for i, id := range ids {
		if id == tok {
			if start == -1 {
				start = i
			} else if i != start+count {
				return 0, 0, fmt.Errorf("non-contiguous token %d span in ids", tok)
			}
			count++
		}
	}
	if start == -1 {
		return 0, 0, fmt.Errorf("token %d not found in ids", tok)
	}
	return start, count, nil
}
