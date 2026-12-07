package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/townsendmerino/refforward/forward"
)

const (
	defaultDecodeEmit     = "argmax=argmax,last_logits=last_logits,n_new=n_new,continuation_ids=continuation_ids"
	defaultDecodeIDsField = "prompt_ids"
	defaultDecodeTopK     = 32
)

// decodeFullGolden is the schema of the optional companion *_full.json file.
type decodeFullGolden struct {
	Argmax int       `json:"argmax"`
	Logits []float64 `json:"logits"`
}

type parsedDecodeInputs struct {
	meta            orderedObject
	idsField        string
	hasIDsField     bool
	sampleIDs       []int
	hasSampleIDs    bool
	expectArgmax    int
	hasExpectArgmax bool
	expectCont      []int
	hasExpectCont   bool
	layouts         orderedObject
	hasLayouts      bool
	sections        orderedObject
	hasSections     bool
	keyOrder        []string
}

func parseDecodeInputs(raw []byte) (parsedDecodeInputs, error) {
	var top orderedObject
	if err := json.Unmarshal(raw, &top); err != nil {
		return parsedDecodeInputs{}, err
	}
	var out parsedDecodeInputs
	out.idsField = defaultDecodeIDsField

	var hasMeta bool
	for _, f := range top {
		switch f.Key {
		case "meta":
			if bytes.Equal(bytes.TrimSpace(f.Raw), []byte("null")) {
				return parsedDecodeInputs{}, fmt.Errorf("meta must be a JSON object, got null")
			}
			var meta orderedObject
			if err := json.Unmarshal(f.Raw, &meta); err != nil {
				return parsedDecodeInputs{}, fmt.Errorf("meta: %w", err)
			}
			out.meta = meta
			hasMeta = true
		case "ids_field":
			var s string
			if err := json.Unmarshal(f.Raw, &s); err != nil {
				return parsedDecodeInputs{}, fmt.Errorf("ids_field: %w", err)
			}
			if s == "" {
				return parsedDecodeInputs{}, fmt.Errorf("ids_field must be non-empty")
			}
			out.idsField = s
			out.hasIDsField = true
		case "sample_ids":
			if bytes.Equal(bytes.TrimSpace(f.Raw), []byte("null")) {
				return parsedDecodeInputs{}, fmt.Errorf("sample_ids must be an integer array, got null")
			}
			var ids []int
			if err := json.Unmarshal(f.Raw, &ids); err != nil {
				return parsedDecodeInputs{}, fmt.Errorf("sample_ids: %w", err)
			}
			out.sampleIDs = ids
			out.hasSampleIDs = true
		case "expect_argmax":
			if bytes.Equal(bytes.TrimSpace(f.Raw), []byte("null")) {
				return parsedDecodeInputs{}, fmt.Errorf("expect_argmax must be an integer, got null")
			}
			var v int
			if err := json.Unmarshal(f.Raw, &v); err != nil {
				return parsedDecodeInputs{}, fmt.Errorf("expect_argmax: %w", err)
			}
			out.expectArgmax = v
			out.hasExpectArgmax = true
		case "expect_continuation_ids":
			if bytes.Equal(bytes.TrimSpace(f.Raw), []byte("null")) {
				return parsedDecodeInputs{}, fmt.Errorf("expect_continuation_ids must be an integer array, got null")
			}
			var ids []int
			if err := json.Unmarshal(f.Raw, &ids); err != nil {
				return parsedDecodeInputs{}, fmt.Errorf("expect_continuation_ids: %w", err)
			}
			out.expectCont = ids
			out.hasExpectCont = true
		case "layouts":
			if bytes.Equal(bytes.TrimSpace(f.Raw), []byte("null")) {
				return parsedDecodeInputs{}, fmt.Errorf("layouts must be a JSON object, got null")
			}
			var l orderedObject
			if err := json.Unmarshal(f.Raw, &l); err != nil {
				return parsedDecodeInputs{}, fmt.Errorf("layouts: %w", err)
			}
			out.layouts = l
			out.hasLayouts = true
		case "sections":
			if bytes.Equal(bytes.TrimSpace(f.Raw), []byte("null")) {
				return parsedDecodeInputs{}, fmt.Errorf("sections must be a JSON object, got null")
			}
			var s orderedObject
			if err := json.Unmarshal(f.Raw, &s); err != nil {
				return parsedDecodeInputs{}, fmt.Errorf("sections: %w", err)
			}
			out.sections = s
			out.hasSections = true
		case "key_order":
			if bytes.Equal(bytes.TrimSpace(f.Raw), []byte("null")) {
				return parsedDecodeInputs{}, fmt.Errorf("key_order must be a string array, got null")
			}
			var order []string
			if err := json.Unmarshal(f.Raw, &order); err != nil {
				return parsedDecodeInputs{}, fmt.Errorf("key_order: %w", err)
			}
			out.keyOrder = order
		default:
			return parsedDecodeInputs{}, fmt.Errorf("unknown top-level key %q in inputs file", f.Key)
		}
	}
	if !hasMeta {
		return parsedDecodeInputs{}, fmt.Errorf("missing required top-level key %q", "meta")
	}
	return out, nil
}

// runDecode is `refforward decode`: it runs a causal decoder checkpoint on the
// prompt described by an inputs JSON file, preserves passthrough metadata and
// exact key ordering, verifies any tokenizer-derived passthrough strings
// against the computed token IDs, and writes the golden (plus an optional
// full-logits companion file).
func runDecode(args []string, stderr io.Writer) (err error) {
	fs := flag.NewFlagSet("refforward decode", flag.ContinueOnError)
	fs.SetOutput(stderr)
	ckpt := fs.String("ckpt", "", "decoder checkpoint directory containing config.json and safetensors")
	inPath := fs.String("inputs", "", "inputs JSON: {meta, ids_field?, sample_ids?, expect_argmax?, expect_continuation_ids?, key_order?}")
	outPath := fs.String("out", "", "output golden JSON path (.gz compresses)")
	emitFlag := fs.String("emit", defaultDecodeEmit, "comma-separated name=quantity fields to compute")
	idsFieldFlag := fs.String("ids-field", "", "prompt token IDs key inside meta (overrides inputs ids_field; default prompt_ids)")
	nNewFlag := fs.Int("n-new", 0, "number of greedy continuation tokens to generate")
	topKFlag := fs.Int("top-k", defaultDecodeTopK, "number of top logits to emit for top_k")
	fullOutPath := fs.String("full-out", "", "optional companion full-logits JSON path (.gz compresses)")
	note := fs.String("note", "", "optional note override stored in the golden")
	verbose := fs.Bool("v", false, "print per-layer progress to stderr")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *ckpt == "" || *inPath == "" || *outPath == "" {
		return fmt.Errorf("-ckpt, -inputs and -out are required")
	}
	if *nNewFlag < 0 {
		return fmt.Errorf("-n-new must be non-negative, got %d", *nNewFlag)
	}
	if *topKFlag <= 0 {
		return fmt.Errorf("-top-k must be positive, got %d", *topKFlag)
	}

	var idsFieldSet, nNewSet bool
	fs.Visit(func(f *flag.Flag) {
		switch f.Name {
		case "ids-field":
			idsFieldSet = true
		case "n-new":
			nNewSet = true
		}
	})

	specs, err := parseDecodeEmitSpec(*emitFlag)
	if err != nil {
		return err
	}

	raw, err := os.ReadFile(*inPath)
	if err != nil {
		return fmt.Errorf("read inputs: %w", err)
	}
	in, err := parseDecodeInputs(raw)
	if err != nil {
		return fmt.Errorf("parse inputs %s: %w", *inPath, err)
	}

	meta := append(orderedObject(nil), in.meta...)
	if *note != "" {
		nb, err := json.Marshal(*note)
		if err != nil {
			return fmt.Errorf("marshal note: %w", err)
		}
		meta.set("note", nb)
	}

	if in.hasLayouts || in.hasSections {
		model, err := forward.Load(*ckpt)
		if err != nil {
			return fmt.Errorf("load checkpoint: %w", err)
		}
		defer func() {
			if cerr := model.Close(); cerr != nil && err == nil {
				err = fmt.Errorf("close checkpoint: %w", cerr)
			}
		}()
		if err := validateDecodeMeta(meta, model.Config()); err != nil {
			return fmt.Errorf("meta validation: %w", err)
		}
		progress := func(p forward.Progress) {
			if p.Kind == forward.ProgressLayer && *verbose {
				fmt.Fprintf(stderr, "  step %d of %d  layer %d/%d  %.2fs\n",
					p.Step, p.TotalSteps, p.Layer, p.TotalLayers, p.Elapsed.Seconds())
			}
		}
		return runDecodeMulti(model, meta, in, *nNewFlag, *outPath, progress, stderr)
	}

	idsField, err := resolveDecodeIDsField(idsFieldSet, *idsFieldFlag, in.hasIDsField, in.idsField)
	if err != nil {
		return err
	}

	promptIDs, err := parseMetaIntSlice(in.meta, idsField)
	if err != nil {
		return err
	}
	if len(promptIDs) == 0 {
		return fmt.Errorf("meta.%s is empty", idsField)
	}

	for _, sp := range specs {
		if meta.has(sp.Name) {
			return fmt.Errorf("emitted field %q collides with meta field", sp.Name)
		}
	}

	nNew, err := resolveDecodeNNew(meta, nNewSet, *nNewFlag)
	if err != nil {
		return err
	}

	var needCont, needSample, needScalarCos, needAllLogits, needPLEInputs, needCausalOnly bool
	for _, sp := range specs {
		switch sp.Quantity {
		case dqtyContinuationIDs:
			needCont = true
		case dqtySample:
			needSample = true
		case dqtyScalarPositionLogitsCosin:
			needScalarCos = true
		case dqtyAllArgmax, dqtyAllLogits:
			needAllLogits = true
		case dqtyPLEInputs:
			needPLEInputs = true
		case dqtyCausalOnlyArgmax, dqtyCausalOnlyLastLogits:
			needCausalOnly = true
		}
	}
	if needSample && !in.hasSampleIDs {
		return fmt.Errorf("-emit requests sample, but inputs file omits sample_ids")
	}
	if in.hasExpectCont && !needCont {
		needCont = true
		if !nNewSet && !meta.has("n_new") {
			nNew = len(in.expectCont)
		}
	}

	model, err := forward.Load(*ckpt)
	if err != nil {
		return fmt.Errorf("load checkpoint: %w", err)
	}
	defer func() {
		if cerr := model.Close(); cerr != nil && err == nil {
			err = fmt.Errorf("close checkpoint: %w", cerr)
		}
	}()

	if err := validateDecodeMeta(meta, model.Config()); err != nil {
		return fmt.Errorf("meta validation: %w", err)
	}

	positions, patches, err := parseMetaEmbedInputs(meta, len(promptIDs), model.Config())
	if err != nil {
		return err
	}
	positions, patches, err = resolveDecodeVisionInputs(*ckpt, model.Config(), meta, promptIDs, positions, patches)
	if err != nil {
		return err
	}
	if needScalarCos && positions == nil {
		return fmt.Errorf("-emit requests scalar_position_logits_cosine, but meta omits positions")
	}
	if needAllLogits && (positions != nil || len(patches) > 0) {
		return fmt.Errorf("-emit all_argmax/all_logits is not supported with meta.positions or meta.image_features")
	}

	progress := func(p forward.Progress) {
		switch p.Kind {
		case forward.ProgressLayer:
			if *verbose {
				fmt.Fprintf(stderr, "  step %d of %d  layer %d/%d  %.2fs\n",
					p.Step, p.TotalSteps, p.Layer, p.TotalLayers, p.Elapsed.Seconds())
			}
		case forward.ProgressStep:
			fmt.Fprintf(stderr, "step %d of %d  seq=%d  %.2fs\n",
				p.Step, p.TotalSteps, p.SeqLen, p.Elapsed.Seconds())
		}
	}

	var (
		lastLogits []float64
		allLogits  [][]float64
		allArgmax  []int
		pleInputs  [][]float64
		cont       []int
	)
	if needAllLogits {
		allLogits, err = model.AllLogits(promptIDs)
		if err != nil {
			return fmt.Errorf("forward all-logits: %w", err)
		}
		allArgmax = make([]int, len(allLogits))
		for pos := range allLogits {
			allArgmax[pos] = forward.Argmax(allLogits[pos])
		}
		lastLogits = allLogits[len(allLogits)-1]
	}
	if needCont {
		lastLogits, cont, err = model.GreedyContinueWithEmbeds(promptIDs, positions, patches, nNew, progress)
	} else if !needAllLogits {
		lastLogits, err = model.LastLogitsWithEmbeds(promptIDs, positions, patches, progress)
	}
	if err != nil {
		return fmt.Errorf("forward: %w", err)
	}
	if needPLEInputs {
		pleInputs, err = model.PLEInputs(promptIDs)
		if err != nil {
			return fmt.Errorf("ple_inputs: %w", err)
		}
	}

	var scalarCos float64
	if needScalarCos {
		plainLogits, err := model.LastLogitsWithEmbeds(promptIDs, nil, patches, progress)
		if err != nil {
			return fmt.Errorf("scalar-position forward: %w", err)
		}
		scalarCos = cosineSimNoFMA(lastLogits, plainLogits)
	}

	var (
		causalOnlyLogits []float64
		causalOnlyArgmax int
	)
	if needCausalOnly {
		causalPatches := make([]forward.EmbedPatch, len(patches))
		for i, p := range patches {
			p.Bidirectional = false
			causalPatches[i] = p
		}
		causalOnlyLogits, err = model.LastLogitsWithEmbeds(promptIDs, positions, causalPatches, progress)
		if err != nil {
			return fmt.Errorf("causal-only forward: %w", err)
		}
		causalOnlyArgmax = forward.Argmax(causalOnlyLogits)
	}

	argmax := forward.Argmax(lastLogits)
	if err := checkDecodedTokenGuards(
		meta,
		in.hasExpectArgmax, in.expectArgmax,
		in.hasExpectCont, in.expectCont,
		argmax,
		needCont, cont,
	); err != nil {
		return err
	}

	emitted := make(orderedObject, 0, len(specs))
	for _, sp := range specs {
		var val any
		switch sp.Quantity {
		case dqtyArgmax:
			val = argmax
		case dqtyVocabSize:
			val = len(lastLogits)
		case dqtyLastLogits:
			val = lastLogits
		case dqtyNNew:
			val = nNew
		case dqtyContinuationIDs:
			val = cont
		case dqtyStats:
			val = computeDecodeStats(lastLogits)
		case dqtyTopK:
			val, err = computeTopK(lastLogits, *topKFlag)
		case dqtySample:
			val, err = computeSample(lastLogits, in.sampleIDs)
		case dqtyScalarPositionLogitsCosin:
			val = scalarCos
		case dqtyAllArgmax:
			val = allArgmax
		case dqtyAllLogits:
			val = allLogits
		case dqtyPLEInputs:
			val = pleInputs
		case dqtyCausalOnlyArgmax:
			val = causalOnlyArgmax
		case dqtyCausalOnlyLastLogits:
			val = causalOnlyLogits
		}
		if err != nil {
			return fmt.Errorf("compute %s=%s: %w", sp.Name, sp.Quantity, err)
		}
		rawVal, err := json.Marshal(val)
		if err != nil {
			return fmt.Errorf("marshal %s: %w", sp.Name, err)
		}
		emitted = append(emitted, jsonField{Key: sp.Name, Raw: rawVal})
	}

	outObj, err := assembleDecodeOutput(meta, emitted, in.keyOrder)
	if err != nil {
		return err
	}

	if err := writeJSON(*outPath, strings.HasSuffix(*outPath, ".gz"), outObj); err != nil {
		return err
	}
	if *fullOutPath != "" {
		full := decodeFullGolden{
			Argmax: argmax,
			Logits: lastLogits,
		}
		if err := writeJSON(*fullOutPath, strings.HasSuffix(*fullOutPath, ".gz"), full); err != nil {
			return err
		}
		fmt.Fprintf(stderr, "wrote %s and %s  argmax=%d\n", *outPath, *fullOutPath, argmax)
		return nil
	}
	if needCont {
		fmt.Fprintf(stderr, "wrote %s  argmax=%d  continuation=%v\n", *outPath, argmax, cont)
	} else {
		fmt.Fprintf(stderr, "wrote %s  argmax=%d\n", *outPath, argmax)
	}
	return nil
}
