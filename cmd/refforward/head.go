package main

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/townsendmerino/refforward/forward"
	"github.com/townsendmerino/refforward/heads"
	"github.com/townsendmerino/refforward/safetensors"
)

const defaultHeadTopK = 8

type parsedHeadInputs struct {
	meta         orderedObject
	itemsField   string
	items        []orderedObject
	arrayOutput  bool
	keyOrder     []string
	itemKeyOrder []string
}

func readHeadInputs(path string) (parsedHeadInputs, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return parsedHeadInputs{}, fmt.Errorf("read inputs: %w", err)
	}
	if strings.HasSuffix(path, ".gz") {
		gz, err := gzip.NewReader(bytes.NewReader(raw))
		if err != nil {
			return parsedHeadInputs{}, fmt.Errorf("gzip reader %s: %w", path, err)
		}
		raw, err = io.ReadAll(gz)
		_ = gz.Close()
		if err != nil {
			return parsedHeadInputs{}, fmt.Errorf("gunzip %s: %w", path, err)
		}
	}
	return parseHeadInputs(raw)
}

func parseHeadInputs(raw []byte) (parsedHeadInputs, error) {
	var top orderedObject
	if err := json.Unmarshal(raw, &top); err != nil {
		return parsedHeadInputs{}, err
	}
	var out parsedHeadInputs
	var hasMeta, hasItems bool
	for _, f := range top {
		switch f.Key {
		case "meta":
			if bytes.Equal(bytes.TrimSpace(f.Raw), []byte("null")) {
				return parsedHeadInputs{}, fmt.Errorf("meta must be a JSON object, got null")
			}
			var meta orderedObject
			if err := json.Unmarshal(f.Raw, &meta); err != nil {
				return parsedHeadInputs{}, fmt.Errorf("meta: %w", err)
			}
			out.meta = meta
			hasMeta = true
		case "items", "cases", "traces":
			if hasItems {
				return parsedHeadInputs{}, fmt.Errorf("duplicate item array key %q (already have %q)", f.Key, out.itemsField)
			}
			if bytes.Equal(bytes.TrimSpace(f.Raw), []byte("null")) {
				return parsedHeadInputs{}, fmt.Errorf("%s must be an array, got null", f.Key)
			}
			var items []orderedObject
			if err := json.Unmarshal(f.Raw, &items); err != nil {
				return parsedHeadInputs{}, fmt.Errorf("%s: %w", f.Key, err)
			}
			out.itemsField = f.Key
			out.items = items
			hasItems = true
		case "array_output":
			if err := json.Unmarshal(f.Raw, &out.arrayOutput); err != nil {
				return parsedHeadInputs{}, fmt.Errorf("array_output: %w", err)
			}
		case "key_order":
			if bytes.Equal(bytes.TrimSpace(f.Raw), []byte("null")) {
				return parsedHeadInputs{}, fmt.Errorf("key_order must be a string array, got null")
			}
			var order []string
			if err := json.Unmarshal(f.Raw, &order); err != nil {
				return parsedHeadInputs{}, fmt.Errorf("key_order: %w", err)
			}
			out.keyOrder = order
		case "item_key_order":
			if bytes.Equal(bytes.TrimSpace(f.Raw), []byte("null")) {
				return parsedHeadInputs{}, fmt.Errorf("item_key_order must be a string array, got null")
			}
			var order []string
			if err := json.Unmarshal(f.Raw, &order); err != nil {
				return parsedHeadInputs{}, fmt.Errorf("item_key_order: %w", err)
			}
			out.itemKeyOrder = order
		default:
			return parsedHeadInputs{}, fmt.Errorf("unknown top-level key %q in inputs file", f.Key)
		}
	}
	if !hasMeta {
		return parsedHeadInputs{}, fmt.Errorf("missing required top-level key %q", "meta")
	}
	if !hasItems {
		return parsedHeadInputs{}, fmt.Errorf("missing required item array key (items, cases, or traces)")
	}
	if len(out.items) == 0 {
		return parsedHeadInputs{}, fmt.Errorf("%s array is empty", out.itemsField)
	}
	if out.arrayOutput && (len(out.meta) > 0 || len(out.keyOrder) > 0) {
		return parsedHeadInputs{}, fmt.Errorf("array_output=true requires empty meta and no key_order")
	}
	return out, nil
}

// runHead is `refforward head`: it runs an auxiliary head or speculative block
// drafter (clef, jev, dflash, dspark) on an inputs JSON file (plus optional
// backbone/adapter/ref-in tensors), validates metadata against the checkpoint
// config, preserves passthrough fields and exact key ordering, and writes the
// golden JSON (plus optional companion safetensors or binary f32 directory).
func runHead(args []string, stderr io.Writer) error {
	fs := flag.NewFlagSet("refforward head", flag.ContinueOnError)
	fs.SetOutput(stderr)
	ckpt := fs.String("ckpt", "", "head or drafter checkpoint directory")
	kindFlag := fs.String("kind", "", "head kind (clef, jev, dflash, dspark; auto-detected from -ckpt when omitted)")
	backbone := fs.String("backbone", "", "optional backbone/target checkpoint directory (clef/jev backbone or dflash target)")
	adapter := fs.String("adapter", "", "optional PEFT LoRA adapter directory override for jev")
	noAdapter := fs.Bool("no-adapter", false, "disable automatic loading of jev adapter_subfolder when -backbone is set")
	inPath := fs.String("inputs", "", "inputs JSON (.json or .json.gz): {meta, items|cases|traces, key_order?, item_key_order?, array_output?}")
	refIn := fs.String("ref-in", "", "optional input tensors: .safetensors (dflash/dspark/jev) or directory with *.hidden.f32/*.rows.f32 (clef)")
	outPath := fs.String("out", "", "output golden JSON path (.gz compresses)")
	refOut := fs.String("ref-out", "", "optional companion output: .safetensors (dflash/dspark) or directory for *.hidden.f32/*.rows.f32 (clef)")
	emitFlag := fs.String("emit", "", "comma-separated name=quantity fields to compute per item (defaults per head kind)")
	topKFlag := fs.Int("top-k", defaultHeadTopK, "number of top logits to emit for draft_logits_topk / markov_topk")
	note := fs.String("note", "", "optional note override stored in meta")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *ckpt == "" || *inPath == "" || *outPath == "" {
		return fmt.Errorf("-ckpt, -inputs and -out are required")
	}
	if *topKFlag <= 0 {
		return fmt.Errorf("-top-k must be positive, got %d", *topKFlag)
	}
	if *adapter != "" && *backbone == "" {
		return fmt.Errorf("-adapter requires -backbone")
	}
	if *adapter != "" && *noAdapter {
		return fmt.Errorf("-adapter and -no-adapter cannot both be set")
	}

	var emitSet bool
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "emit" {
			emitSet = true
		}
	})

	var kind headKind
	if *kindFlag != "" {
		kind = headKind(*kindFlag)
		if !validHeadKinds[kind] {
			return fmt.Errorf("unknown -kind %q (want clef, jev, dflash, or dspark)", *kindFlag)
		}
	} else {
		var err error
		kind, err = detectHeadKind(*ckpt)
		if err != nil {
			return err
		}
	}

	if *adapter != "" && kind != hkindJEV {
		return fmt.Errorf("-adapter is only supported for -kind jev, not %q", kind)
	}

	emitStr := *emitFlag
	if !emitSet {
		emitStr = defaultHeadEmit(kind)
	}
	specs, err := parseHeadEmitSpec(emitStr, kind)
	if err != nil {
		return err
	}

	in, err := readHeadInputs(*inPath)
	if err != nil {
		return fmt.Errorf("parse inputs %s: %w", *inPath, err)
	}

	meta := append(orderedObject(nil), in.meta...)
	if *note != "" {
		if in.arrayOutput {
			return fmt.Errorf("-note cannot be used with array_output=true")
		}
		nb, err := json.Marshal(*note)
		if err != nil {
			return fmt.Errorf("marshal note: %w", err)
		}
		meta.set("note", nb)
	}

	opts := headRunOptions{
		ckpt:      *ckpt,
		backbone:  *backbone,
		adapter:   *adapter,
		noAdapter: *noAdapter,
		refIn:     *refIn,
		outPath:   *outPath,
		refOut:    *refOut,
		topK:      *topKFlag,
		specs:     specs,
		meta:      meta,
		in:        in,
		stderr:    stderr,
	}

	switch kind {
	case hkindClef:
		return runHeadClef(opts)
	case hkindJEV:
		return runHeadJEV(opts)
	case hkindDFlash:
		return runHeadDFlash(opts)
	case hkindDSpark:
		return runHeadDSpark(opts)
	default:
		return fmt.Errorf("unsupported head kind %q", kind)
	}
}

type headRunOptions struct {
	ckpt      string
	backbone  string
	adapter   string
	noAdapter bool
	refIn     string
	outPath   string
	refOut    string
	topK      int
	specs     []headEmitSpec
	meta      orderedObject
	in        parsedHeadInputs
	stderr    io.Writer
}

func writeHeadOutput(opts headRunOptions, outItems []orderedObject) error {
	gz := strings.HasSuffix(opts.outPath, ".gz")
	if opts.in.arrayOutput {
		if err := writeJSON(opts.outPath, gz, outItems); err != nil {
			return err
		}
		fmt.Fprintf(opts.stderr, "wrote %s (%d items)\n", opts.outPath, len(outItems))
		return nil
	}
	rawItems, err := json.Marshal(outItems)
	if err != nil {
		return fmt.Errorf("marshal %s: %w", opts.in.itemsField, err)
	}
	emitted := orderedObject{{Key: opts.in.itemsField, Raw: rawItems}}
	outObj, err := assembleDecodeOutput(opts.meta, emitted, opts.in.keyOrder)
	if err != nil {
		return err
	}
	if err := writeJSON(opts.outPath, gz, outObj); err != nil {
		return err
	}
	fmt.Fprintf(opts.stderr, "wrote %s (%d %s)\n", opts.outPath, len(outItems), opts.in.itemsField)
	return nil
}

// splitItemPrivateFields separates passthrough fields from private inputs-only
// keys on an item/case/trace object.
func splitItemPrivateFields(item orderedObject, privateKeys map[string]bool) (pass orderedObject, priv map[string]json.RawMessage) {
	pass = make(orderedObject, 0, len(item))
	priv = make(map[string]json.RawMessage)
	for _, f := range item {
		if privateKeys[f.Key] {
			priv[f.Key] = f.Raw
			continue
		}
		pass = append(pass, f)
	}
	return pass, priv
}

func resolveItemKeyOrder(priv map[string]json.RawMessage, defaultOrder []string) ([]string, error) {
	raw, ok := priv["key_order"]
	if !ok {
		return defaultOrder, nil
	}
	var order []string
	if err := json.Unmarshal(raw, &order); err != nil {
		return nil, fmt.Errorf("item key_order: %w", err)
	}
	return order, nil
}

// --- Clef -------------------------------------------------------------------

var clefPrivateKeys = map[string]bool{
	"key_order":    true,
	"hidden":       true,
	"lm_head_rows": true,
}

type clefInputQuestion struct {
	ID           string   `json:"id"`
	Type         int      `json:"type"`
	OptionIDs    []string `json:"option_ids"`
	QuestionSpan [2]int   `json:"question_span"`
	OptionSpans  [][2]int `json:"option_spans"`
}

func runHeadClef(opts headRunOptions) (err error) {
	if opts.backbone != "" && opts.refOut != "" {
		return fmt.Errorf("-ref-out is not supported with -backbone for clef")
	}
	head, err := heads.LoadClefHead(opts.ckpt)
	if err != nil {
		return fmt.Errorf("load clef head: %w", err)
	}
	defer func() {
		if cerr := head.Close(); cerr != nil && err == nil {
			err = fmt.Errorf("close clef head: %w", cerr)
		}
	}()

	if err := validateClefMeta(opts.meta, head.Config()); err != nil {
		return fmt.Errorf("meta validation: %w", err)
	}

	var bb *forward.Model
	if opts.backbone != "" {
		bb, err = forward.Load(opts.backbone)
		if err != nil {
			return fmt.Errorf("load backbone %s: %w", opts.backbone, err)
		}
		defer func() {
			if cerr := bb.Close(); cerr != nil && err == nil {
				err = fmt.Errorf("close backbone: %w", cerr)
			}
		}()
		if bb.Config().HiddenSize != head.Config().HiddenSize {
			return fmt.Errorf("backbone hidden_size (%d) != clef head hidden_size (%d)",
				bb.Config().HiddenSize, head.Config().HiddenSize)
		}
	}

	H := head.Config().HiddenSize
	outItems := make([]orderedObject, 0, len(opts.in.items))
	for i, rawItem := range opts.in.items {
		pass, priv := splitItemPrivateFields(rawItem, clefPrivateKeys)
		if err := rejectStaleComputedItemFields(pass, hkindClef, false); err != nil {
			return fmt.Errorf("item %d: %w", i, err)
		}
		itemOrder, err := resolveItemKeyOrder(priv, opts.in.itemKeyOrder)
		if err != nil {
			return fmt.Errorf("item %d: %w", i, err)
		}

		var inputIDs []int
		if r, ok := pass.get("input_ids"); ok {
			if err := json.Unmarshal(r, &inputIDs); err != nil {
				return fmt.Errorf("item %d input_ids: %w", i, err)
			}
		} else if r, ok := pass.get("ids"); ok {
			if err := json.Unmarshal(r, &inputIDs); err != nil {
				return fmt.Errorf("item %d ids: %w", i, err)
			}
		} else {
			return fmt.Errorf("item %d missing input_ids or ids", i)
		}

		qRaw, ok := pass.get("questions")
		if !ok {
			return fmt.Errorf("item %d missing questions", i)
		}
		var rawQs []clefInputQuestion
		if err := json.Unmarshal(qRaw, &rawQs); err != nil {
			return fmt.Errorf("item %d questions: %w", i, err)
		}
		qs := make([]heads.ClefQuestion, len(rawQs))
		for qi, q := range rawQs {
			qs[qi] = heads.ClefQuestion{
				Type:         q.Type,
				QuestionSpan: q.QuestionSpan,
				OptionSpans:  q.OptionSpans,
			}
		}

		var (
			hidden [][]float64
			lmRow  func(int) ([]float64, error)
		)
		if bb != nil {
			hidden, err = bb.AllHidden(inputIDs)
			if err != nil {
				return fmt.Errorf("item %d backbone AllHidden: %w", i, err)
			}
			lmRow = bb.LMHeadRow
		} else {
			hidden, lmRow, err = resolveClefPrecomputedInputs(pass, priv, opts.refIn, opts.refOut, len(inputIDs), H, i)
			if err != nil {
				return err
			}
		}

		logits, probs, err := head.Forward(hidden, inputIDs, qs, lmRow)
		if err != nil {
			return fmt.Errorf("item %d clef Forward: %w", i, err)
		}

		emitted := make(orderedObject, 0, len(opts.specs))
		for _, sp := range opts.specs {
			if pass.has(sp.Name) {
				return fmt.Errorf("item %d emitted field %q collides with passthrough field", i, sp.Name)
			}
			var val any
			switch sp.Quantity {
			case hqtyLogits:
				val = logits
			case hqtyProbs:
				val = probs
			case hqtyNTokens:
				val = len(inputIDs)
			}
			b, err := json.Marshal(val)
			if err != nil {
				return fmt.Errorf("item %d marshal %s: %w", i, sp.Name, err)
			}
			emitted = append(emitted, jsonField{Key: sp.Name, Raw: b})
		}

		assembled, err := assembleDecodeOutput(pass, emitted, itemOrder)
		if err != nil {
			return fmt.Errorf("item %d: %w", i, err)
		}
		outItems = append(outItems, assembled)
	}
	return writeHeadOutput(opts, outItems)
}

func resolveClefPrecomputedInputs(
	pass orderedObject,
	priv map[string]json.RawMessage,
	refInDir, refOutDir string,
	seqLen, hiddenSize, idx int,
) ([][]float64, func(int) ([]float64, error), error) {
	var hidden [][]float64
	var tag string
	if r, ok := pass.get("tag"); ok {
		if err := json.Unmarshal(r, &tag); err != nil {
			return nil, nil, fmt.Errorf("item %d tag: %w", idx, err)
		}
	}

	if r, ok := priv["hidden"]; ok {
		if err := json.Unmarshal(r, &hidden); err != nil {
			return nil, nil, fmt.Errorf("item %d hidden: %w", idx, err)
		}
	} else if refInDir != "" && tag != "" {
		var err error
		hidden, err = readF32MatrixFile(filepath.Join(refInDir, tag+".hidden.f32"), seqLen, hiddenSize)
		if err != nil {
			return nil, nil, fmt.Errorf("item %d read %s.hidden.f32: %w", idx, tag, err)
		}
	} else {
		return nil, nil, fmt.Errorf("item %d requires -backbone, inline hidden, or -ref-in directory with <tag>.hidden.f32", idx)
	}

	rowMap := make(map[int][]float64)
	var rowMatrix [][]float64
	if r, ok := priv["lm_head_rows"]; ok {
		var rawMap map[string][]float64
		if err := json.Unmarshal(r, &rawMap); err != nil {
			return nil, nil, fmt.Errorf("item %d lm_head_rows: %w", idx, err)
		}
		for k, v := range rawMap {
			id, err := strconv.Atoi(k)
			if err != nil {
				return nil, nil, fmt.Errorf("item %d lm_head_rows key %q: %w", idx, k, err)
			}
			rowMap[id] = v
		}
	} else if refInDir != "" && tag != "" {
		rtRaw, ok := pass.get("row_tokens")
		if !ok {
			return nil, nil, fmt.Errorf("item %d missing row_tokens for %s.rows.f32", idx, tag)
		}
		var rowTokens []int
		if err := json.Unmarshal(rtRaw, &rowTokens); err != nil {
			return nil, nil, fmt.Errorf("item %d row_tokens: %w", idx, err)
		}
		var err error
		rowMatrix, err = readF32MatrixFile(filepath.Join(refInDir, tag+".rows.f32"), len(rowTokens), hiddenSize)
		if err != nil {
			return nil, nil, fmt.Errorf("item %d read %s.rows.f32: %w", idx, tag, err)
		}
		for j, tok := range rowTokens {
			rowMap[tok] = rowMatrix[j]
		}
	} else {
		return nil, nil, fmt.Errorf("item %d requires -backbone, inline lm_head_rows, or -ref-in directory with <tag>.rows.f32", idx)
	}

	if refOutDir != "" {
		if tag == "" {
			return nil, nil, fmt.Errorf("item %d requires tag when -ref-out is set", idx)
		}
		if err := writeF32MatrixFile(filepath.Join(refOutDir, tag+".hidden.f32"), hidden); err != nil {
			return nil, nil, fmt.Errorf("item %d write %s.hidden.f32: %w", idx, tag, err)
		}
		if rowMatrix != nil {
			if err := writeF32MatrixFile(filepath.Join(refOutDir, tag+".rows.f32"), rowMatrix); err != nil {
				return nil, nil, fmt.Errorf("item %d write %s.rows.f32: %w", idx, tag, err)
			}
		} else if rtRaw, ok := pass.get("row_tokens"); ok {
			var rowTokens []int
			if err := json.Unmarshal(rtRaw, &rowTokens); err != nil {
				return nil, nil, fmt.Errorf("item %d row_tokens: %w", idx, err)
			}
			mat := make([][]float64, len(rowTokens))
			for j, tok := range rowTokens {
				vec, ok := rowMap[tok]
				if !ok {
					return nil, nil, fmt.Errorf("item %d missing lm_head_rows entry for token %d", idx, tok)
				}
				mat[j] = vec
			}
			if err := writeF32MatrixFile(filepath.Join(refOutDir, tag+".rows.f32"), mat); err != nil {
				return nil, nil, fmt.Errorf("item %d write %s.rows.f32: %w", idx, tag, err)
			}
		}
	}

	lmRow := func(tok int) ([]float64, error) {
		r, ok := rowMap[tok]
		if !ok {
			return nil, fmt.Errorf("token %d missing from precomputed lm_head rows", tok)
		}
		return r, nil
	}
	return hidden, lmRow, nil
}

// --- JEV --------------------------------------------------------------------

var jevPrivateKeys = map[string]bool{
	"key_order": true,
	"hidden":    true,
}

func runHeadJEV(opts headRunOptions) (err error) {
	if opts.refOut != "" {
		return fmt.Errorf("-ref-out is not supported for jev")
	}
	head, err := heads.LoadJEVHead(opts.ckpt)
	if err != nil {
		return fmt.Errorf("load jev head: %w", err)
	}
	defer func() {
		if cerr := head.Close(); cerr != nil && err == nil {
			err = fmt.Errorf("close jev head: %w", cerr)
		}
	}()

	if err := validateJEVMeta(opts.meta, head.Config()); err != nil {
		return fmt.Errorf("meta validation: %w", err)
	}

	var (
		bb      *forward.Model
		adapter *heads.LoRAAdapter
	)
	if opts.backbone != "" {
		bb, err = forward.Load(opts.backbone)
		if err != nil {
			return fmt.Errorf("load backbone %s: %w", opts.backbone, err)
		}
		defer func() {
			if cerr := bb.Close(); cerr != nil && err == nil {
				err = fmt.Errorf("close backbone: %w", cerr)
			}
		}()
		if bb.Config().HiddenSize != head.Config().HiddenSize {
			return fmt.Errorf("backbone hidden_size (%d) != jev head hidden_size (%d)",
				bb.Config().HiddenSize, head.Config().HiddenSize)
		}

		adapterDir := opts.adapter
		if adapterDir == "" && !opts.noAdapter && head.Config().WeightsMode == "unmerged" && head.Config().AdapterSubfolder != "" {
			adapterDir = filepath.Join(opts.ckpt, head.Config().AdapterSubfolder)
		}
		if adapterDir != "" {
			adapter, err = heads.LoadLoRAAdapter(adapterDir)
			if err != nil {
				return fmt.Errorf("load lora adapter %s: %w", adapterDir, err)
			}
			defer func() {
				if cerr := adapter.Close(); cerr != nil && err == nil {
					err = fmt.Errorf("close lora adapter: %w", cerr)
				}
			}()
			srcMods := adapter.Modules()
			fwdMods := make([]forward.LoRAModule, len(srcMods))
			for i, sm := range srcMods {
				fwdMods[i] = forward.LoRAModule{
					Name:  sm.Name,
					Scale: sm.Scale,
					A:     sm.A,
					B:     sm.B,
				}
			}
			if err := bb.ApplyLoRA(fwdMods); err != nil {
				return fmt.Errorf("apply lora adapter %s: %w", adapterDir, err)
			}
		}
	}

	var refStore *safetensors.Store
	if opts.refIn != "" {
		refStore, err = safetensors.OpenFile(opts.refIn)
		if err != nil {
			return fmt.Errorf("open -ref-in %s: %w", opts.refIn, err)
		}
		defer func() {
			if cerr := refStore.Close(); cerr != nil && err == nil {
				err = fmt.Errorf("close -ref-in: %w", cerr)
			}
		}()
	}

	needLogits := false
	for _, sp := range opts.specs {
		if sp.Quantity == hqtyLogits {
			needLogits = true
		}
	}

	outItems := make([]orderedObject, 0, len(opts.in.items))
	for i, rawItem := range opts.in.items {
		pass, priv := splitItemPrivateFields(rawItem, jevPrivateKeys)
		itemOrder, err := resolveItemKeyOrder(priv, opts.in.itemKeyOrder)
		if err != nil {
			return fmt.Errorf("case %d: %w", i, err)
		}

		kindRaw, ok := pass.get("kind")
		if !ok {
			return fmt.Errorf("case %d missing kind", i)
		}
		var kind string
		if err := json.Unmarshal(kindRaw, &kind); err != nil {
			return fmt.Errorf("case %d kind: %w", i, err)
		}

		var (
			logits []float64
			probs  []float64
			temp   float64
		)
		hasHiddenSource := bb != nil || priv["hidden"] != nil || refStore != nil
		if err := rejectStaleComputedItemFields(pass, hkindJEV, !needLogits && !hasHiddenSource); err != nil {
			return fmt.Errorf("case %d: %w", i, err)
		}
		if needLogits || hasHiddenSource {
			nOpts, err := parseJEVOptionCount(pass, i)
			if err != nil {
				return err
			}
			var h []float64
			switch {
			case bb != nil:
				ids, err := parseJEVTokenIDs(pass, i)
				if err != nil {
					return err
				}
				allH, err := bb.AllHidden(ids)
				if err != nil {
					return fmt.Errorf("case %d backbone AllHidden: %w", i, err)
				}
				h = allH[len(allH)-1]
			case priv["hidden"] != nil:
				if err := json.Unmarshal(priv["hidden"], &h); err != nil {
					return fmt.Errorf("case %d hidden: %w", i, err)
				}
			case refStore != nil:
				ts, err := refStore.Read(fmt.Sprintf("case_%d", i))
				if err != nil {
					return fmt.Errorf("case %d read case_%d from -ref-in: %w", i, i, err)
				}
				h = ts.Data
			default:
				return fmt.Errorf("case %d requires -backbone, inline hidden, or -ref-in to compute logits", i)
			}
			logits, probs, temp, err = head.Forward(h, kind, nOpts)
			if err != nil {
				return fmt.Errorf("case %d jev Forward: %w", i, err)
			}
		} else {
			lRaw, ok := pass.get("logits")
			if !ok {
				return fmt.Errorf("case %d missing logits for calibration-only mode", i)
			}
			if err := json.Unmarshal(lRaw, &logits); err != nil {
				return fmt.Errorf("case %d logits: %w", i, err)
			}
			probs, temp, err = head.Calibrate(logits, kind)
			if err != nil {
				return fmt.Errorf("case %d jev Calibrate: %w", i, err)
			}
		}

		emitted := make(orderedObject, 0, len(opts.specs))
		for _, sp := range opts.specs {
			if pass.has(sp.Name) {
				return fmt.Errorf("case %d emitted field %q collides with passthrough field", i, sp.Name)
			}
			var val any
			switch sp.Quantity {
			case hqtyLogits:
				val = logits
			case hqtyTemperature:
				val = temp
			case hqtyProbs:
				val = probs
			}
			b, err := json.Marshal(val)
			if err != nil {
				return fmt.Errorf("case %d marshal %s: %w", i, sp.Name, err)
			}
			emitted = append(emitted, jsonField{Key: sp.Name, Raw: b})
		}

		assembled, err := assembleDecodeOutput(pass, emitted, itemOrder)
		if err != nil {
			return fmt.Errorf("case %d: %w", i, err)
		}
		outItems = append(outItems, assembled)
	}
	return writeHeadOutput(opts, outItems)
}

func parseJEVOptionCount(pass orderedObject, idx int) (int, error) {
	for _, key := range []string{"options", "labels"} {
		if r, ok := pass.get(key); ok {
			var opts []string
			if err := json.Unmarshal(r, &opts); err != nil {
				return 0, fmt.Errorf("case %d %s: %w", idx, key, err)
			}
			return len(opts), nil
		}
	}
	return 0, fmt.Errorf("case %d missing options or labels", idx)
}

func parseJEVTokenIDs(pass orderedObject, idx int) ([]int, error) {
	for _, key := range []string{"ids", "input_ids", "token_ids"} {
		if r, ok := pass.get(key); ok {
			var ids []int
			if err := json.Unmarshal(r, &ids); err != nil {
				return nil, fmt.Errorf("case %d %s: %w", idx, key, err)
			}
			if len(ids) == 0 {
				return nil, fmt.Errorf("case %d %s is empty", idx, key)
			}
			return ids, nil
		}
	}
	return nil, fmt.Errorf("case %d missing ids, input_ids, or token_ids", idx)
}

// --- DFlash & DSpark --------------------------------------------------------

var blockDraftPrivateKeys = map[string]bool{
	"key_order":          true,
	"expect_drafted_ids": true,
	"ctx_offset":         true,
	"fused_context":      true,
	"block_in":           true,
	"taps":               true,
}

func resolveFusedContext(
	name string,
	priv map[string]json.RawMessage,
	refStore *safetensors.Store,
	numTaps int,
	fuse func([][][]float64) ([][]float64, error),
) ([][]float64, bool, error) {
	if r, ok := priv["taps"]; ok {
		var taps [][][]float64
		if err := json.Unmarshal(r, &taps); err != nil {
			return nil, false, fmt.Errorf("trace %q taps: %w", name, err)
		}
		fc, err := fuse(taps)
		return fc, err == nil, err
	}
	if r, ok := priv["fused_context"]; ok {
		var fc [][]float64
		if err := json.Unmarshal(r, &fc); err != nil {
			return nil, false, fmt.Errorf("trace %q fused_context: %w", name, err)
		}
		return fc, false, nil
	}
	if refStore != nil {
		if refStore.Has(name + "/fused_context") {
			fc, err := readSafetensorsMatrix2D(refStore, name+"/fused_context")
			return fc, false, err
		}
		if numTaps > 0 && refStore.Has(name+"/taps.0") {
			taps := make([][][]float64, numTaps)
			for k := range numTaps {
				m, err := readSafetensorsMatrix2D(refStore, fmt.Sprintf("%s/taps.%d", name, k))
				if err != nil {
					return nil, false, fmt.Errorf("trace %q tap %d: %w", name, k, err)
				}
				taps[k] = m
			}
			fc, err := fuse(taps)
			return fc, err == nil, err
		}
	}
	return nil, false, fmt.Errorf("trace %q missing fused_context or taps (provide inline or via -ref-in)", name)
}

func buildBlockDraftTensorStats(fusedCtx [][]float64, fusedComputed bool, blockIn [][]float64, blockInComputed bool, layerOuts [][][]float64, trunkOut [][]float64) (orderedObject, error) {
	out := make(orderedObject, 0, len(layerOuts)+3)
	add := func(key string, mat [][]float64) error {
		b, err := json.Marshal(computeHeadTensorStats(mat))
		if err != nil {
			return fmt.Errorf("marshal tensor stats %q: %w", key, err)
		}
		out = append(out, jsonField{Key: key, Raw: b})
		return nil
	}
	if fusedComputed {
		if err := add("fused_context", fusedCtx); err != nil {
			return nil, err
		}
	}
	if blockInComputed {
		if err := add("block_in", blockIn); err != nil {
			return nil, err
		}
	}
	for i, lo := range layerOuts {
		if err := add(fmt.Sprintf("layer_out.%d", i), lo); err != nil {
			return nil, err
		}
	}
	if err := add("trunk_out", trunkOut); err != nil {
		return nil, err
	}
	return out, nil
}

func parseTraceHeader(pass orderedObject, priv map[string]json.RawMessage, idx int) (name string, ctxOffset int, hasExpect bool, expect []int, err error) {
	r, ok := pass.get("name")
	if !ok {
		return "", 0, false, nil, fmt.Errorf("trace %d missing name", idx)
	}
	if err := json.Unmarshal(r, &name); err != nil || name == "" {
		return "", 0, false, nil, fmt.Errorf("trace %d invalid name: %w", idx, err)
	}
	if cr, ok := priv["ctx_offset"]; ok {
		if err := json.Unmarshal(cr, &ctxOffset); err != nil {
			return "", 0, false, nil, fmt.Errorf("trace %q ctx_offset: %w", name, err)
		}
	}
	if er, ok := priv["expect_drafted_ids"]; ok {
		if err := json.Unmarshal(er, &expect); err != nil {
			return "", 0, false, nil, fmt.Errorf("trace %q expect_drafted_ids: %w", name, err)
		}
		hasExpect = true
	}
	return name, ctxOffset, hasExpect, expect, nil
}

func runHeadDFlash(opts headRunOptions) (err error) {
	m, err := heads.LoadDFlash(opts.ckpt)
	if err != nil {
		return fmt.Errorf("load dflash: %w", err)
	}
	defer func() {
		if cerr := m.Close(); cerr != nil && err == nil {
			err = fmt.Errorf("close dflash: %w", cerr)
		}
	}()

	if err := validateBlockDraftMeta(opts.meta, m.Config()); err != nil {
		return fmt.Errorf("meta validation: %w", err)
	}

	var refStore *safetensors.Store
	if opts.refIn != "" {
		refStore, err = safetensors.OpenFile(opts.refIn)
		if err != nil {
			return fmt.Errorf("open -ref-in %s: %w", opts.refIn, err)
		}
		defer func() {
			if cerr := refStore.Close(); cerr != nil && err == nil {
				err = fmt.Errorf("close -ref-in: %w", cerr)
			}
		}()
	}

	var (
		targetStore *safetensors.Store
		lmHeadView  safetensors.View
		hasLMHead   bool
		embedView   safetensors.View
		hasEmbed    bool
	)
	if opts.backbone != "" {
		targetStore, err = openSafetensorsPath(opts.backbone)
		if err != nil {
			return fmt.Errorf("open target -backbone %s: %w", opts.backbone, err)
		}
		defer func() {
			if cerr := targetStore.Close(); cerr != nil && err == nil {
				err = fmt.Errorf("close target -backbone: %w", cerr)
			}
		}()
		for _, k := range []string{"lm_head.weight", "model.embed_tokens.weight", "embed_tokens.weight"} {
			if v, verr := targetStore.View(k); verr == nil {
				lmHeadView = v
				hasLMHead = true
				break
			}
		}
		for _, k := range []string{"model.embed_tokens.weight", "embed_tokens.weight"} {
			if v, verr := targetStore.View(k); verr == nil {
				embedView = v
				hasEmbed = true
				break
			}
		}
	}

	needLogits := false
	for _, sp := range opts.specs {
		switch sp.Quantity {
		case hqtyDraftedIDs, hqtyDraftLogitsTopK, hqtyDraftLogitsPos0First64:
			needLogits = true
		}
	}
	if needLogits && !hasLMHead {
		return fmt.Errorf("-emit requests draft logits/ids, which requires -backbone containing lm_head.weight")
	}

	outItems := make([]orderedObject, 0, len(opts.in.items))
	var refTensors []safetensorsF32Tensor

	for i, rawItem := range opts.in.items {
		pass, priv := splitItemPrivateFields(rawItem, blockDraftPrivateKeys)
		if err := rejectStaleComputedItemFields(pass, hkindDFlash, false); err != nil {
			return fmt.Errorf("trace %d: %w", i, err)
		}
		itemOrder, err := resolveItemKeyOrder(priv, opts.in.itemKeyOrder)
		if err != nil {
			return fmt.Errorf("trace %d: %w", i, err)
		}
		if err := validateBlockDraftTraceMeta(pass, m.Config(), false); err != nil {
			return fmt.Errorf("trace %d validation: %w", i, err)
		}
		name, ctxOffset, hasExpect, expectIDs, err := parseTraceHeader(pass, priv, i)
		if err != nil {
			return err
		}

		fusedCtx, fusedComputed, err := resolveFusedContext(name, priv, refStore, len(m.Config().TargetLayerIDs), m.FuseContext)
		if err != nil {
			return err
		}

		var (
			blockIn         [][]float64
			blockInComputed bool
		)
		switch {
		case priv["block_in"] != nil:
			if err := json.Unmarshal(priv["block_in"], &blockIn); err != nil {
				return fmt.Errorf("trace %q block_in: %w", name, err)
			}
		case refStore != nil && refStore.Has(name+"/block_in"):
			blockIn, err = readSafetensorsMatrix2D(refStore, name+"/block_in")
			if err != nil {
				return fmt.Errorf("trace %q read block_in: %w", name, err)
			}
		case hasEmbed && pass.has("block_ids"):
			var blockIDs []int
			br, _ := pass.get("block_ids")
			if err := json.Unmarshal(br, &blockIDs); err != nil {
				return fmt.Errorf("trace %q block_ids: %w", name, err)
			}
			blockIn, err = decodeEmbedRows(embedView, blockIDs, m.Config().HiddenSize)
			if err != nil {
				return fmt.Errorf("trace %q embed block_ids: %w", name, err)
			}
			blockInComputed = true
		default:
			return fmt.Errorf("trace %q missing block_in (provide inline, via -ref-in, or via -backbone with block_ids)", name)
		}

		layerOuts, trunkOut, err := m.ForwardTrunk(fusedCtx, blockIn, ctxOffset)
		if err != nil {
			return fmt.Errorf("trace %q ForwardTrunk: %w", name, err)
		}

		var (
			draftLogits [][]float64
			draftedIDs  []int
			hasDrafted  bool
		)
		if needLogits {
			draftLogits, err = m.ProjectDraftLogits(trunkOut, lmHeadView)
			if err != nil {
				return fmt.Errorf("trace %q ProjectDraftLogits: %w", name, err)
			}
			draftedIDs = make([]int, len(draftLogits))
			for p, row := range draftLogits {
				draftedIDs[p] = heads.Argmax(row)
			}
			hasDrafted = true
		}
		if err := checkDraftedTokenGuard(pass, hasExpect, expectIDs, hasDrafted, draftedIDs); err != nil {
			return fmt.Errorf("trace %q: %w", name, err)
		}

		emitted := make(orderedObject, 0, len(opts.specs))
		for _, sp := range opts.specs {
			if pass.has(sp.Name) {
				return fmt.Errorf("trace %q emitted field %q collides with passthrough field", name, sp.Name)
			}
			var val any
			switch sp.Quantity {
			case hqtyTensors:
				val, err = buildBlockDraftTensorStats(fusedCtx, fusedComputed, blockIn, blockInComputed, layerOuts, trunkOut)
			case hqtyDraftedIDs:
				val = draftedIDs
			case hqtyDraftLogitsTopK:
				topk := make([][]idValuePair, len(draftLogits))
				for p, row := range draftLogits {
					topk[p], err = computeTopK(row, opts.topK)
					if err != nil {
						break
					}
				}
				val = topk
			case hqtyDraftLogitsPos0First64:
				n := min(64, len(draftLogits[0]))
				val = draftLogits[0][:n]
			}
			if err != nil {
				return fmt.Errorf("trace %q compute %s=%s: %w", name, sp.Name, sp.Quantity, err)
			}
			b, err := json.Marshal(val)
			if err != nil {
				return fmt.Errorf("trace %q marshal %s: %w", name, sp.Name, err)
			}
			emitted = append(emitted, jsonField{Key: sp.Name, Raw: b})
		}

		assembled, err := assembleDecodeOutput(pass, emitted, itemOrder)
		if err != nil {
			return fmt.Errorf("trace %q: %w", name, err)
		}
		outItems = append(outItems, assembled)

		if opts.refOut != "" {
			add2D := func(key string, mat [][]float64) {
				sh, data := flatten2DF32(mat)
				refTensors = append(refTensors, safetensorsF32Tensor{Name: name + "/" + key, Shape: sh, Data: data})
			}
			if fusedComputed {
				add2D("fused_context", fusedCtx)
			}
			if blockInComputed {
				add2D("block_in", blockIn)
			}
			for li, lo := range layerOuts {
				add2D(fmt.Sprintf("layer_out.%d", li), lo)
			}
			add2D("trunk_out", trunkOut)
		}
	}

	if opts.refOut != "" {
		if err := writeSafetensorsF32(opts.refOut, map[string]string{"format": "pt"}, refTensors); err != nil {
			return err
		}
	}
	return writeHeadOutput(opts, outItems)
}

func runHeadDSpark(opts headRunOptions) (err error) {
	m, err := heads.LoadDSpark(opts.ckpt)
	if err != nil {
		return fmt.Errorf("load dspark: %w", err)
	}
	defer func() {
		if cerr := m.Close(); cerr != nil && err == nil {
			err = fmt.Errorf("close dspark: %w", cerr)
		}
	}()

	if err := validateBlockDraftMeta(opts.meta, m.Config().BlockDraftConfig); err != nil {
		return fmt.Errorf("meta validation: %w", err)
	}

	var refStore *safetensors.Store
	if opts.refIn != "" {
		refStore, err = safetensors.OpenFile(opts.refIn)
		if err != nil {
			return fmt.Errorf("open -ref-in %s: %w", opts.refIn, err)
		}
		defer func() {
			if cerr := refStore.Close(); cerr != nil && err == nil {
				err = fmt.Errorf("close -ref-in: %w", cerr)
			}
		}()
	}

	needBase, needMarkov, needConf := false, false, false
	for _, sp := range opts.specs {
		switch sp.Quantity {
		case hqtyBaseLogitsPos0First64:
			needBase = true
		case hqtyDraftedIDs, hqtyMarkovTopK:
			needBase, needMarkov = true, true
		case hqtyConfidenceLogits:
			needBase, needMarkov, needConf = true, true, true
		}
	}
	if opts.refOut != "" {
		needBase, needMarkov = true, true
	}

	outItems := make([]orderedObject, 0, len(opts.in.items))
	var refTensors []safetensorsF32Tensor

	for i, rawItem := range opts.in.items {
		pass, priv := splitItemPrivateFields(rawItem, blockDraftPrivateKeys)
		if err := rejectStaleComputedItemFields(pass, hkindDSpark, false); err != nil {
			return fmt.Errorf("trace %d: %w", i, err)
		}
		itemOrder, err := resolveItemKeyOrder(priv, opts.in.itemKeyOrder)
		if err != nil {
			return fmt.Errorf("trace %d: %w", i, err)
		}
		if err := validateBlockDraftTraceMeta(pass, m.Config().BlockDraftConfig, true); err != nil {
			return fmt.Errorf("trace %d validation: %w", i, err)
		}
		name, ctxOffset, hasExpect, expectIDs, err := parseTraceHeader(pass, priv, i)
		if err != nil {
			return err
		}

		fusedCtx, fusedComputed, err := resolveFusedContext(name, priv, refStore, len(m.Config().TargetLayerIDs), m.FuseContext)
		if err != nil {
			return err
		}

		var blockIDs []int
		if br, ok := pass.get("block_ids"); ok {
			if err := json.Unmarshal(br, &blockIDs); err != nil {
				return fmt.Errorf("trace %q block_ids: %w", name, err)
			}
		}

		var (
			blockIn         [][]float64
			blockInComputed bool
		)
		switch {
		case len(blockIDs) > 0:
			blockIn, err = m.EmbedBlock(blockIDs)
			if err != nil {
				return fmt.Errorf("trace %q EmbedBlock: %w", name, err)
			}
			blockInComputed = true
		case priv["block_in"] != nil:
			if err := json.Unmarshal(priv["block_in"], &blockIn); err != nil {
				return fmt.Errorf("trace %q block_in: %w", name, err)
			}
		case refStore != nil && refStore.Has(name+"/block_in"):
			blockIn, err = readSafetensorsMatrix2D(refStore, name+"/block_in")
			if err != nil {
				return fmt.Errorf("trace %q read block_in: %w", name, err)
			}
		default:
			return fmt.Errorf("trace %q missing block_ids or block_in", name)
		}

		layerOuts, trunkOut, err := m.ForwardTrunk(fusedCtx, blockIn, ctxOffset)
		if err != nil {
			return fmt.Errorf("trace %q ForwardTrunk: %w", name, err)
		}

		var (
			baseLogits [][]float64
			sampled    []int
			corrected  [][]float64
			conf       []float64
		)
		if needBase {
			baseLogits, err = m.BaseLogits(trunkOut)
			if err != nil {
				return fmt.Errorf("trace %q BaseLogits: %w", name, err)
			}
		}
		if needMarkov {
			if len(blockIDs) == 0 {
				return fmt.Errorf("trace %q missing block_ids for Markov sampling", name)
			}
			sampled, corrected, err = m.SampleBlockGreedy(baseLogits, blockIDs[0])
			if err != nil {
				return fmt.Errorf("trace %q SampleBlockGreedy: %w", name, err)
			}
		}
		if err := checkDraftedTokenGuard(pass, hasExpect, expectIDs, needMarkov, sampled); err != nil {
			return fmt.Errorf("trace %q: %w", name, err)
		}
		if needConf {
			prev := make([]int, len(sampled))
			prev[0] = blockIDs[0]
			copy(prev[1:], sampled[:len(sampled)-1])
			conf, err = m.Confidence(trunkOut, prev)
			if err != nil {
				return fmt.Errorf("trace %q Confidence: %w", name, err)
			}
		}

		emitted := make(orderedObject, 0, len(opts.specs))
		for _, sp := range opts.specs {
			if pass.has(sp.Name) {
				return fmt.Errorf("trace %q emitted field %q collides with passthrough field", name, sp.Name)
			}
			var val any
			switch sp.Quantity {
			case hqtyTensors:
				val, err = buildBlockDraftTensorStats(fusedCtx, fusedComputed, blockIn, blockInComputed, layerOuts, trunkOut)
			case hqtyDraftedIDs:
				val = sampled
			case hqtyConfidenceLogits:
				val = conf
			case hqtyMarkovTopK:
				topk := make([][]idValuePair, len(corrected))
				for p, row := range corrected {
					topk[p], err = computeTopK(row, opts.topK)
					if err != nil {
						break
					}
				}
				val = topk
			case hqtyBaseLogitsPos0First64:
				n := min(64, len(baseLogits[0]))
				val = baseLogits[0][:n]
			}
			if err != nil {
				return fmt.Errorf("trace %q compute %s=%s: %w", name, sp.Name, sp.Quantity, err)
			}
			b, err := json.Marshal(val)
			if err != nil {
				return fmt.Errorf("trace %q marshal %s: %w", name, sp.Name, err)
			}
			emitted = append(emitted, jsonField{Key: sp.Name, Raw: b})
		}

		assembled, err := assembleDecodeOutput(pass, emitted, itemOrder)
		if err != nil {
			return fmt.Errorf("trace %q: %w", name, err)
		}
		outItems = append(outItems, assembled)

		if opts.refOut != "" {
			add2D := func(key string, mat [][]float64) {
				sh, data := flatten2DF32(mat)
				refTensors = append(refTensors, safetensorsF32Tensor{Name: name + "/" + key, Shape: sh, Data: data})
			}
			if fusedComputed {
				add2D("fused_context", fusedCtx)
			}
			if blockInComputed {
				add2D("block_in", blockIn)
			}
			for li, lo := range layerOuts {
				add2D(fmt.Sprintf("layer_out.%d", li), lo)
			}
			add2D("trunk_out", trunkOut)
			sh1, data1 := slice1DF32(corrected[0])
			refTensors = append(refTensors, safetensorsF32Tensor{Name: name + "/markov_logits_pos0", Shape: sh1, Data: data1})
		}
	}

	if opts.refOut != "" {
		if err := writeSafetensorsF32(opts.refOut, map[string]string{"format": "pt"}, refTensors); err != nil {
			return err
		}
	}
	return writeHeadOutput(opts, outItems)
}

func openSafetensorsPath(path string) (*safetensors.Store, error) {
	st, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if st.IsDir() {
		return safetensors.OpenDir(path)
	}
	return safetensors.OpenFile(path)
}

func decodeEmbedRows(embedView safetensors.View, tokenIDs []int, hiddenSize int) ([][]float64, error) {
	if len(embedView.Shape) != 2 || embedView.Shape[1] != hiddenSize {
		return nil, fmt.Errorf("embed_tokens shape %v, want [vocab, %d]", embedView.Shape, hiddenSize)
	}
	vocab := embedView.Shape[0]
	out := make([][]float64, len(tokenIDs))
	for i, id := range tokenIDs {
		if id < 0 || id >= vocab {
			return nil, fmt.Errorf("token id %d at pos %d out of range [0, %d)", id, i, vocab)
		}
		row := make([]float64, hiddenSize)
		if err := embedView.DecodeFloat64(row, id*hiddenSize); err != nil {
			return nil, err
		}
		out[i] = row
	}
	return out, nil
}
