package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/forward"
)

// defaultEncodeEmit is the default -emit specification, matching v0.4.0's
// MiniLM output fields.
const defaultEncodeEmit = "L=len,hidden=hidden,embedding=pooled"

// EncodeInputs is the legacy (v0.4.0, no-meta) input file of `refforward encode`:
// the cases to run, with the token ids each one feeds the model. refforward has
// no tokenizer, so the ids are part of the input, produced once by the model's
// own tokenizer and committed by the consumer.
type EncodeInputs struct {
	Model string `json:"model"`
	Cases []struct {
		Text     string `json:"text"`
		InputIDs []int  `json:"input_ids"`
	} `json:"cases"`
}

// EncodeGolden is the legacy (v0.4.0, no-meta) output of `refforward encode`:
// the encoder's shape, then per case its last hidden state (flattened row-major,
// L x hidden) and its pooled sentence embedding, pooled and normalised as the
// checkpoint's sentence-transformers modules declare.
type EncodeGolden struct {
	Model        string       `json:"model"`
	Note         string       `json:"note"`
	Hidden       int          `json:"hidden"`
	Layers       int          `json:"layers"`
	Heads        int          `json:"heads"`
	Intermediate int          `json:"intermediate"`
	MaxPos       int          `json:"max_pos"`
	TypeVocab    int          `json:"type_vocab"`
	LNEps        float64      `json:"ln_eps"`
	Cases        []EncodeCase `json:"cases"`
}

// EncodeCase is one case of an EncodeGolden.
type EncodeCase struct {
	Text      string    `json:"text"`
	InputIDs  []int     `json:"input_ids"`
	L         int       `json:"L"`
	Hidden    []float64 `json:"hidden"`
	Embedding []float64 `json:"embedding"`
}

type parsedEncodeInputs struct {
	hasMeta     bool
	meta        orderedObject
	model       string // legacy no-meta mode only
	idsField    string
	hasIDsField bool
	cases       []orderedObject
}

func parseEncodeInputs(raw []byte) (parsedEncodeInputs, error) {
	var top orderedObject
	if err := json.Unmarshal(raw, &top); err != nil {
		return parsedEncodeInputs{}, err
	}
	var out parsedEncodeInputs
	out.idsField = "input_ids"

	_, out.hasMeta = top.get("meta")
	for _, f := range top {
		switch f.Key {
		case "meta":
			if bytes.Equal(bytes.TrimSpace(f.Raw), []byte("null")) {
				return parsedEncodeInputs{}, fmt.Errorf("meta must be a JSON object, got null")
			}
			var meta orderedObject
			if err := json.Unmarshal(f.Raw, &meta); err != nil {
				return parsedEncodeInputs{}, fmt.Errorf("meta: %w", err)
			}
			if meta.has("cases") {
				return parsedEncodeInputs{}, fmt.Errorf("meta must not contain reserved key %q", "cases")
			}
			out.meta = meta
		case "model":
			if out.hasMeta {
				return parsedEncodeInputs{}, fmt.Errorf("top-level %q is not allowed when %q is present (put it inside meta)", "model", "meta")
			}
			if err := json.Unmarshal(f.Raw, &out.model); err != nil {
				return parsedEncodeInputs{}, fmt.Errorf("model: %w", err)
			}
		case "ids_field":
			var s string
			if err := json.Unmarshal(f.Raw, &s); err != nil {
				return parsedEncodeInputs{}, fmt.Errorf("ids_field: %w", err)
			}
			if s == "" {
				return parsedEncodeInputs{}, fmt.Errorf("ids_field must be non-empty")
			}
			out.idsField = s
			out.hasIDsField = true
		case "cases":
			var cases []orderedObject
			if err := json.Unmarshal(f.Raw, &cases); err != nil {
				return parsedEncodeInputs{}, fmt.Errorf("cases: %w", err)
			}
			out.cases = cases
		default:
			return parsedEncodeInputs{}, fmt.Errorf("unknown top-level key %q in inputs file", f.Key)
		}
	}
	if len(out.cases) == 0 {
		return parsedEncodeInputs{}, fmt.Errorf("no cases")
	}
	return out, nil
}

// runEncode is `refforward encode`: it runs an encoder checkpoint on every case
// of an inputs file and writes a golden JSON (or .json.gz) file.
func runEncode(args []string, stderr io.Writer) (err error) {
	fs := flag.NewFlagSet("refforward encode", flag.ContinueOnError)
	fs.SetOutput(stderr)
	ckpt := fs.String("ckpt", "", "encoder checkpoint directory (config.json, safetensors, sentence-transformers modules)")
	inPath := fs.String("inputs", "", "inputs JSON: {meta, ids_field, cases: [{...}]} or legacy {model, cases: [{text, input_ids}]}")
	outPath := fs.String("out", "", "output golden JSON path (.gz compresses)")
	emitFlag := fs.String("emit", defaultEncodeEmit, "comma-separated name=quantity fields to compute per case")
	note := fs.String("note", "", "optional note stored in the golden")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *ckpt == "" || *inPath == "" || *outPath == "" {
		return fmt.Errorf("-ckpt, -inputs and -out are required")
	}

	emitSet := false
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "emit" {
			emitSet = true
		}
	})

	specs, err := parseEmitSpec(*emitFlag)
	if err != nil {
		return err
	}

	raw, err := os.ReadFile(*inPath)
	if err != nil {
		return fmt.Errorf("read inputs: %w", err)
	}
	in, err := parseEncodeInputs(raw)
	if err != nil {
		return fmt.Errorf("parse inputs %s: %w", *inPath, err)
	}

	enc, err := forward.LoadEncoder(*ckpt)
	if err != nil {
		return fmt.Errorf("load encoder: %w", err)
	}
	defer func() {
		if cerr := enc.Close(); cerr != nil && err == nil {
			err = fmt.Errorf("close checkpoint: %w", cerr)
		}
	}()
	cfg := enc.Config()

	// Legacy no-meta path with default -emit and default ids_field: write the
	// exact v0.4.0 EncodeGolden struct so existing MiniLM goldens stay byte-identical.
	if !in.hasMeta && !emitSet && !in.hasIDsField {
		return runEncodeLegacy(raw, *inPath, *outPath, *note, enc, stderr)
	}

	if err := validateEmitForConfig(specs, cfg); err != nil {
		return err
	}

	var top orderedObject
	if in.hasMeta {
		if err := validateMeta(in.meta, cfg, len(in.cases)); err != nil {
			return fmt.Errorf("meta validation: %w", err)
		}
		top = append(top, in.meta...)
		if *note != "" {
			nb, err := json.Marshal(*note)
			if err != nil {
				return fmt.Errorf("marshal note: %w", err)
			}
			top.set("note", nb)
		}
	} else {
		top, err = buildLegacyMeta(in.model, *note, cfg)
		if err != nil {
			return err
		}
	}

	outCases := make([]orderedObject, 0, len(in.cases))
	for i, c := range in.cases {
		outCase, seqLen, err := encodeCase(enc, cfg, i, c, in.idsField, specs)
		if err != nil {
			return err
		}
		outCases = append(outCases, outCase)
		fmt.Fprintf(stderr, "case %d of %d  L=%d\n", i+1, len(in.cases), seqLen)
	}

	casesRaw, err := json.Marshal(outCases)
	if err != nil {
		return fmt.Errorf("marshal cases: %w", err)
	}
	top = append(top, jsonField{Key: "cases", Raw: casesRaw})

	if err := writeJSON(*outPath, strings.HasSuffix(*outPath, ".gz"), top); err != nil {
		return err
	}
	fmt.Fprintf(stderr, "wrote %s  %d cases\n", *outPath, len(outCases))
	return nil
}

// runEncodeLegacy reproduces v0.4.0's exact MiniLM EncodeGolden output byte-for-byte.
func runEncodeLegacy(raw []byte, inPath, outPath, note string, enc *forward.Encoder, stderr io.Writer) error {
	var in EncodeInputs
	if err := json.Unmarshal(raw, &in); err != nil {
		return fmt.Errorf("parse inputs %s: %w", inPath, err)
	}
	if len(in.Cases) == 0 {
		return fmt.Errorf("inputs %s: no cases", inPath)
	}
	cfg := enc.Config()
	if cfg.Pooling != config.PoolMean && cfg.Pooling != config.PoolCLS {
		return fmt.Errorf("encoder requires mean or cls pooling, got %s", cfg.Pooling)
	}

	g := EncodeGolden{
		Model:        in.Model,
		Note:         note,
		Hidden:       cfg.HiddenSize,
		Layers:       cfg.NumHiddenLayers,
		Heads:        cfg.NumAttentionHeads,
		Intermediate: cfg.IntermediateSize,
		MaxPos:       cfg.MaxPositionEmbeddings,
		TypeVocab:    cfg.TypeVocabSize,
		LNEps:        cfg.LayerNormEps,
	}
	if g.Note == "" {
		g.Note = fmt.Sprintf("refforward float64 encoder (%s)", cfg.ModelType)
	}
	for i, c := range in.Cases {
		if len(c.InputIDs) == 0 {
			return fmt.Errorf("case %d (%q): no input_ids", i, c.Text)
		}
		hidden, err := enc.HiddenStates(c.InputIDs)
		if err != nil {
			return fmt.Errorf("case %d (%q): %w", i, c.Text, err)
		}
		emb, err := forward.PoolHiddenStates(hidden, cfg.Pooling, cfg.Normalize)
		if err != nil {
			return fmt.Errorf("case %d (%q): %w", i, c.Text, err)
		}
		g.Cases = append(g.Cases, EncodeCase{
			Text: c.Text, InputIDs: c.InputIDs, L: len(hidden), Hidden: flattenHidden(hidden, cfg.HiddenSize), Embedding: emb,
		})
		fmt.Fprintf(stderr, "case %d of %d  L=%d\n", i+1, len(in.Cases), len(hidden))
	}
	if err := writeJSON(outPath, strings.HasSuffix(outPath, ".gz"), g); err != nil {
		return err
	}
	fmt.Fprintf(stderr, "wrote %s  %d cases\n", outPath, len(g.Cases))
	return nil
}

func buildLegacyMeta(model, note string, cfg config.Encoder) (orderedObject, error) {
	if note == "" {
		note = fmt.Sprintf("refforward float64 encoder (%s)", cfg.ModelType)
	}
	pairs := []struct {
		key string
		val any
	}{
		{"model", model},
		{"note", note},
		{"hidden", cfg.HiddenSize},
		{"layers", cfg.NumHiddenLayers},
		{"heads", cfg.NumAttentionHeads},
		{"intermediate", cfg.IntermediateSize},
		{"max_pos", cfg.MaxPositionEmbeddings},
		{"type_vocab", cfg.TypeVocabSize},
		{"ln_eps", cfg.LayerNormEps},
	}
	out := make(orderedObject, 0, len(pairs))
	for _, p := range pairs {
		b, err := json.Marshal(p.val)
		if err != nil {
			return nil, fmt.Errorf("marshal %s: %w", p.key, err)
		}
		out = append(out, jsonField{Key: p.key, Raw: b})
	}
	return out, nil
}

func validateEmitForConfig(specs []emitSpec, cfg config.Encoder) error {
	for _, sp := range specs {
		switch sp.Quantity {
		case qtyPooled, qtyPooledRaw, qtyPooledL2, qtyPooledNorm:
			if cfg.Pooling != config.PoolMean && cfg.Pooling != config.PoolCLS {
				return fmt.Errorf("-emit %s=%s requires checkpoint mean or cls pooling, got %s", sp.Name, sp.Quantity, cfg.Pooling)
			}
		}
	}
	return nil
}
