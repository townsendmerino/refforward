package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/townsendmerino/refforward/forward"
)

// EncodeInputs is the input file of `refforward encode`: the cases to run, with the token
// ids each one feeds the model. refforward has no tokenizer, so the ids are part of the
// input, produced once by the model's own tokenizer and committed by the consumer.
type EncodeInputs struct {
	Model string `json:"model"`
	Cases []struct {
		Text     string `json:"text"`
		InputIDs []int  `json:"input_ids"`
	} `json:"cases"`
}

// EncodeGolden is the output of `refforward encode`: the encoder's shape, then per case its
// last hidden state (flattened row-major, L x hidden) and its pooled sentence embedding,
// pooled and normalised as the checkpoint's sentence-transformers modules declare.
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

// runEncode is `refforward encode`: it runs an encoder checkpoint on every case of an
// inputs file and writes an EncodeGolden.
func runEncode(args []string, stderr io.Writer) (err error) {
	fs := flag.NewFlagSet("refforward encode", flag.ContinueOnError)
	fs.SetOutput(stderr)
	ckpt := fs.String("ckpt", "", "encoder checkpoint directory (config.json, safetensors, sentence-transformers modules)")
	inPath := fs.String("inputs", "", "inputs JSON: {model, cases: [{text, input_ids}]}")
	outPath := fs.String("out", "", "output golden JSON path (.gz compresses)")
	note := fs.String("note", "", "optional note stored in the golden")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *ckpt == "" || *inPath == "" || *outPath == "" {
		return fmt.Errorf("-ckpt, -inputs and -out are required")
	}

	raw, err := os.ReadFile(*inPath)
	if err != nil {
		return fmt.Errorf("read inputs: %w", err)
	}
	var in EncodeInputs
	if err := json.Unmarshal(raw, &in); err != nil {
		return fmt.Errorf("parse inputs %s: %w", *inPath, err)
	}
	if len(in.Cases) == 0 {
		return fmt.Errorf("inputs %s: no cases", *inPath)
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

	g := EncodeGolden{
		Model:        in.Model,
		Note:         *note,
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
		emb, err := enc.Embed(c.InputIDs)
		if err != nil {
			return fmt.Errorf("case %d (%q): %w", i, c.Text, err)
		}
		flat := make([]float64, 0, len(hidden)*cfg.HiddenSize)
		for _, row := range hidden {
			flat = append(flat, row...)
		}
		g.Cases = append(g.Cases, EncodeCase{
			Text: c.Text, InputIDs: c.InputIDs, L: len(hidden), Hidden: flat, Embedding: emb,
		})
		fmt.Fprintf(stderr, "case %d of %d  L=%d\n", i+1, len(in.Cases), len(hidden))
	}

	if err := writeJSON(*outPath, strings.HasSuffix(*outPath, ".gz"), g); err != nil {
		return err
	}
	fmt.Fprintf(stderr, "wrote %s  %d cases\n", *outPath, len(g.Cases))
	return nil
}
