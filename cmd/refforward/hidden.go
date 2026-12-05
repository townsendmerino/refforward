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
	"github.com/townsendmerino/refforward/heads"
)

type hiddenInputs struct {
	Meta    orderedObject `json:"meta"`
	Prompts [][]int       `json:"prompts"`
}

func readHiddenInputs(path string) (hiddenInputs, error) {
	var in hiddenInputs
	raw, err := os.ReadFile(path)
	if err != nil {
		return in, err
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&in); err != nil {
		return in, err
	}
	if in.Meta == nil {
		return in, fmt.Errorf("missing required top-level key %q", "meta")
	}
	if in.Meta.has("prompts") {
		return in, fmt.Errorf("meta must not contain %q", "prompts")
	}
	if len(in.Prompts) == 0 {
		return in, fmt.Errorf("prompts is empty")
	}
	for i, p := range in.Prompts {
		if len(p) == 0 {
			return in, fmt.Errorf("prompts[%d] is empty", i)
		}
	}
	return in, nil
}

// runHidden is `refforward hidden`: post-final-norm hidden states of a causal
// decoder for several prompts, optionally with a PEFT LoRA adapter applied.
func runHidden(args []string, stderr io.Writer) (err error) {
	fs := flag.NewFlagSet("refforward hidden", flag.ContinueOnError)
	fs.SetOutput(stderr)
	ckpt := fs.String("ckpt", "", "decoder checkpoint directory containing config.json and safetensors")
	inPath := fs.String("inputs", "", "inputs JSON: {meta, prompts: [[token ids]]}")
	outPath := fs.String("out", "", "output golden JSON path (.gz compresses)")
	last := fs.Bool("last", false, "emit only the last position of each prompt (default: every position)")
	adapterDir := fs.String("adapter", "", "PEFT LoRA adapter directory; hidden is with the adapter, base_hidden without")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *ckpt == "" || *inPath == "" || *outPath == "" {
		return fmt.Errorf("-ckpt, -inputs and -out are required")
	}
	in, err := readHiddenInputs(*inPath)
	if err != nil {
		return fmt.Errorf("parse inputs %s: %w", *inPath, err)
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
	if err := validateDecodeMeta(in.Meta, model.Config()); err != nil {
		return fmt.Errorf("meta validation: %w", err)
	}

	// states returns one prompt's rows: [positions][hidden], or [hidden] with -last.
	states := func(i int) (any, error) {
		rows, err := model.AllHidden(in.Prompts[i])
		if err != nil {
			return nil, fmt.Errorf("prompts[%d]: %w", i, err)
		}
		fmt.Fprintf(stderr, "prompt %d of %d  seq=%d\n", i+1, len(in.Prompts), len(rows))
		if *last {
			return rows[len(rows)-1], nil
		}
		return rows, nil
	}

	var base []any
	if *adapterDir != "" {
		for i := range in.Prompts {
			h, err := states(i)
			if err != nil {
				return err
			}
			base = append(base, h)
		}
		adapter, err := heads.LoadLoRAAdapter(*adapterDir)
		if err != nil {
			return fmt.Errorf("load lora adapter %s: %w", *adapterDir, err)
		}
		defer func() {
			if cerr := adapter.Close(); cerr != nil && err == nil {
				err = fmt.Errorf("close lora adapter: %w", cerr)
			}
		}()
		if err := model.ApplyLoRA(forwardLoRAModules(adapter)); err != nil {
			return fmt.Errorf("apply lora adapter %s: %w", *adapterDir, err)
		}
	}

	items := make([]orderedObject, len(in.Prompts))
	for i, ids := range in.Prompts {
		if err := setJSON(&items[i], "ids", ids); err != nil {
			return err
		}
		h, err := states(i)
		if err != nil {
			return err
		}
		if err := setJSON(&items[i], "hidden", h); err != nil {
			return err
		}
		if base != nil {
			if err := setJSON(&items[i], "base_hidden", base[i]); err != nil {
				return err
			}
		}
	}

	out := append(orderedObject(nil), in.Meta...)
	if err := setJSON(&out, "prompts", items); err != nil {
		return err
	}
	return writeJSON(*outPath, strings.HasSuffix(*outPath, ".gz"), out)
}

// setJSON marshals v into o under key.
func setJSON(o *orderedObject, key string, v any) error {
	raw, err := json.Marshal(v)
	if err != nil {
		return fmt.Errorf("marshal %s: %w", key, err)
	}
	o.set(key, raw)
	return nil
}

// forwardLoRAModules converts a loaded PEFT adapter to the backbone's form. The
// views alias the adapter, which must stay open while the model is used.
func forwardLoRAModules(adapter *heads.LoRAAdapter) []forward.LoRAModule {
	src := adapter.Modules()
	out := make([]forward.LoRAModule, len(src))
	for i, m := range src {
		out[i] = forward.LoRAModule{Name: m.Name, Scale: m.Scale, A: m.A, B: m.B}
	}
	return out
}
