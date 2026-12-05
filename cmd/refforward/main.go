// Command refforward runs a naive float64 reference forward pass on a Hugging
// Face safetensors checkpoint and writes a golden JSON (or .json.gz) file.
//
// With no subcommand it runs a decoder on -prompt-ids and writes the last-token
// logits and a greedy continuation.
//
// `refforward decode` runs a causal decoder checkpoint on an inputs JSON file
// (`{"meta": {...}, "ids_field": "prompt_ids", "sample_ids": [...],
// "expect_argmax": ..., "expect_continuation_ids": [...], "key_order": [...]}`),
// copying `meta` keys verbatim (validating known checkpoint-shape fields against
// config.json and guarding tokenizer-derived strings `argmax_token` /
// `continuation_text` against the computed token IDs), computing the fields
// selected by `-emit` (`name=quantity` pairs: `argmax`, `vocab_size`,
// `last_logits`, `n_new`, `continuation_ids`, `stats`, `top_k`, `sample`,
// `scalar_position_logits_cosine`, `all_argmax`, `all_logits`, `ple_inputs`;
// default
// `argmax=argmax,last_logits=last_logits,n_new=n_new,continuation_ids=continuation_ids`),
// preserving exact key order, and optionally writing a companion full-logits
// JSON file (`-full-out`).
//
// `refforward hidden` writes a causal decoder's post-final-norm hidden states for
// each prompt of an inputs JSON file (`{"meta": {...}, "prompts": [[ids], ...]}`):
// every position, or only the last with `-last`. With `-adapter` (a PEFT LoRA
// directory, applied unmerged) each prompt also carries `base_hidden`, the states
// without the adapter.
//
// `refforward encode` runs a bidirectional encoder checkpoint on every case of
// an inputs JSON file (`{"meta": {...}, "ids_field": "input_ids", "cases": [{...}]}`),
// copying `meta` keys to the top level in input order (validating known checkpoint
// and shape fields against config.json) and passing each case's fields through in
// input order followed by the computed fields selected by `-emit` (`name=quantity`
// pairs: `len`, `hidden`, `pooled`, `pooled_raw`, `pooled_l2`, `pooled_norm`,
// `cls_raw`, `cls_l2`, `cls_norm`, `mean_raw`, `mean_l2`, `mean_norm`, `score`,
// `splade_terms`, `splade_weights`; default `L=len,hidden=hidden,embedding=pooled`).
// Legacy inputs files without `meta` (`EncodeInputs`) keep v0.4.0's `EncodeGolden`
// format byte-identically.
//
// `refforward vision` runs a vision tower or multimodal projector checkpoint
// (`siglip`, `siglip2`, `pixtral`, `pixtral_projector`, `lfm2vl_projector`,
// `qwen2_5_vl`, `qwen3_vl`, `glm_ocr`, `gemma4`; auto-detected from
// `-ckpt/config.json` or selected with `-kind`) on an inputs JSON file
// (`{"meta": {...}, "tiles"?: ..., "floats"?: ..., "grid_field"?: "grid_thw",
// "key_order"?: [...]}`), copying `meta` keys verbatim in order (validating
// known checkpoint-shape fields against config.json), computing the fields
// selected by `-emit` (`name=quantity` pairs: `embeddings`, `post_layernorm`,
// `last_hidden_state`, `last_hidden_state_shape`, `pooler_output`,
// `pooler_output_shape`, `projected`, `projected_shape`, `deepstack`,
// `interp_indices`, `interp_weights`, `pos_ids`, `grids`, `stages`, `alone`,
// `output`, `tiles`, `batched_max_abs_diff`, `floats`; defaults per kind), and
// preserving exact top-level and nested key order. Projector goldens without
// safetensors may supply their weights via `meta.weights`.
//
// `refforward audio` runs an audio tower, Whisper encoder/decoder, or
// audio+text pipeline (`whisper`, `whisper_decoder`, `qwen3_asr`, `voxtral`,
// `gemma4_audio`; auto-detected from `-ckpt/config.json` or selected with
// `-kind`) on an inputs JSON (`.json`/`.json.gz`) or ZIP (`.zip` with
// `inputs.json` plus raw binary input/passthrough members; optional `-enc-zip`
// supplies `<case>.enc.f32` for `whisper_decoder`), copying `meta` and
// passthrough members verbatim in exact key/member order (validating known
// checkpoint-shape fields against config.json), computing the fields or raw
// little-endian float32/JSON zip members selected by `-emit` (`name=quantity`
// pairs: `enc`, `logits`, `greedy`, `logit_rms`, `logit_absmax`, `tower`,
// `out`, `embeds`, `embed_rms`, `text_logits`, `text_cont`, `clip_logits`,
// `clip_cont`, `n_soft`, `sub`, `blocks`, `embed`; defaults per kind), and
// writing a deterministic `.zip`, `.json`, or `.json.gz` golden.
//
// `refforward head` runs an auxiliary head or speculative block drafter
// (`clef`, `jev`, `dflash`, `dspark`; auto-detected from `-ckpt` or selected
// with `-kind`) on an inputs JSON (`.json`/`.json.gz`: `{"meta": {...},
// "items"|"cases"|"traces": [...], "key_order"?: [...], "item_key_order"?:
// [...], "array_output"?: bool}`), copying `meta` and per-item passthrough
// fields verbatim in exact key order (validating known config fields against
// the checkpoint and guarding `drafted_text` against `expect_drafted_ids`),
// computing the per-item fields selected by `-emit` (`name=quantity` pairs:
// `logits`, `probs`, `n_tokens`, `temperature`, `tensors`, `drafted_ids`,
// `draft_logits_topk`, `draft_logits_pos0_first64`, `confidence_logits`,
// `markov_topk`, `base_logits_pos0_first64`; defaults per kind), and writing
// deterministic JSON (`.json`/`.json.gz`) plus optional companion outputs via
// `-ref-out` (`.safetensors` for `dflash`/`dspark` or `<tag>.hidden.f32` /
// `<tag>.rows.f32` directory for isolated `clef`). Optional `-backbone` runs
// a causal decoder backbone (`clef` / `jev`, with automatic unmerged PEFT LoRA
// from `-adapter` or `adapter_subfolder` unless `-no-adapter` is set) or
// supplies target `lm_head.weight` / `embed_tokens.weight` (`dflash`);
// optional `-ref-in` supplies precomputed hidden states or context tensors.
package main

import (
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
)

// Golden matches the schema goinfer's text-forward parity tests read.
type Golden struct {
	Note            string    `json:"note"`
	PromptIDs       []int     `json:"prompt_ids"`
	Argmax          int       `json:"argmax"`
	LastLogits      []float64 `json:"last_logits"`
	NNew            int       `json:"n_new"`
	ContinuationIDs []int     `json:"continuation_ids"`
}

func main() {
	args, run := os.Args[1:], run
	if len(args) > 0 {
		switch args[0] {
		case "decode":
			args, run = args[1:], runDecode
		case "encode":
			args, run = args[1:], runEncode
		case "vision":
			args, run = args[1:], runVision
		case "audio":
			args, run = args[1:], runAudio
		case "head":
			args, run = args[1:], runHead
		case "hidden":
			args, run = args[1:], runHidden
		}
	}
	if err := run(args, os.Stderr); err != nil {
		fmt.Fprintf(os.Stderr, "refforward: %v\n", err)
		os.Exit(1)
	}
}

// run parses args, computes the golden and writes it. Progress goes to stderr: one
// line per forward pass, plus one per layer with -v.
func run(args []string, stderr io.Writer) (err error) {
	fs := flag.NewFlagSet("refforward", flag.ContinueOnError)
	fs.SetOutput(stderr)
	ckpt := fs.String("ckpt", "", "checkpoint directory containing config.json and safetensors")
	promptFlag := fs.String("prompt-ids", "", "comma-separated prompt token IDs (e.g. 2,7,42)")
	nNew := fs.Int("n-new", 0, "number of greedy continuation tokens to generate")
	outPath := fs.String("out", "", "output golden JSON path")
	gz := fs.Bool("gz", false, "gzip-compress output (appends .gz if -out does not end in .gz)")
	note := fs.String("note", "", "optional note stored in the golden JSON")
	verbose := fs.Bool("v", false, "print per-layer progress to stderr")

	if err := fs.Parse(args); err != nil {
		return err
	}
	if *ckpt == "" {
		return fmt.Errorf("-ckpt is required")
	}
	if *promptFlag == "" {
		return fmt.Errorf("-prompt-ids is required")
	}
	if *outPath == "" {
		return fmt.Errorf("-out is required")
	}
	if *nNew < 0 {
		return fmt.Errorf("-n-new must be non-negative, got %d", *nNew)
	}

	promptIDs, err := parseIDs(*promptFlag)
	if err != nil {
		return fmt.Errorf("-prompt-ids: %w", err)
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

	lastLogits, cont, err := model.GreedyContinueWithProgress(promptIDs, *nNew, progress)
	if err != nil {
		return fmt.Errorf("forward: %w", err)
	}

	goldenNote := *note
	if goldenNote == "" {
		goldenNote = fmt.Sprintf("refforward float64 (%s)", model.Config().ModelType)
	}

	golden := Golden{
		Note:            goldenNote,
		PromptIDs:       promptIDs,
		Argmax:          forward.Argmax(lastLogits),
		LastLogits:      lastLogits,
		NNew:            *nNew,
		ContinuationIDs: cont,
	}

	dest := *outPath
	if *gz && !strings.HasSuffix(dest, ".gz") {
		dest += ".gz"
	}

	if err := writeJSON(dest, *gz, golden); err != nil {
		return err
	}
	fmt.Fprintf(stderr, "wrote %s  argmax=%d  continuation=%v\n", dest, golden.Argmax, golden.ContinuationIDs)
	return nil
}

// parseIDs parses a comma-separated list of token ids, rejecting empty entries.
func parseIDs(s string) ([]int, error) {
	var ids []int
	for part := range strings.SplitSeq(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			return nil, fmt.Errorf("empty token ID in %q", s)
		}
		v, err := strconv.Atoi(part)
		if err != nil {
			return nil, fmt.Errorf("invalid token ID %q: %w", part, err)
		}
		ids = append(ids, v)
	}
	if len(ids) == 0 {
		return nil, fmt.Errorf("no token IDs provided")
	}
	return ids, nil
}

// writeJSON writes v as JSON to path, gzip-compressed when compress is set,
// creating parent directories. It reports an encode error before a close error.
func writeJSON(path string, compress bool, v any) error {
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return fmt.Errorf("mkdir %s: %w", dir, err)
		}
	}
	f, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("create %s: %w", path, err)
	}

	var w io.Writer = f
	var gzw *gzip.Writer
	if compress {
		gzw = gzip.NewWriter(f)
		w = gzw
	}

	enc := json.NewEncoder(w)
	encErr := enc.Encode(v)

	var closeErr error
	if gzw != nil {
		closeErr = gzw.Close()
	}
	if err := f.Close(); closeErr == nil {
		closeErr = err
	}
	if encErr != nil {
		return fmt.Errorf("encode %s: %w", path, encErr)
	}
	if closeErr != nil {
		return fmt.Errorf("close %s: %w", path, closeErr)
	}
	return nil
}
