package main

import (
	"bytes"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// requireGoinferDir locates the sibling goinfer checkout used to read its
// committed goldens without copying them into this repo. Override with
// REFFORWARD_GOINFER_DIR; defaults to ../goinfer relative to the module root.
func requireGoinferDir(t *testing.T) string {
	t.Helper()
	dir := os.Getenv("REFFORWARD_GOINFER_DIR")
	if dir == "" {
		dir = filepath.Join("..", "..", "..", "goinfer")
	}
	if _, err := os.Stat(filepath.Join(dir, "testdata")); err != nil {
		t.Skipf("goinfer checkout not found at %s (set REFFORWARD_GOINFER_DIR): %v", dir, err)
	}
	return dir
}

type goinferGoldenCase struct {
	name           string
	goldenRel      string // relative to goinfer root
	fullRel        string // optional companion *_full.json relative to goinfer root
	tinyCkptDir    string // relative to refforward/testdata; empty for goinfer/real checkpoints
	goinferCkptDir string // relative to goinfer/testdata (gitignored fixtures); skip if absent
	realCkptDir    string // relative to REFFORWARD_MODELS_DIR; empty for tiny checkpoints
	idsField       string // empty means default ("prompt_ids")
	nNew           int    // >= 0 when -n-new is passed; -1 when omitted (e.g. meta.n_new or no continuation)
	topK           int    // > 0 when -top-k is passed
	emit           string
	needsKeyOrder  bool
	logitMaxDiff   float64
	sumRelTol      float64 // if > 0, check stats sum/sum_sq by relative diff; else absolute 1e-3
}

// TestDecodeAgainstGoinferGoldens regenerates every covered goinfer decoder
// golden from an inputs file derived directly from the goinfer golden itself,
// runs `refforward decode`, and verifies:
//  1. top-level key sets and exact key order match the goinfer golden,
//  2. passthrough values are identical,
//  3. computed numbers match within the forward anchor tolerances, and
//  4. companion *_full.json files match where written.
//
// Tiny fixtures need only the sibling goinfer checkout (default ../goinfer,
// override REFFORWARD_GOINFER_DIR). Real checkpoints (gpt2_forward, qwen3_real)
// additionally require REFFORWARD_MODELS_DIR.
func TestDecodeAgainstGoinferGoldens(t *testing.T) {
	goinferRoot := requireGoinferDir(t)

	const (
		emitTextDefault = defaultDecodeEmit
		emitTextMetaN   = "argmax=argmax,last_logits=last_logits,continuation_ids=continuation_ids"
		emitTextVocab   = "argmax=argmax,vocab_size=vocab_size,last_logits=last_logits,n_new=n_new,continuation_ids=continuation_ids"
		emitSummary     = "argmax=argmax,vocab_size=vocab_size,stats=stats,top_k=top_k,sample=sample"
		emitMRoPE       = "argmax=argmax,vocab_size=vocab_size,last_logits=last_logits,scalar_position_logits_cosine=scalar_position_logits_cosine,n_new=n_new,continuation_ids=continuation_ids"
		emitGemma4E     = "argmax=all_argmax,logits=all_logits,ple_inputs=ple_inputs,n_new=n_new,continuation_ids=continuation_ids"
	)

	cases := []goinferGoldenCase{
		{
			name:         "llama_tiny_text",
			goldenRel:    "testdata/llama_tiny_text_golden.json",
			tinyCkptDir:  "llama-tiny",
			nNew:         6,
			emit:         emitTextDefault,
			logitMaxDiff: 1e-5,
		},
		{
			name:         "phi3_tiny_text",
			goldenRel:    "testdata/phi3_tiny_text_golden.json",
			tinyCkptDir:  "phi3-tiny",
			nNew:         6,
			emit:         emitTextDefault,
			logitMaxDiff: 1e-5,
		},
		{
			name:         "internlm2_tiny_text",
			goldenRel:    "decoder/testdata/internlm2_tiny_text_golden.json",
			tinyCkptDir:  "internlm2-tiny",
			nNew:         -1, // n_new lives in meta before groups/argmax
			emit:         emitTextMetaN,
			logitMaxDiff: 1e-5,
		},
		{
			name:         "internlm3_tiny_text",
			goldenRel:    "decoder/testdata/internlm3_tiny_text_golden.json",
			tinyCkptDir:  "internlm3-tiny",
			nNew:         -1, // n_new lives in meta before argmax
			emit:         emitTextMetaN,
			logitMaxDiff: 1e-5,
		},
		{
			name:          "granite_dense_forward",
			goldenRel:     "testdata/granite_dense_forward_golden.json",
			fullRel:       "testdata/granite_dense_forward_full.json",
			tinyCkptDir:   "granite-dense-tiny",
			idsField:      "ids",
			nNew:          -1,
			topK:          32,
			emit:          emitSummary,
			needsKeyOrder: true,
			logitMaxDiff:  1e-5,
		},
		{
			name:         "mistral_tiny_window",
			goldenRel:    "testdata/mistral_tiny_window_golden.json",
			tinyCkptDir:  "mistral-tiny-window",
			nNew:         6,
			emit:         emitTextDefault,
			logitMaxDiff: 1e-5,
		},
		{
			name:          "smollm3_forward",
			goldenRel:     "testdata/smollm3_forward_golden.json",
			fullRel:       "testdata/smollm3_forward_full.json",
			tinyCkptDir:   "smollm3-tiny",
			idsField:      "ids",
			nNew:          -1,
			topK:          32,
			emit:          emitSummary,
			needsKeyOrder: true,
			logitMaxDiff:  1e-5,
		},
		{
			name:          "ministral3_forward",
			goldenRel:     "testdata/ministral3_forward_golden.json",
			fullRel:       "testdata/ministral3_forward_full.json",
			tinyCkptDir:   "ministral3-tiny",
			idsField:      "ids",
			nNew:          -1,
			topK:          32,
			emit:          emitSummary,
			needsKeyOrder: true,
			logitMaxDiff:  1e-5,
		},
		{
			name:          "olmo3_forward",
			goldenRel:     "testdata/olmo3_forward_golden.json",
			fullRel:       "testdata/olmo3_forward_full.json",
			tinyCkptDir:   "olmo3-tiny",
			idsField:      "ids",
			nNew:          -1,
			topK:          32,
			emit:          emitSummary,
			needsKeyOrder: true,
			logitMaxDiff:  1e-5,
		},
		{
			name:         "spark2_5_tiny_text",
			goldenRel:    "decoder/testdata/spark2_5_tiny_text_golden.json",
			tinyCkptDir:  "spark2-5-tiny",
			nNew:         6,
			emit:         emitTextDefault,
			logitMaxDiff: 1e-5,
		},
		{
			name:         "qwen25vl_tiny_text",
			goldenRel:    "testdata/qwen25vl_tiny_text_golden.json",
			tinyCkptDir:  "qwen25vl-tiny",
			nNew:         6,
			emit:         emitTextDefault,
			logitMaxDiff: 1e-5,
		},
		{
			name:         "qwen3vl_tiny_text",
			goldenRel:    "testdata/qwen3vl_tiny_text_golden.json",
			tinyCkptDir:  "qwen3vl-tiny",
			nNew:         6,
			emit:         emitTextDefault,
			logitMaxDiff: 1e-5,
		},
		{
			name:         "cohere_tiny",
			goldenRel:    "testdata/cohere_tiny_golden.json",
			tinyCkptDir:  "cohere-tiny",
			nNew:         6,
			emit:         emitTextVocab,
			logitMaxDiff: 1e-5,
		},
		{
			name:          "cohere2_tiny",
			goldenRel:     "testdata/cohere2_tiny_golden.json",
			tinyCkptDir:   "cohere2-tiny",
			nNew:          6,
			emit:          emitTextVocab,
			needsKeyOrder: true,
			logitMaxDiff:  1e-5,
		},
		{
			name:          "mixtral_forward",
			goldenRel:     "testdata/mixtral_forward_golden.json",
			fullRel:       "testdata/mixtral_forward_full.json",
			tinyCkptDir:   "mixtral-tiny",
			idsField:      "ids",
			nNew:          -1,
			topK:          32,
			emit:          emitSummary,
			needsKeyOrder: true,
			logitMaxDiff:  1e-5,
		},
		{
			name:          "qwen3moe_forward",
			goldenRel:     "testdata/qwen3moe_forward_golden.json",
			fullRel:       "testdata/qwen3moe_forward_full.json",
			tinyCkptDir:   "qwen3moe-tiny",
			idsField:      "ids",
			nNew:          -1,
			topK:          32,
			emit:          emitSummary,
			needsKeyOrder: true,
			logitMaxDiff:  1e-5,
		},
		{
			name:          "qwen3moe_k3_forward",
			goldenRel:     "testdata/qwen3moe_k3_forward_golden.json",
			fullRel:       "testdata/qwen3moe_k3_forward_full.json",
			tinyCkptDir:   "qwen3moe-tiny-k3",
			idsField:      "ids",
			nNew:          -1,
			topK:          32,
			emit:          emitSummary,
			needsKeyOrder: true,
			logitMaxDiff:  1e-5,
		},
		{
			name:         "glm_tiny_text",
			goldenRel:    "testdata/glm_tiny_text_golden.json",
			tinyCkptDir:  "glm-tiny",
			nNew:         6,
			emit:         emitTextDefault,
			logitMaxDiff: 1e-5,
		},
		{
			name:         "glm_tiny_bias_text",
			goldenRel:    "testdata/glm_tiny_bias_text_golden.json",
			tinyCkptDir:  "glm-tiny-bias",
			nNew:         6,
			emit:         emitTextDefault,
			logitMaxDiff: 1e-5,
		},
		{
			name:         "llama4_tiny_text",
			goldenRel:    "testdata/llama4_tiny_text_golden.json",
			tinyCkptDir:  "llama4-tiny",
			nNew:         6,
			emit:         emitTextDefault,
			logitMaxDiff: 1e-5,
		},
		{
			name:          "laguna_m1_tiny_text",
			goldenRel:     "decoder/testdata/laguna_m1_tiny_text_golden.json",
			tinyCkptDir:   "laguna-m1-tiny",
			nNew:          6,
			emit:          emitTextDefault,
			needsKeyOrder: true,
			logitMaxDiff:  1e-5,
		},
		{
			name:          "laguna_xs2_tiny_text",
			goldenRel:     "decoder/testdata/laguna_xs2_tiny_text_golden.json",
			tinyCkptDir:   "laguna-xs2-tiny",
			nNew:          6,
			emit:          emitTextDefault,
			needsKeyOrder: true,
			logitMaxDiff:  1e-5,
		},
		{
			name:          "laguna_xs21_tiny_text",
			goldenRel:     "decoder/testdata/laguna_xs21_tiny_text_golden.json",
			tinyCkptDir:   "laguna-xs21-tiny",
			nNew:          6,
			emit:          emitTextDefault,
			needsKeyOrder: true,
			logitMaxDiff:  1e-5,
		},
		{
			name:         "glm_ocr_tiny",
			goldenRel:    "testdata/glm_ocr_tiny_golden.json",
			tinyCkptDir:  "glm-ocr-tiny",
			nNew:         8,
			emit:         emitTextVocab,
			logitMaxDiff: 2e-5,
		},
		{
			name:         "glm_ocr_tiny_mrope",
			goldenRel:    "testdata/glm_ocr_tiny_mrope_golden.json",
			tinyCkptDir:  "glm-ocr-tiny",
			nNew:         6,
			emit:         emitMRoPE,
			logitMaxDiff: 1e-5,
		},
		{
			name:          "gemma1_forward",
			goldenRel:     "testdata/gemma1_forward_golden.json",
			fullRel:       "testdata/gemma1_forward_full.json",
			tinyCkptDir:   "gemma1-tiny",
			idsField:      "ids",
			nNew:          -1,
			topK:          32,
			emit:          emitSummary,
			needsKeyOrder: true,
			logitMaxDiff:  1e-5,
		},
		{
			name:          "gemma2_forward",
			goldenRel:     "testdata/gemma2_forward_golden.json",
			fullRel:       "testdata/gemma2_forward_full.json",
			tinyCkptDir:   "gemma2-tiny",
			idsField:      "ids",
			nNew:          -1,
			topK:          32,
			emit:          emitSummary,
			needsKeyOrder: true,
			logitMaxDiff:  1e-5,
		},
		{
			name:          "gemma2-hd_forward",
			goldenRel:     "testdata/gemma2-hd_forward_golden.json",
			fullRel:       "testdata/gemma2-hd_forward_full.json",
			tinyCkptDir:   "gemma2-hd-tiny",
			idsField:      "ids",
			nNew:          -1,
			topK:          32,
			emit:          emitSummary,
			needsKeyOrder: true,
			logitMaxDiff:  1e-5,
		},
		{
			name:         "gemma3_vl_tiny_text",
			goldenRel:    "testdata/gemma3_vl_tiny_text_golden.json",
			tinyCkptDir:  "gemma3-vl-tiny",
			nNew:         6,
			emit:         emitTextDefault,
			logitMaxDiff: 1e-5,
		},
		{
			name:         "gemma4_moe_kv_forward",
			goldenRel:    "testdata/gemma4_moe_kv_forward_golden.json",
			tinyCkptDir:  "gemma4-moe-kv-tiny",
			nNew:         6,
			emit:         emitTextDefault,
			logitMaxDiff: 1e-5,
		},
		{
			name:           "gemma4_dense_twogeom",
			goldenRel:      "testdata/gemma4_dense_twogeom_golden.json",
			goinferCkptDir: "gemma4-dense-twogeom-tiny",
			nNew:           6,
			emit:           emitTextDefault,
			logitMaxDiff:   1e-5,
		},
		{
			name:           "gemma4_moe_forward",
			goldenRel:      "testdata/gemma4_moe_forward_golden.json",
			goinferCkptDir: "gemma4-moe-tiny",
			nNew:           6,
			emit:           emitTextDefault,
			logitMaxDiff:   1e-5,
		},
		{
			name:           "gemma4_vl_bidir_tiny_text",
			goldenRel:      "testdata/gemma4_vl_bidir_tiny_text_golden.json",
			goinferCkptDir: "gemma4-vl-bidir-tiny",
			nNew:           6,
			emit:           emitTextDefault,
			logitMaxDiff:   1e-5,
		},
		{
			name:           "gemma4_emodel_tiny",
			goldenRel:      "testdata/gemma4_emodel_tiny_golden.json",
			goinferCkptDir: "gemma4-emodel-tiny",
			nNew:           6,
			emit:           emitGemma4E,
			logitMaxDiff:   1e-5,
		},
		{
			name:          "gemma_forward",
			goldenRel:     "testdata/gemma_forward_golden.json",
			realCkptDir:   "gemma-3-270m",
			idsField:      "ids",
			nNew:          -1,
			topK:          32,
			emit:          emitSummary,
			needsKeyOrder: true,
			logitMaxDiff:  2e-5,
			sumRelTol:     1e-6,
		},
		{
			name:         "deepseek_tiny_text",
			goldenRel:    "testdata/deepseek_tiny_text_golden.json",
			tinyCkptDir:  "deepseek-tiny",
			nNew:         6,
			emit:         emitTextDefault,
			logitMaxDiff: 1e-5,
		},
		{
			name:           "kimi_tiny_text",
			goldenRel:      "testdata/kimi_tiny_text_golden.json",
			goinferCkptDir: "kimi-tiny",
			nNew:           6,
			emit:           emitTextDefault,
			logitMaxDiff:   1e-5,
		},
		{
			name:         "lfm2_tiny_text",
			goldenRel:    "testdata/lfm2_tiny_text_golden.json",
			tinyCkptDir:  "lfm2-tiny",
			nNew:         6,
			emit:         emitTextDefault,
			logitMaxDiff: 1e-5,
		},
		{
			name:          "lfm2_real",
			goldenRel:     "testdata/lfm2_real_golden.json.gz",
			realCkptDir:   "lfm25-2.6b",
			nNew:          8,
			emit:          emitTextVocab,
			needsKeyOrder: true,
			logitMaxDiff:  5e-5,
		},
		{
			name:           "granite_tiny_text",
			goldenRel:      "testdata/granite_tiny_text_golden.json",
			goinferCkptDir: "granite-tiny",
			nNew:           6,
			emit:           emitTextDefault,
			logitMaxDiff:   1e-5,
		},
		{
			name:         "nemotron_tiny_text",
			goldenRel:    "testdata/nemotron_tiny_text_golden.json",
			tinyCkptDir:  "nemotron-tiny",
			nNew:         6,
			emit:         emitTextDefault,
			logitMaxDiff: 1e-5,
		},
		{
			name:         "qwen3next_tiny_text",
			goldenRel:    "testdata/qwen3next_tiny_text_golden.json",
			tinyCkptDir:  "qwen3next-tiny",
			nNew:         6,
			emit:         emitTextDefault,
			logitMaxDiff: 1e-5,
		},
		{
			name:         "nemotron3nano_tiny_text",
			goldenRel:    "testdata/nemotron3nano_tiny_text_golden.json",
			tinyCkptDir:  "nemotron3nano-tiny",
			nNew:         6,
			emit:         emitTextDefault,
			logitMaxDiff: 1e-5,
		},
		{
			name:         "qwen35_forward",
			goldenRel:    "testdata/qwen35_forward_golden.json",
			tinyCkptDir:  "qwen35-tiny",
			nNew:         6,
			emit:         emitTextDefault,
			logitMaxDiff: 1e-5,
		},
		{
			name:         "qwen3_5_tiny_text",
			goldenRel:    "decoder/testdata/qwen3_5_tiny_text_golden.json",
			tinyCkptDir:  "qwen3_5-tiny",
			nNew:         -1,
			emit:         emitTextMetaN,
			logitMaxDiff: 1e-5,
		},
		{
			name:         "qwen3_5_moe_tiny_text",
			goldenRel:    "decoder/testdata/qwen3_5_moe_tiny_text_golden.json",
			tinyCkptDir:  "qwen3_5_moe-tiny",
			nNew:         -1,
			emit:         emitTextMetaN,
			logitMaxDiff: 1e-5,
		},
		{
			name:          "olmo_hybrid_forward",
			goldenRel:     "testdata/olmo_hybrid_forward_golden.json",
			fullRel:       "testdata/olmo_hybrid_forward_full.json",
			tinyCkptDir:   "olmo_hybrid-tiny",
			idsField:      "ids",
			nNew:          -1,
			topK:          32,
			emit:          emitSummary,
			needsKeyOrder: true,
			logitMaxDiff:  1e-5,
		},
		{
			name:          "bailing_hybrid_forward",
			goldenRel:     "testdata/bailing_hybrid_forward_golden.json",
			fullRel:       "testdata/bailing_hybrid_forward_full.json",
			tinyCkptDir:   "bailing_hybrid-tiny",
			idsField:      "ids",
			nNew:          -1,
			topK:          16,
			emit:          emitSummary,
			needsKeyOrder: true,
			logitMaxDiff:  1e-5,
		},
		{
			name:          "gpt2_forward",
			goldenRel:     "testdata/gpt2_forward_golden.json",
			fullRel:       "testdata/gpt2_forward_full.json",
			realCkptDir:   "gpt2",
			idsField:      "ids",
			nNew:          -1,
			topK:          32,
			emit:          emitSummary,
			needsKeyOrder: true,
			logitMaxDiff:  3e-4,
			sumRelTol:     1e-6,
		},
		{
			name:          "qwen3_real",
			goldenRel:     "testdata/qwen3_real_golden.json.gz",
			realCkptDir:   "qwen3-1.7b-bf16",
			nNew:          6,
			emit:          emitTextDefault,
			needsKeyOrder: true,
			logitMaxDiff:  1e-4,
		},
	}

	// The C12 dense decoders (docs/anchors.md, "C12 dense decoder goldens") and
	// the C13 sparse MoE decoders after them. Their goldens were written by three scripts with three layouts: no
	// n_new and an 8-token continuation, the default layout, and last_logits
	// written after the continuation.
	const emitTextLogitsLast = "argmax=argmax,n_new=n_new,continuation_ids=continuation_ids,last_logits=last_logits"
	for _, c := range []struct {
		golden, ckpt string
		nNew         int
		emit         string
	}{
		{"arcee", "arcee-tiny", 8, emitTextMetaN},
		{"seed_oss", "seed-oss-tiny", 8, emitTextMetaN},
		{"ernie4_5", "ernie4-5-tiny", 8, emitTextMetaN},
		{"helium", "helium-tiny", 8, emitTextMetaN},
		{"glm", "glm1-tiny", 8, emitTextMetaN},
		{"stablelm", "stablelm-tiny", 8, emitTextMetaN},
		{"olmo", "olmo-tiny", 8, emitTextMetaN},
		{"hunyuan_v1_dense", "hunyuan-dense-tiny", 8, emitTextMetaN},
		{"glm4", "glm4-tiny", 6, emitTextDefault},
		{"olmo2", "olmo2-tiny", 6, emitTextDefault},
		{"exaone4", "exaone4-tiny", 6, emitTextDefault},
		{"aion_instruct", "aion-instruct-tiny", 6, emitTextDefault},
		{"starcoder2", "starcoder2-tiny", 6, emitTextLogitsLast},
		{"gpt_bigcode", "gpt-bigcode-tiny", 6, emitTextLogitsLast},
		{"qwen", "qwen1-tiny", 6, emitTextLogitsLast},
		// The C13 sparse MoE decoders (docs/anchors.md, "C13 sparse MoE decoder goldens").
		{"granitemoe", "granitemoe-tiny", 6, emitTextLogitsLast},
		{"olmoe", "olmoe-tiny", 8, emitTextMetaN},
		{"dots1", "dots1-tiny", 8, emitTextMetaN},
		{"hunyuan_v1_moe", "hunyuan-moe-tiny", 8, emitTextMetaN},
		// LFM3 (docs/anchors.md, "C14 lfm3").
		{"lfm3", "lfm3-tiny", 6, emitTextDefault},
		// C14 olmicro (docs/anchors.md, "C14 olmicro").
		{"olmicro", "olmicro-tiny", 6, emitTextDefault},
		// C14 qwen4_moe (docs/anchors.md, "C14 qwen4_moe").
		{"qwen4_moe", "qwen4-moe-tiny", 6, emitTextDefault},
	} {
		cases = append(cases, goinferGoldenCase{
			name:         strings.ReplaceAll(c.ckpt, "-", "_") + "_text",
			goldenRel:    "decoder/testdata/" + c.golden + "_tiny_text_golden.json",
			tinyCkptDir:  c.ckpt,
			nNew:         c.nNew,
			emit:         c.emit,
			logitMaxDiff: 1e-5,
		})
	}

	// llama-nsa (docs/anchors.md, "C14 llama-nsa"). The golden carries a note
	// and its own config as passthrough keys, and is a float64 PyTorch
	// re-implementation's output, so the bar is a float64 one.
	cases = append(cases, goinferGoldenCase{
		name:         "llama_nsa_tiny_text",
		goldenRel:    "decoder/testdata/llama_nsa_tiny_text_golden.json",
		tinyCkptDir:  "llama-nsa-tiny",
		nNew:         6,
		emit:         emitTextDefault,
		logitMaxDiff: 1e-12,
	})

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var ckpt string
			switch {
			case tc.realCkptDir != "":
				ckpt = requireModelDir(t, tc.realCkptDir)
			case tc.goinferCkptDir != "":
				ckpt = filepath.Join(goinferRoot, "testdata", tc.goinferCkptDir)
				if _, err := os.Stat(filepath.Join(ckpt, "config.json")); err != nil {
					t.Skipf("gitignored goinfer fixture %s not present: %v", ckpt, err)
				}
			default:
				ckpt = filepath.Join("..", "..", "testdata", tc.tinyCkptDir)
			}

			goldenPath := filepath.Join(goinferRoot, filepath.FromSlash(tc.goldenRel))
			var goldenRaw []byte
			if strings.HasSuffix(goldenPath, ".gz") {
				goldenRaw = readGzip(t, goldenPath)
			} else {
				var err error
				goldenRaw, err = os.ReadFile(goldenPath)
				if err != nil {
					t.Fatalf("read %s: %v", goldenPath, err)
				}
			}

			var wantTop orderedObject
			if err := json.Unmarshal(goldenRaw, &wantTop); err != nil {
				t.Fatalf("parse %s: %v", goldenPath, err)
			}

			specs, err := parseDecodeEmitSpec(tc.emit)
			if err != nil {
				t.Fatal(err)
			}
			computedQty := make(map[string]decodeQuantity, len(specs))
			emitNames := make([]string, len(specs))
			for i, sp := range specs {
				computedQty[sp.Name] = sp.Quantity
				emitNames[i] = sp.Name
			}

			// Build inputs directly from the goinfer golden.
			var meta orderedObject
			for _, f := range wantTop {
				if _, isComputed := computedQty[f.Key]; !isComputed {
					meta = append(meta, f)
				}
			}

			metaRaw, err := json.Marshal(meta)
			if err != nil {
				t.Fatal(err)
			}
			inTop := orderedObject{{Key: "meta", Raw: metaRaw}}

			if sampleRaw, ok := wantTop.get("sample"); ok {
				var pairs [][2]float64
				if err := json.Unmarshal(sampleRaw, &pairs); err != nil {
					t.Fatalf("parse want sample: %v", err)
				}
				sampleIDs := make([]int, len(pairs))
				for i, p := range pairs {
					sampleIDs[i] = int(p[0])
				}
				rawIDs, _ := json.Marshal(sampleIDs)
				inTop = append(inTop, jsonField{Key: "sample_ids", Raw: rawIDs})
			}

			if tokRaw, ok := meta.get("argmax_token"); ok {
				var tok string
				if err := json.Unmarshal(tokRaw, &tok); err == nil && tok != "" {
					argRaw, _ := wantTop.get("argmax")
					inTop = append(inTop, jsonField{Key: "expect_argmax", Raw: argRaw})
				}
			}
			if txtRaw, ok := meta.get("continuation_text"); ok {
				var txt string
				if err := json.Unmarshal(txtRaw, &txt); err == nil && txt != "" {
					contRaw, _ := wantTop.get("continuation_ids")
					inTop = append(inTop, jsonField{Key: "expect_continuation_ids", Raw: contRaw})
				}
			}

			defaultOrder := append(meta.keys(), emitNames...)
			needsOrder := !slices.Equal(defaultOrder, wantTop.keys())
			if needsOrder != tc.needsKeyOrder {
				t.Fatalf("needsKeyOrder = %v, table says %v (default=%v want=%v)",
					needsOrder, tc.needsKeyOrder, defaultOrder, wantTop.keys())
			}
			if needsOrder {
				orderRaw, _ := json.Marshal(wantTop.keys())
				inTop = append(inTop, jsonField{Key: "key_order", Raw: orderRaw})
			}

			inBytes, err := json.Marshal(inTop)
			if err != nil {
				t.Fatal(err)
			}

			dir := t.TempDir()
			inPath := filepath.Join(dir, "inputs.json")
			outName := "golden.json"
			if strings.HasSuffix(tc.goldenRel, ".gz") {
				outName = "golden.json.gz"
			}
			outPath := filepath.Join(dir, outName)
			if err := os.WriteFile(inPath, inBytes, 0o644); err != nil {
				t.Fatal(err)
			}

			args := []string{"-ckpt", ckpt, "-inputs", inPath, "-out", outPath, "-emit", tc.emit}
			if tc.idsField != "" {
				args = append(args, "-ids-field", tc.idsField)
			}
			if tc.nNew >= 0 {
				args = append(args, "-n-new", strconv.Itoa(tc.nNew))
			}
			if tc.topK > 0 {
				args = append(args, "-top-k", strconv.Itoa(tc.topK))
			}
			var fullOutPath string
			if tc.fullRel != "" {
				fullOutPath = filepath.Join(dir, "full.json")
				args = append(args, "-full-out", fullOutPath)
			}

			var stderr bytes.Buffer
			if err := runDecode(args, &stderr); err != nil {
				t.Fatalf("runDecode: %v\n%s", err, stderr.String())
			}

			var outRaw []byte
			if strings.HasSuffix(outPath, ".gz") {
				outRaw = readGzip(t, outPath)
			} else {
				outRaw, err = os.ReadFile(outPath)
				if err != nil {
					t.Fatal(err)
				}
			}
			var gotTop orderedObject
			if err := json.Unmarshal(outRaw, &gotTop); err != nil {
				t.Fatalf("parse output: %v", err)
			}

			// 1. Exact key set & order.
			if !slices.Equal(gotTop.keys(), wantTop.keys()) {
				t.Fatalf("keys = %v, want %v", gotTop.keys(), wantTop.keys())
			}

			// 2. Passthrough values and 3. computed numeric bars.
			verifyDecodeGoldenFields(t, tc, gotTop, wantTop, computedQty)

			// 4. Companion *_full.json file.
			if fullOutPath != "" {
				verifyDecodeFullGolden(t, goinferRoot, tc, fullOutPath, gotTop)
			}
		})
	}
}

func verifyDecodeGoldenFields(t *testing.T, tc goinferGoldenCase, gotTop, wantTop orderedObject, computedQty map[string]decodeQuantity) {
	t.Helper()
	const minCos = 0.99999

	for _, wf := range wantTop {
		gr, _ := gotTop.get(wf.Key)
		qty, isComputed := computedQty[wf.Key]
		if !isComputed {
			if !jsonValuesEqual(t, gr, wf.Raw) {
				t.Errorf("passthrough %q mismatch:\ngot:  %s\nwant: %s", wf.Key, string(gr), string(wf.Raw))
			}
			continue
		}

		switch qty {
		case dqtyArgmax, dqtyVocabSize, dqtyNNew:
			var g, w int
			if err := json.Unmarshal(gr, &g); err != nil {
				t.Fatalf("%s got: %v", wf.Key, err)
			}
			if err := json.Unmarshal(wf.Raw, &w); err != nil {
				t.Fatalf("%s want: %v", wf.Key, err)
			}
			if g != w {
				t.Errorf("%s = %d, want %d", wf.Key, g, w)
			}
		case dqtyContinuationIDs, dqtyAllArgmax:
			var g, w []int
			if err := json.Unmarshal(gr, &g); err != nil {
				t.Fatalf("%s got: %v", wf.Key, err)
			}
			if err := json.Unmarshal(wf.Raw, &w); err != nil {
				t.Fatalf("%s want: %v", wf.Key, err)
			}
			if !slices.Equal(g, w) {
				t.Errorf("%s = %v, want %v", wf.Key, g, w)
			}
		case dqtyAllLogits, dqtyPLEInputs:
			var g, w [][]float64
			if err := json.Unmarshal(gr, &g); err != nil {
				t.Fatalf("%s got: %v", wf.Key, err)
			}
			if err := json.Unmarshal(wf.Raw, &w); err != nil {
				t.Fatalf("%s want: %v", wf.Key, err)
			}
			if len(g) != len(w) {
				t.Fatalf("%s rows = %d, want %d", wf.Key, len(g), len(w))
			}
			minC, worstD := 1.0, 0.0
			for i := range w {
				if len(g[i]) != len(w[i]) {
					t.Fatalf("%s[%d] len = %d, want %d", wf.Key, i, len(g[i]), len(w[i]))
				}
				minC = min(minC, cosineSim(g[i], w[i]))
				worstD = max(worstD, maxAbs(g[i], w[i]))
			}
			t.Logf("%s: %s (%d rows) min_cos=%.10f max_abs_diff=%.3e", tc.name, wf.Key, len(w), minC, worstD)
			if worstD > tc.logitMaxDiff {
				t.Errorf("%s max_abs_diff = %.3e > %.1e (min_cos=%.10f)", wf.Key, worstD, tc.logitMaxDiff, minC)
			}
			if minC < minCos {
				t.Errorf("%s min_cos = %.10f < %.5f", wf.Key, minC, minCos)
			}
		case dqtyLastLogits:
			var g, w []float64
			if err := json.Unmarshal(gr, &g); err != nil {
				t.Fatalf("%s got: %v", wf.Key, err)
			}
			if err := json.Unmarshal(wf.Raw, &w); err != nil {
				t.Fatalf("%s want: %v", wf.Key, err)
			}
			if len(g) != len(w) {
				t.Fatalf("%s len = %d, want %d", wf.Key, len(g), len(w))
			}
			d := maxAbs(g, w)
			c := cosineSim(g, w)
			t.Logf("%s: last_logits cos=%.10f max_abs_diff=%.3e", tc.name, c, d)
			if d > tc.logitMaxDiff {
				t.Errorf("%s max_abs_diff = %.3e > %.1e (cos=%.10f)", wf.Key, d, tc.logitMaxDiff, c)
			}
			if c < minCos {
				t.Errorf("%s cosine = %.10f < %.5f", wf.Key, c, minCos)
			}
		case dqtyTopK, dqtySample:
			var g, w [][2]float64
			if err := json.Unmarshal(gr, &g); err != nil {
				t.Fatalf("%s got: %v", wf.Key, err)
			}
			if err := json.Unmarshal(wf.Raw, &w); err != nil {
				t.Fatalf("%s want: %v", wf.Key, err)
			}
			if len(g) != len(w) {
				t.Fatalf("%s len = %d, want %d", wf.Key, len(g), len(w))
			}
			var worst float64
			for i := range w {
				if int(g[i][0]) != int(w[i][0]) {
					t.Errorf("%s[%d] id = %d, want %d", wf.Key, i, int(g[i][0]), int(w[i][0]))
				}
				d := math.Abs(g[i][1] - w[i][1])
				worst = max(worst, d)
				if d > tc.logitMaxDiff {
					t.Errorf("%s[%d] id=%d diff = %.3e > %.1e", wf.Key, i, int(w[i][0]), d, tc.logitMaxDiff)
				}
			}
			t.Logf("%s: %s (%d entries) max_abs_diff=%.3e", tc.name, wf.Key, len(w), worst)
		case dqtyStats:
			var g, w decodeStats
			if err := json.Unmarshal(gr, &g); err != nil {
				t.Fatalf("%s got: %v", wf.Key, err)
			}
			if err := json.Unmarshal(wf.Raw, &w); err != nil {
				t.Fatalf("%s want: %v", wf.Key, err)
			}
			// Verify stats object key order too.
			var goObj, woObj orderedObject
			_ = json.Unmarshal(gr, &goObj)
			_ = json.Unmarshal(wf.Raw, &woObj)
			if !slices.Equal(goObj.keys(), woObj.keys()) {
				t.Errorf("stats keys = %v, want %v", goObj.keys(), woObj.keys())
			}
			if g.N != w.N {
				t.Errorf("stats.n = %d, want %d", g.N, w.N)
			}
			if d := math.Abs(g.Min - w.Min); d > tc.logitMaxDiff {
				t.Errorf("stats.min = %g, want %g (diff %.3e)", g.Min, w.Min, d)
			}
			if d := math.Abs(g.Max - w.Max); d > tc.logitMaxDiff {
				t.Errorf("stats.max = %g, want %g (diff %.3e)", g.Max, w.Max, d)
			}
			if tc.sumRelTol > 0 {
				if rel := math.Abs(g.Sum-w.Sum) / math.Abs(w.Sum); rel > tc.sumRelTol {
					t.Errorf("stats.sum = %g, want %g (rel %.3e > %.1e)", g.Sum, w.Sum, rel, tc.sumRelTol)
				}
				if rel := math.Abs(g.SumSq-w.SumSq) / math.Abs(w.SumSq); rel > tc.sumRelTol {
					t.Errorf("stats.sum_sq = %g, want %g (rel %.3e > %.1e)", g.SumSq, w.SumSq, rel, tc.sumRelTol)
				}
			} else {
				if d := math.Abs(g.Sum - w.Sum); d > 1e-3 {
					t.Errorf("stats.sum = %g, want %g (diff %.3e)", g.Sum, w.Sum, d)
				}
				if d := math.Abs(g.SumSq - w.SumSq); d > 1e-3 {
					t.Errorf("stats.sum_sq = %g, want %g (diff %.3e)", g.SumSq, w.SumSq, d)
				}
			}
		case dqtyScalarPositionLogitsCosin:
			var g, w float64
			if err := json.Unmarshal(gr, &g); err != nil {
				t.Fatalf("%s got: %v", wf.Key, err)
			}
			if err := json.Unmarshal(wf.Raw, &w); err != nil {
				t.Fatalf("%s want: %v", wf.Key, err)
			}
			if d := math.Abs(g - w); d > 1e-5 {
				t.Errorf("%s = %g, want %g (diff %.3e > 1e-5)", wf.Key, g, w, d)
			}
		default:
			t.Fatalf("unhandled quantity %q", qty)
		}
	}
}

func verifyDecodeFullGolden(t *testing.T, goinferRoot string, tc goinferGoldenCase, gotFullPath string, gotTop orderedObject) {
	t.Helper()
	gotRaw, err := os.ReadFile(gotFullPath)
	if err != nil {
		t.Fatalf("read generated full file: %v", err)
	}
	var gotObj orderedObject
	if err := json.Unmarshal(gotRaw, &gotObj); err != nil {
		t.Fatalf("parse generated full file: %v", err)
	}
	if !slices.Equal(gotObj.keys(), []string{"argmax", "logits"}) {
		t.Fatalf("full file keys = %v, want [argmax logits]", gotObj.keys())
	}
	var gotFull decodeFullGolden
	if err := json.Unmarshal(gotRaw, &gotFull); err != nil {
		t.Fatalf("decode generated full file: %v", err)
	}
	var gotArgmax, gotVocab int
	if raw, ok := gotTop.get("argmax"); ok {
		_ = json.Unmarshal(raw, &gotArgmax)
	}
	if raw, ok := gotTop.get("vocab_size"); ok {
		_ = json.Unmarshal(raw, &gotVocab)
	}
	if gotFull.Argmax != gotArgmax || len(gotFull.Logits) != gotVocab {
		t.Fatalf("full file mismatch vs summary: full(argmax=%d, len=%d) summary(argmax=%d, vocab=%d)",
			gotFull.Argmax, len(gotFull.Logits), gotArgmax, gotVocab)
	}

	wantFullPath := filepath.Join(goinferRoot, filepath.FromSlash(tc.fullRel))
	wantRaw, err := os.ReadFile(wantFullPath)
	if err != nil {
		// Some *_full.json files are gitignored and may not be present in goinfer's checkout.
		t.Logf("%s: goinfer %s absent on disk; verified generated full file shape against summary", tc.name, tc.fullRel)
		return
	}
	var wantObj orderedObject
	if err := json.Unmarshal(wantRaw, &wantObj); err != nil {
		t.Fatalf("parse %s: %v", wantFullPath, err)
	}
	if !slices.Equal(gotObj.keys(), wantObj.keys()) {
		t.Errorf("full file keys = %v, want %v", gotObj.keys(), wantObj.keys())
	}
	var wantFull decodeFullGolden
	if err := json.Unmarshal(wantRaw, &wantFull); err != nil {
		t.Fatalf("decode %s: %v", wantFullPath, err)
	}
	if gotFull.Argmax != wantFull.Argmax {
		t.Errorf("full argmax = %d, want %d", gotFull.Argmax, wantFull.Argmax)
	}
	if len(gotFull.Logits) != len(wantFull.Logits) {
		t.Fatalf("full len(logits) = %d, want %d", len(gotFull.Logits), len(wantFull.Logits))
	}
	d := maxAbs(gotFull.Logits, wantFull.Logits)
	c := cosineSim(gotFull.Logits, wantFull.Logits)
	t.Logf("%s: full logits cos=%.10f max_abs_diff=%.3e", tc.name, c, d)
	if d > tc.logitMaxDiff {
		t.Errorf("full logits max_abs_diff = %.3e > %.1e", d, tc.logitMaxDiff)
	}
	if c < 0.99999 {
		t.Errorf("full logits cosine = %.10f < 0.99999", c)
	}
}
