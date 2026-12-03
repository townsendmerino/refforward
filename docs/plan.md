# refforward plan

`refforward` is a pure-Go, float64 reference forward pass for Hugging Face safetensors
checkpoints. It serves as an independent parity oracle for `goinfer` (LLM inference) and
`aikit` (embedding, retrieval, and vision encoders), replacing most of their PyTorch/HF
golden-generation scripts while keeping PyTorch as the root of trust via one anchor test
per architecture.

## Five load-bearing rules

1. **Standard library only.** `go.mod` has no `require` directives. Never import `goinfer`,
   `aikit`, or any third-party module.
2. **Own weight reader.** Read single-file and sharded safetensors (`F32`, `BF16`, `F16`)
   with `refforward`'s own validated reader. No GGUF.
3. **Naive float64 math.** Textbook attention, MLP, norms, and RoPE in plain loops, in
   `float64`. No SIMD, no assembly, no tiling, no concurrency tricks. Readability doubles
   as an executable spec for each architecture.
4. **Anchored.** An architecture is trusted only after a committed test reproduces an HF
   golden (argmax, continuation IDs, and last-token logits within tolerance).
5. **Guarded.** A test fails if `go.mod` gains a `require` or any non-test `.go` file
   imports a package outside the Go standard library or this module.

## Phases

- **Phase 0 — Cluster survey (`docs/phase0-clusters.md`).** Inventory every Python script
  in `goinfer/scripts/` (importing `torch`, `transformers`, `safetensors`, or `numpy`) and
  `aikit/scripts/oracle/`. Classify each as `forward-oracle`, `weight-space`, or `probe`,
  group the forward architectures by shared math primitives, and order Phase 2 cheapest first.
- **Phase 1 — Llama cluster.** Implement `safetensors/`, `config/`, `forward/`, and
  `cmd/refforward/` for the baseline decoder (`llama`, `qwen2`, `mistral` without sliding
  window), guarded by boundary tests, reader/dtype unit tests, and anchored against the
  committed `testdata/llama-tiny/` checkpoint and `testdata/llama_tiny_text_golden.json`.
- **Phase 2 — Expand by cluster.** Add reusable primitives and architecture families in
  ascending cost order from `docs/phase0-clusters.md`: C1 (`llama`, `qwen2`, `mistral`,
  `phi3`, `internlm2`, `internlm3`, dense `granite` — done and anchored), C2 dense GQA
  variants (`mistral` sliding window, `smollm3`, `ministral3`, `olmo3`, `qwen3`,
  `spark2_5`, and the text decoders of `glm_ocr`, `qwen2_5_vl`, `qwen3_vl` — done and
  anchored), C3 sparse MoE decoders (`mixtral`, `qwen3_moe`, `glm4_moe`, `flint`,
  `llama4` text, and `laguna` — done and anchored; `qwen2_moe` implemented with synthetic
  tests, not yet anchored against a committed HF golden), bidirectional encoders and Model2Vec (C4a BERT / RoBERTa / XLM-R with mean, CLS, cross-encoder and SPLADE heads, plus BERT/XLM-R coverage anchors `bge-large`, `mxbai`, `arctic-m`, `paraphrase-ml`, `bge-m3`, and C4b Nomic-BERT, GTE, Nomic-MoE, and Model2Vec — done and anchored against aikit's goldens),
  C5 classic LayerNorm / parallel-block decoders (`gpt2`, `cohere`,
  `cohere2` — done and anchored), C6 Gemma 1–4 and EmbeddingGemma 2 (`gemma`, `gemma2`,
  `gemma3` text, `gemma4` text dense / MoE / K=V / E-model PLE & KV-sharing, and
  `embedding_gemma2` bidirectional text encoder — done and anchored), C7 Multi-head Latent
  Attention (`deepseek_v3` and `kimi_k2` — done and anchored; `deepseek_v2` implemented with
  synthetic tests, not yet anchored against a committed HF golden), C8 hybrid recurrent/SSM
  (`lfm2` short-convolution + attention, `granitemoehybrid` and `nemotron_h` Mamba-2 hybrids —
  done and anchored; DeltaNet, KDA, looped ahead), and vision / audio towers. Each family ships
  with its own HF anchor golden.
  (`lfm2` short-convolution + attention, and Gated DeltaNet `qwen3_next`, `qwen3_5`,
  `qwen3_5_moe`, `olmo_hybrid` — done and anchored; Mamba-2, KDA, looped
  ahead), and vision / audio towers. Each family ships with its own HF anchor golden.
  (`lfm2` short-convolution + attention — done and anchored; Mamba-2, DeltaNet, KDA, looped
  ahead), vision / audio towers, and C11 auxiliary heads and speculative drafters in package
  `heads` (`dflash`, `dspark`, `clef`, `jev` — implemented with synthetic tests, committed
  fixtures, and opt-in real/backbone-hidden anchors; released drafter and 9B decision-model
  checkpoints are not on this machine and `qwen3_5` backbone integration waits on C8 DeltaNet).
  Each family ships with its own HF anchor golden.
  (`lfm2` short-convolution + attention — done and anchored; Mamba-2, DeltaNet, KDA, looped
  ahead), C9 vision encoders & projectors (package `vision`: `siglip`, `siglip2_naflex`,
  `pixtral` tower & projector, `lfm2_vl` projector — done and anchored; Qwen2.5-VL, Qwen3-VL /
  3.5, GLM-OCR, and Gemma 4 vision towers ahead), and audio towers. Each family ships with its own HF anchor golden.
  (`lfm2` short-convolution + attention — done and anchored; `bailing_hybrid` Kimi Delta
  Attention + MLA — done and anchored against its hand-assembled oracle and fla's
  `naive_recurrent_kda`; Mamba-2, DeltaNet, looped ahead), and vision / audio towers. Each family ships with its own HF anchor golden.
  `pixtral` tower & projector, `lfm2_vl` projector, `qwen2_5_vl` tower, `qwen3_vl` / `qwen3_5`
  tower, `glm_ocr` tower, and `gemma4` vision tower & multimodal embedder — done and anchored), and audio towers. Each family ships with its own HF anchor golden.
  (`lfm2` short-convolution + attention — done and anchored; Mamba-2, DeltaNet, KDA, looped
  ahead), vision towers, and C10 audio encoders / ASR (package `audio`: `whisper`
  encoder, decoder, and greedy continuation; `voxtral` audio encoder and multimodal
  projector; `qwen3_asr` audio encoder and multimodal projector; and `gemma4_audio`
  conformer audio tower and multimodal embedder — done, anchored on `whisper-tiny-rand`,
  `qwen3asr-tiny`, and `gemma4-audio-tiny`, with `voxtral-tiny` verified against HF
  float64 outside the suite because its golden stores raw PCM rather than log-mel
  features; e2e VL composition ahead). Each family ships with its own HF anchor golden.
- **Phase 3 — Consumer cutover.** Switch `goinfer` and `aikit` golden generation over to
  `refforward` one family at a time. Before swapping any golden, verify the Go oracle and
  the existing Python oracle agree within tolerance on the same checkpoint and prompt.
  Delete the Python generator in the same consumer commit that switches to `refforward`.

  The first cutover is Qwen2.5-0.5B in goinfer (`scripts/pin_qwen2_real.sh`, refforward
  v0.1.0). goinfer's parity policy (`docs/parity-coverage-policy.md`, "Derived references")
  states when a refforward golden counts as release-gate evidence: the pinned version anchors
  the architecture against HF, at least one of that architecture's anchors is a released
  checkpoint, and the version is pinned in the consumer's regeneration script. The consumer's
  `method` field keeps describing how it compared; its `reference` names refforward and the
  anchor.

  The first aikit cutover is all-MiniLM-L6-v2 (refforward v0.4.0, `refforward encode`). aikit
  allows no shell under `scripts/`, so its golden is regenerated by a `//go:generate` directive
  beside the test that reads it, and a committed inputs file holds each case's text and token ids
  (refforward has no tokenizer). That pattern needs no script file and suits any consumer.
  `refforward encode` is now generalized for all 16 aikit encoder goldens (dense BERT / RoBERTa /
  XLM-R / Nomic-BERT / GTE / Nomic-MoE embeddings, bare XLM-R hidden states, cross-encoder scores,
  SPLADE sparse expansions, and CodeRankEmbed raw CLS + norm) via `meta` / `ids_field` passthrough,
  order-preserving JSON output, `meta` validation against checkpoint config, and `-emit`
  `name=quantity` selection, while keeping v0.4.0's no-`meta` MiniLM output byte-identical.

  goinfer's tiny-fixture and real-checkpoint goldens for C1, C2, C3 and C5 (25 goldens) moved to
  `refforward decode` in the same pattern. refforward itself contains no Python: `docs/anchors.md`
  names, for every HF golden in `testdata/`, the script and the goinfer or aikit commit that produced
  it. Those scripts are needed only to anchor a new family, change a frozen fixture, or re-check the
  reference itself.

  Two things must be settled before the rest of the families switch:

  1. **Tiny-fixture scripts do two jobs.** Most `pin_*_tiny.py` scripts build the random
     checkpoint (`torch.manual_seed`, `save_pretrained`) as well as computing its golden.
     refforward only does the second. **Decided 2026-12-01: the existing tiny fixtures are
     frozen.** A cutover keeps the fixture's checkpoint as committed and moves only golden
     generation to refforward; the fixture-building half of the script moves to an anchor-side
     script that is run only when a fixture itself must change. A Go fixture writer was
     rejected: it would produce different random weights from PyTorch's, so every fixture it
     wrote would need a new HF anchor.
  2. **goinfer has a second golden schema.** Several families (granite, smollm3, ministral3,
     olmo3, mixtral, qwen3moe, gpt2) store `ids`, `argmax`, `argmax_token`, `top_k`, `sample` and
     `stats`, with full logits in a separate gitignored `*_full.json`; tiny text goldens also
     carry a `config` block and varied passthrough fields. **Done:** `refforward decode` reads a
     committed inputs JSON file (`meta`, optional `ids_field`, `sample_ids`, `expect_argmax`,
     `expect_continuation_ids`, `key_order`), validates known checkpoint-shape fields in `meta`
     against `config.json`, refuses to pass through non-empty tokenizer-derived strings
     (`argmax_token`, `continuation_text`) unless the computed token IDs match the expected IDs,
     emits any `-emit name=quantity` combination (`argmax`, `vocab_size`, `last_logits`, `n_new`,
     `continuation_ids`, `stats`, `top_k`, `sample`, `scalar_position_logits_cosine`,
     `all_argmax`, `all_logits`, `ple_inputs`), preserves
     exact key order, and writes the optional `-full-out` companion file, while leaving the
     no-subcommand CLI output unchanged. This covers 44 of 46 anchored goinfer decoder goldens
     (including M-RoPE `glm_ocr_tiny_mrope`, `gpt2_forward`, `qwen3_real`, 10 Gemma 1–4 decoder
     goldens, one of them the released Gemma 3 270M, `deepseek_tiny_text` / `kimi_tiny_text`,
     `lfm2_tiny_text` / `lfm2_real`, `granite_tiny_text`, and `nemotron_tiny_text` /
     `nemotron3nano_tiny_text`); only the
     no-subcommand CLI output unchanged. This covers 42 of 44 anchored goinfer decoder goldens
     (including M-RoPE `glm_ocr_tiny_mrope`, `gpt2_forward`, `qwen3_real`, 10 Gemma 1–4 decoder
     goldens, one of them the released Gemma 3 270M, `deepseek_tiny_text` / `kimi_tiny_text`,
     `lfm2_tiny_text` / `lfm2_real`, and `bailing_hybrid_forward`); only the
     standalone `glm_ocr_rope` op golden (no checkpoint/forward) and `flint_tiny`'s embedded
     no-subcommand CLI output unchanged. This covers 46 of 49 anchored goinfer decoder goldens
     (including M-RoPE `glm_ocr_tiny_mrope`, `gpt2_forward`, `qwen3_real`, 10 Gemma 1–4 decoder
     goldens, one of them the released Gemma 3 270M, `deepseek_tiny_text` / `kimi_tiny_text`,
     `lfm2_tiny_text` / `lfm2_real`, `qwen3next_tiny_text` / `qwen35_forward` /
     `qwen3_5_tiny_text` / `qwen3_5_moe_tiny_text`, and `olmo_hybrid_forward`); only the
     standalone `glm_ocr_rope` op golden (no checkpoint/forward), the standalone `qwen35_deltanet`
     single-layer op golden, and `flint_tiny`'s embedded
     `window_513` config-override multi-checkpoint section remain outside single-prompt decode.

  **Vision towers and multimodal projectors (`refforward vision`):** follows the same
  `{"meta": {...}, "tiles"?: ..., "floats"?: ..., "grid_field"?: ..., "key_order"?: [...]}` inputs
  convention with `-ckpt`, optional `-kind` (auto-detected from `config.json`), `-emit name=quantity`,
  exact top-level and nested key-order preservation, `meta` validation against checkpoint config, and
  embedded JSON `weights` fallback for projectors whose tiny fixtures carry weights in JSON rather
  than safetensors (`pixtral_projector`, `lfm2vl_projector`). It covers all 11 tracked tiny vision
  tower and projector goldens in goinfer (`siglip` both copies, `siglip2_naflex`, `pixtral` tower &
  projector, `lfm2_vl` projector, `qwen2_5_vl`, `qwen3_5`, `qwen3_vl` DeepStack, `glm_ocr`, and
  `gemma4`), plus opt-in coverage for the two tracked real Gemma 4 vision goldens when their
  checkpoints are present; processor/tokenizer layout goldens (`lfm2vl_layout_golden.json`) stay
  outside `refforward`.

  **Audio towers, Whisper encoder/decoder, and audio+text goldens (`refforward audio`):** follows
  the same `-ckpt`, optional `-kind` (auto-detected from `config.json`), `-inputs`, `-out`, `-emit
  name=quantity`, and `meta` validation conventions, accepting either JSON/gzip inputs for JSON
  goldens (`gemma4_audio`) or a ZIP inputs archive (`inputs.json` plus binary/JSON input and
  passthrough members; optional `-enc-zip` for `whisper_decoder`) to write deterministic
  deflate-compressed ZIP containers with exact member ordering, raw little-endian float32 tensors,
  and order-preserving `meta.json`. It covers all four tracked reproducible audio goldens in goinfer
  (`whisper-tiny-rand/golden.zip`, `whisper-tiny-rand/dec_golden.zip`, `qwen3asr-tiny/golden.zip`
  including its text and audio-spliced decoder members, and `gemma4-audio-tiny/golden.json.gz`),
  plus `-kind voxtral` when pre-extracted log-mel windows are supplied; goldens that store only raw
  PCM/WAV audio without log-mel features (`voxtral-tiny/golden.zip`, `embeddinggemma2-audio`),
  Whisper timestamp/policy `generate()` goldens (`whisper-tiny-ts/*`), feature-extractor/tokenizer
  probes, and real-checkpoint goldens whose weights or `.f32` tensors are not tracked stay outside
  `refforward`.

  **Auxiliary heads and speculative block drafters (`refforward head`):** follows the same `-ckpt`,
  optional `-kind` (`clef`, `jev`, `dflash`, `dspark`; auto-detected from `-ckpt`), `-inputs`,
  `-out`, `-emit name=quantity`, `meta` validation, and exact top-level/per-item key-order
  preservation conventions, adding `-backbone` (post-final-norm hidden states and `lm_head` row
  lookup on `forward.Model`, with unmerged PEFT LoRA attachment via `-adapter` or `adapter_subfolder`
  for `jev`, or target `lm_head.weight` for `dflash`), `-ref-in` (precomputed `.safetensors` or
  `<tag>.hidden.f32`/`<tag>.rows.f32` directory), and `-ref-out` (companion deterministic F32
  `.safetensors` or binary `.f32` directory). It covers both tracked tiny head goldens in goinfer
  end to end (`internal/clef/testdata/tiny/golden.json` and `testdata/decisions/head_tiny_golden.json`,
  worst diff `1.60e-6` and `2.58e-6`, cosine `1.0000000000`), plus opt-in regeneration for
  `dflash_qwen3_4b_golden.json` + `_ref.safetensors`, `dspark_qwen3_4b_golden.json` +
  `_ref.safetensors`, and isolated `clef-flash` head directories when their released checkpoints
  are present; released 9B full-corpus goldens (`pin_clef_d10.py`, `pin_clef_mq.py`,
  `pin_decisions_d0.py`) and untracked real-head directories (`pin_clef_head_synthetic.py`,
  `build_clef_head_golden.py`) whose checkpoints are absent stay skipped on this machine.

## Open question: HF anchor precision (`f32` vs `bf16`)

Real checkpoints are distributed in `bf16` (or `f16`), while tiny synthetic fixtures are
saved in `f32`. When generating an HF anchor golden on CPU:

- **Recommend `f32` wherever RAM permits.** Loading `bf16` weights and upcasting to `f32`
  in PyTorch avoids `bf16` matmul/accumulation rounding noise (~1e-2 drift across layers),
  so `refforward`'s `float64` forward matches HF `f32` to ~1e-6 (cosine >= 0.999999) and
  catches subtle math bugs (wrong epsilon, transposed norm, off-by-one RoPE) immediately.
- **Accept `bf16` anchors only for checkpoints too large to upcast on available RAM**
  (e.g., 14B–80B models where HF runs in `bf16` or streamed/offloaded). For those, anchor
  the architecture's math tightly on a tiny `f32` fixture first, and treat the real `bf16`
  golden as a looser scale/weight-wiring gate.

## Deliberate choices

- **No KV cache.** Each greedy continuation step re-runs the full sequence from position 0,
  matching the Python oracles (`use_cache=False`). A KV cache would save roughly `n_new`× the
  work, but adds mutable cross-step state that a reference implementation should not carry.
  Revisit only if golden generation time becomes a real constraint.
- **Bit-identical memory and speed choices.** To run real multi-GB checkpoints without changing
  any output bit (guarded by the pinned SHA-256 bit-identity test):
  1. **On-the-fly dtype conversion.** Weight matrices stay in their stored `BF16`/`F16`/`F32`
     bytes and convert one row at a time into a reusable `float64` buffer during matvec
     (`BF16`/`F16`/`F32` → `float64` is exact); embedding lookup converts only the rows for
     the tokens used.
  2. **Row-parallel batched matmul.** `linearBatch` splits output rows into contiguous blocks
     across `runtime.GOMAXPROCS(0)` workers, decoding each weight row once into a worker's
     buffer and dotting it against every sequence position in sequential index order.
  3. **Read-only memory mapping.** On darwin and linux, safetensors files are mapped read-only
     with `syscall.Mmap` (falling back to reading into memory elsewhere) so tensor views point
     directly into the mapping and the OS pages weights on demand.
- **Identical output bits on every architecture.** Goldens must not drift between arm64 and
  amd64 (or across harmless refactors that change compiler instruction selection). Two rules
  guarantee bit-identical IEEE-754 `float64` results everywhere:
  1. **No FMA fusion.** Every floating-point product feeding `+`, `-`, `+=`, or `-=` is wrapped
     in an explicit `float64(...)` conversion so the Go compiler rounds the product instead of
     fusing multiply-add instructions on architectures with FMA (such as arm64).
  2. **Own transcendental functions (`internal/fmath`).** Every non-exact transcendental call
     (`Exp`, `Log`, `Sin`, `Cos`, `Pow`, `Erf`) goes through `internal/fmath`, which ports the
     Go standard library's pure-Go implementations without FMA fusion and without
     architecture-specific assembly. Exact operations (`math.Sqrt`, `Abs`, `Floor`, `Ceil`,
     `Trunc`, `Float*bits`/`frombits`, `Frexp`, `Ldexp`, `Modf`, `Copysign`, `Signbit`,
     `IsNaN`, `IsInf`, `Inf`, `NaN`) stay on `math`.
  Enforced by `TestArchFreeMathGuards` (`ExactMathAllowlist` and `NoUnwrappedFloatProduct` in
  `archfree_test.go`), `internal/fmath`'s accuracy and sweep-hash tests
  (`internal/fmath/fmath_test.go`), and the single cross-architecture pinned hash in
  `TestAnchorLlamaTinyBitIdentity` (`forward/llama_test.go`).
