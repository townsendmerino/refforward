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
  anchored), plain MoE, bidirectional encoders and Model2Vec (C4a BERT / RoBERTa / XLM-R with mean, CLS, cross-encoder and SPLADE heads, plus BERT/XLM-R coverage anchors `bge-large`, `mxbai`, `arctic-m`, `paraphrase-ml`, `bge-m3`, and C4b Nomic-BERT, GTE, Nomic-MoE, and Model2Vec — done and anchored against aikit's goldens),
  Gemma 1–4, C5 classic LayerNorm / parallel-block decoders (`gpt2`, `cohere`,
  `cohere2` — done and anchored), MLA (DeepSeek / Kimi),
  hybrid recurrent/SSM (LFM2, Mamba-2, DeltaNet, KDA), and vision / audio towers. Each
  family ships with its own HF anchor golden.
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
     olmo3) store `ids`, `argmax`, `top_k`, `sample` and `stats`, with full logits in a
     separate gitignored `*_full.json`; tiny text goldens also carry a `config` block. The
     CLI writes only the `prompt_ids`/`last_logits`/`continuation_ids` schema, so it needs a
     second output mode before those families can switch.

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
