# Where the anchor goldens came from

refforward's anchor tests compare its output with Hugging Face reference goldens committed in
`testdata/`. Those goldens, and the tiny random checkpoints beside them, were produced by Python scripts
(PyTorch and transformers) in goinfer and aikit. refforward contains no Python: the tests need only the
committed data, and changing refforward's math re-runs the anchor tests against the same goldens.

A script is needed again only to anchor a new family, to change a fixture, or to re-check the
reference itself (for example after a transformers fix). The fixtures are frozen, and a rebuilt
fixture is not byte-identical anyway (the scripts depend on the torch and transformers versions), so
a new or changed fixture also needs a new golden. Each script survives in its repository's history at
the commit given here: `git show <commit>:<path>`.

## Decoder goldens (from goinfer)

| golden in `testdata/` | script | goinfer commit |
|---|---|---|
| `llama_tiny_text_golden.json` (+ `llama-tiny/`) | `scripts/pin_llama_tiny.py` | `c14d53cef` |
| `phi3_tiny_text_golden.json` (+ `phi3-tiny/`) | `scripts/pin_phi3_tiny.py` | `c14d53cef` |
| `internlm2_tiny_text_golden.json` (+ `internlm2-tiny/`) | `scripts/pin_internlm2_tiny.py` | `c14d53cef` |
| `internlm3_tiny_text_golden.json` (+ `internlm3-tiny/`) | `scripts/pin_internlm3_tiny.py` | `c14d53cef` |
| `granite_dense_forward_golden.json`, `_full.json` (+ `granite-dense-tiny/`) | `scripts/pin_granite_dense_tiny.py` | `c14d53cef` |
| `mistral_tiny_window_golden.json` (+ `mistral-tiny-window/`) | `scripts/pin_mistral_tiny_window.py` | `c14d53cef` |
| `smollm3_forward_golden.json`, `_full.json` (+ `smollm3-tiny/`) | `scripts/pin_smollm3_tiny.py` | `c14d53cef` |
| `ministral3_forward_golden.json`, `_full.json` (+ `ministral3-tiny/`) | `scripts/pin_ministral3_tiny.py` | `c14d53cef` |
| `olmo3_forward_golden.json`, `_full.json` (+ `olmo3-tiny/`) | `scripts/pin_olmo3_tiny.py` | `c14d53cef` |
| `spark2_5_tiny_text_golden.json` (+ `spark2-5-tiny/`) | `scripts/pin_spark2_5_tiny.py` (needs transformers 4.57.1 exactly) | `c14d53cef` |
| `qwen25vl_tiny_text_golden.json` (+ `qwen25vl-tiny/`) | `scripts/pin_qwen25vl_tiny.py` | `c14d53cef` |
| `qwen3vl_tiny_text_golden.json` (+ `qwen3vl-tiny/`) | `scripts/pin_qwen3vl_tiny.py` | `c14d53cef` |
| `cohere_tiny_golden.json` (+ `cohere-tiny/`) | `scripts/pin_cohere_tiny.py` | `c14d53cef` |
| `cohere2_tiny_golden.json` (+ `cohere2-tiny/`) | `scripts/pin_cohere2_tiny.py` | `c14d53cef` |
| `mixtral_forward_golden.json` (+ `mixtral-tiny/`) | `scripts/pin_mixtral_tiny.py` | `c14d53cef` |
| `qwen3moe_forward_golden.json`, `_full.json` (+ `qwen3moe-tiny/`) | `scripts/pin_qwen3moe_tiny.py` | `c14d53cef` |
| `qwen3moe_k3_forward_golden.json` (+ `qwen3moe-tiny-k3/`) | `scripts/pin_qwen3moe_tiny_k3.py` | `c14d53cef` |
| `glm_tiny_text_golden.json` (+ `glm-tiny/`) | `scripts/pin_glm_tiny.py` | `c14d53cef` |
| `glm_tiny_bias_text_golden.json` (+ `glm-tiny-bias/`) | `scripts/pin_glm_tiny_bias.py` | `c14d53cef` |
| `llama4_tiny_text_golden.json` (+ `llama4-tiny/`) | `scripts/pin_llama4_tiny.py` | `c14d53cef` |
| `laguna_{m1,xs2,xs21}_tiny_text_golden.json` (+ `laguna-*-tiny/`) | `scripts/pin_laguna_tiny.py` | `c14d53cef` |
| `flint_tiny_golden.json` (+ `flint-tiny/`) | `scripts/pin_flint_tiny.py` (still in goinfer) | `c14d53cef` |
| `glm_ocr_tiny_golden.json`, `glm_ocr_tiny_mrope_golden.json`, `glm_ocr_rope_golden.json` (+ `glm-ocr-tiny/`) | `scripts/pin_glm_ocr_tiny.py` (still in goinfer) | `c14d53cef` |
| `qwen3_real_golden.json.gz` (Qwen3-1.7B) | `scripts/pin_qwen3_real.py` | `c14d53cef` |
| `gpt2_forward_golden.json`, `_full.json` (GPT-2 124M) | `scripts/pin_gpt2_real.py` | `c14d53cef` |
| `qwen2_real_golden.json.gz` (Qwen2.5-0.5B-Instruct) | `scripts/pin_qwen2_real.py` | `bdc6a3264` |
| `gemma1_forward_golden.json`, `_full.json` (+ `gemma1-tiny/`) | `scripts/pin_gemma_tiny.py` | `c14d53cef` |
| `gemma2_forward_golden.json`, `_full.json` (+ `gemma2-tiny/`) | `scripts/pin_gemma_tiny.py` | `c14d53cef` |
| `gemma2-hd_forward_golden.json`, `_full.json` (+ `gemma2-hd-tiny/`) | `scripts/pin_gemma_tiny.py` | `c14d53cef` |
| `gemma3_vl_tiny_text_golden.json` (+ `gemma3-vl-tiny/`) | `scripts/pin_gemma3_vl_tiny.py` | `c14d53cef` |
| `gemma_forward_golden.json` (google/gemma-3-270m, opt-in) | `scripts/pin_gemma_forward.py` | aikit `57673f2` |
| `gemma4_moe_kv_forward_golden.json` (+ `gemma4-moe-kv-tiny/`) | `scripts/pin_gemma4_moe_kv_forward.py` | `c14d53cef` |
| `gemma4_moe_ffn_golden.json` (uses `gemma4-moe-kv-tiny/`) | `scripts/pin_gemma4_moe_ffn.py` | `c14d53cef` |
| `gemma4_dense_twogeom_golden.json` (checkpoint gitignored in goinfer `testdata/gemma4-dense-twogeom-tiny/`) | `scripts/pin_gemma4_dense_twogeom.py` | `c14d53cef` |
| `gemma4_moe_forward_golden.json` (checkpoint gitignored in goinfer `testdata/gemma4-moe-tiny/`) | `scripts/pin_gemma4_moe_forward.py` | `c14d53cef` |
| `gemma4_vl_bidir_tiny_text_golden.json` (checkpoint gitignored in goinfer `testdata/gemma4-vl-bidir-tiny/`) | `scripts/pin_gemma4_vl_bidir_tiny.py` | `c14d53cef` |
| `gemma4_emodel_tiny_golden.json` (checkpoint gitignored in goinfer `testdata/gemma4-emodel-tiny/`) | `scripts/pin_gemma4_emodel_tiny.py` | `c14d53cef` |
| `embeddinggemma2-tiny/golden.json` (+ `embeddinggemma2-tiny/`) | `scripts/pin_embeddinggemma2_tiny.py` | `c14d53cef` |
| `deepseek_tiny_text_golden.json` (+ `deepseek-tiny/`) | `scripts/pin_deepseek_tiny.py` | `c14d53cef` |
| `kimi_tiny_text_golden.json` (checkpoint gitignored in goinfer `testdata/kimi-tiny/`) | `scripts/pin_kimi_tiny.py` | `c14d53cef` |
| `lfm2_tiny_text_golden.json` (+ `lfm2-tiny/`) | `scripts/pin_lfm2_tiny.py` | `c14d53cef` |
| `lfm2_real_golden.json.gz` (LFM2.5-2.6B, opt-in) | `scripts/pin_lfm2_real.py` | `c14d53cef` |

### EmbeddingGemma 2 bars

`embeddinggemma2-tiny/golden.json` holds float32 layer states, so its anchor allows 1e-4 per layer and 4e-5 on
`last_hidden_state` instead of 1e-5. The reason is the golden's own rounding, checked with transformers 5.19.0 and
torch 2.14.0 (the versions that wrote it) on the committed weights. The float32 run reproduces the golden exactly.
The same modelling code with its float32 casts (RMSNorm, RoPE, softmax) raised to float64 gives:

| compared | worst layer state | worst `last_hidden_state` |
|---|---|---|
| HF float64 vs golden | 7.82e-5 | 3.092e-5 |
| refforward vs golden | 7.82e-5 | 3.092e-5 |
| refforward vs HF float64 | 1.4e-13 | 3.7e-14 |

### Gemma 3 270M bar

The released `google/gemma-3-270m` has logits of magnitude 21, and its float32 golden is held to 2e-5 instead of 1e-5.
HF's modelling code (transformers 5.19.0) with its float32 casts raised to float64 is 1.08e-5 from the golden at worst,
the same distance as refforward, and agrees with refforward to 5.7e-14.

### MLA options with no committed golden

`deepseek-tiny` and `kimi-tiny` cover DeepSeek V3 with a q-LoRA bottleneck, interleaved RoPE and no YaRN. Everything else,
including all of `deepseek_v2`, has synthetic tests and no committed HF golden. It was also compared once, outside the test
suite, with HF's modelling code (transformers 5.16.1) run in float64 on random 3-layer models: V2 with direct q,
group-limited routing, YaRN with equal and unequal `mscale`/`mscale_all_dim`, and `attention_bias`; V3 with direct q,
`rope_interleave=false`, the same two YaRN cases, `norm_topk_prob=false` and `attention_bias`. All 11 agree with refforward
to 1.8e-14 on the last-token logits.

### LFM2 options with no committed golden

`lfm2-tiny` has kernel 3, no convolution bias, a verbatim MLP width and a tied head. The other options have synthetic tests
and no committed HF golden. They were also compared once, outside the test suite, with HF's modelling code (transformers
5.16.1) run in float64 on random 5-layer models, at prompt lengths 2 (shorter than the kernel) and 12: `conv_bias`,
`conv_L_cache` 1 and 5, the auto-adjusted MLP width, an untied head, `full_attn_idxs`, all-convolution layers and another
`norm_eps`. All agree with refforward to 3.0e-14 on the last-token logits. An explicit null `block_ffn_dim_multiplier` is
covered by the synthetic test only: that transformers version's config refuses it.

### LFM2.5-2.6B bar

The released LFM2.5-2.6B (logits up to 19.6, 30 layers, bf16 weights) is held to 5e-5 instead of 1e-5. On the 5-token prompt
of `lfm2_real_golden.json.gz`, HF transformers 5.12.0 with its float32 casts raised to float64 is 3.736e-5 from the golden at
worst, the same distance as refforward, and agrees with refforward to 2.3e-13. A second float32 run of HF on another
machine is 3.5e-5 from the golden, so that much is float32 noise in the golden itself. The argmax and all 8 continuation
ids match.

## Encoder goldens (from aikit, in `testdata/aikit/`)

| golden | script | aikit commit |
|---|---|---|
| `minilm_golden.json` | `scripts/oracle/pin_minilm.py` | `e07fe4b` |
| `bge_golden.json` | `scripts/oracle/pin_bge.py` | `6dc1183` |
| `crossencoder_golden.json` | `scripts/oracle/pin_crossencoder.py` | `6dc1183` |
| `splade_golden.json` | `scripts/oracle/pin_splade.py` | `6dc1183` |
| `e5_golden.json` | `scripts/oracle/pin_e5.py` | `6dc1183` |
| `xlmr_golden.json` | `scripts/oracle/pin_xlmr.py` | `6dc1183` |
| `granite_golden.json` | `scripts/oracle/pin_granite.py` | `6dc1183` |
| `nomic_embed_golden.json` | `scripts/oracle/pin_nomic_embed.py` | `6dc1183` |
| `encoder_golden.json` (CodeRankEmbed) | `scripts/oracle/pin_encoder.py` | `6dc1183` |
| `gte_golden.json` | `scripts/oracle/pin_gte.py` | `6dc1183` |
| `nomic_moe_golden.json` | `scripts/oracle/pin_nomic_moe.py` | `6dc1183` |
| `bge_large_golden.json`, `mxbai_golden.json`, `arctic_golden.json`, `paraphrase_ml_golden.json` | `scripts/oracle/pin_coverage.py` | `6dc1183` |
| `bge_m3_golden.json` | `scripts/oracle/pin_bge_m3.py` (its forward half; the tokenizer half is still in aikit) | `6dc1183` |
| `potion_code_golden.json` (aikit's `testdata/golden.json`) | `scripts/oracle/pin_inference.py` (still in aikit) | `6dc1183` |
| `retrieval_model_golden.json` | `scripts/oracle/pin_retrieval.py` (still in aikit) | `6dc1183` |

## Audio goldens (from goinfer, package `audio`)

| golden in `testdata/` | script | goinfer commit |
|---|---|---|
| `whisper-tiny-rand/golden.zip` (+ `whisper-tiny-rand/`) | `scripts/pin_whisper_tiny.py` | `c14d53cef` |
| `whisper-tiny-rand/dec_golden.zip` (uses `whisper-tiny-rand/`) | `scripts/pin_whisper_decoder_tiny.py` | `c14d53cef` |
| `voxtral-tiny/` (checkpoint + `golden.zip`; see note below) | `scripts/pin_voxtral_tiny.py` | `c14d53cef` |
| `qwen3asr-tiny/golden.zip` (+ `qwen3asr-tiny/`) | `scripts/pin_qwen3asr_tiny.py` | `c14d53cef` |
| `gemma4-audio-tiny/golden.json.gz` (+ `gemma4-audio-tiny/`) | `scripts/pin_gemma4_audio_tiny.py` | `c14d53cef` |

### Whisper (`whisper-tiny-rand`) float32 golden noise and HF float64 comparison

`whisper-tiny-rand/golden.zip` and `dec_golden.zip` hold float32 tensors generated with high
attention projection gains (`gain=5.0` on `q_proj`/`k_proj`, `gain=3.0` on `conv`/`fc1`) over
1,500 encoder frames. Checked against HF transformers 5.16.1 run in float64 on the committed
weights:

| compared | `clip6s5` enc | `clip25s` enc | `clip6s5` dec | `clip25s` dec |
|---|---|---|---|---|
| HF float64 vs golden | `1.909e-5` | `1.159e-4` | `2.590e-5` | `2.478e-5` |
| refforward vs golden | `1.909e-5` | `1.159e-4` | `2.590e-5` | `2.478e-5` |
| refforward vs HF float64 | `2.665e-14` | `5.773e-14` | `5.329e-14` | `4.019e-14` |

Cosine similarity against the goldens is >= `0.999999999997` on all four tensors, and all 12
greedy continuation IDs match identically (both from golden encoder outputs and end-to-end from
log-mel inputs). Eight additional random small Whisper configs (untied `proj_out`, `gelu_new`,
`quick_gelu`, `silu`, `relu`, `scale_embedding=true`, asymmetric encoder/decoder layers and
heads) were also compared once outside the test suite against HF transformers 5.16.1 in
float64; worst max abs diff is `4.330e-15` (encoder) and `8.882e-15` (decoder).

### Voxtral (`voxtral-tiny`) and HF float64 comparison

`voxtral-tiny/golden.zip` stores raw 16-bit PCM clips (`clip6s.pcm16`, `clip35s.pcm16`) rather
than log-mel features, so it is not anchored directly inside `go test` (refforward has no mel
feature extractor). Outside the test suite, extracting features with HF's
`WhisperFeatureExtractor(feature_size=128)` and running transformers 5.16.1 in float64 gives:

- `voxtral-tiny/clip6s`: refforward vs HF float64 `1.039e-13`; vs `golden.zip` embeds cosine
  `0.999999999972`, max abs diff `5.531e-4` (identical to HF float64 vs golden, `5.531e-4`).
- `voxtral-tiny/clip35s` (2 windows, 750 tokens): refforward vs HF float64 `2.904e-13`; vs
  `golden.zip` embeds cosine `0.999999999953`, max abs diff `5.413e-4` (identical to HF
  float64 vs golden, `5.413e-4`).
- Four additional random small configs (multi-window stacking ratios 1/2/4, `gelu`, `silu`,
  `gelu_new`, `quick_gelu`, `relu`): worst max abs diff vs HF float64 is `7.105e-15`.

### Qwen3-ASR (`qwen3asr-tiny`) HF float64 comparison

All three clips in `qwen3asr-tiny/golden.zip` (`clip2s`, `clip5s3`, `clip7s`) pass both the
`0.99999` cosine and `1e-5` max abs diff bars on both encoder hidden states (`tower`, worst
`1.836e-6`) and multimodal projector outputs (`out`, worst `5.448e-6`). Compared once outside
the test suite against HF transformers 5.16.1 run in float64 (with `torch.float32` softmax and
sinusoid casts raised to float64), `qwen3asr-tiny` and five additional random small configs
(`n_window_infer` 100/200/400, partial padding, trailing zero chunk, odd mel bins, `gelu_new`,
`silu`, `relu`) agree to `3.664e-15` (tower) and `1.066e-14` (projector).

### Gemma 4 audio (`gemma4-audio-tiny`) HF float64 comparison

All five recorded stages in `gemma4-audio-tiny/golden.json.gz` (`sub`, `block0`, `block1`,
`tower`, and `embed`) pass both the `0.99999` cosine and `1e-5` max abs diff bars (cosine
`1.000000000000` on every stage; max abs diff `1.198e-6` `sub`, `2.911e-6` `block0`,
`2.752e-6` `block1`, `3.133e-7` `tower`, `1.200e-6` `embed`, matching HF float64 vs the
float32 golden). Compared once outside the test suite against HF transformers 5.19.0 run in
float64 (default dtype float64 with `torch.float32` softmax and `.float()` casts raised to
float64), `gemma4-audio-tiny` agrees to `6.217e-15` across all stages (`4.996e-16` on `tower`,
`2.415e-15` on `embed`), and eight additional random small configs (`use_clipped_linears`
true/false, `attention_context_right > 0`, `conv_kernel_size` 1/5/7, `residual_weight=1.0`,
`hidden_act` `relu`/`gelu_pytorch_tanh`, `attention_logit_cap=0.5`, `rms_norm_eps=1e-2`,
`gradient_clipping=0.15`, padded attention mask with lookahead, row-wrapping `_rel_shift`,
`per_dim_scale > 20`, and `attention_invalid_logits_value=-5.0`) agree to `8.988e-12`
(`8.882e-15` without the `0.15` gradient-clipping conditioning case).
