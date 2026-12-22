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
| `granite_mamba_golden.json` (isolated GraniteMoeHybrid Mamba-2 op) | `scripts/pin_granite_mamba.py` | `c14d53cef` |
| `granite_tiny_text_golden.json` (checkpoint gitignored in goinfer `testdata/granite-tiny/`) | `scripts/pin_granite_tiny.py` | `c14d53cef` |
| `nemotron_tiny_text_golden.json` (+ `nemotron-tiny/`) | `scripts/pin_nemotron_tiny.py` | `c14d53cef` |
| `nemotron3nano_tiny_text_golden.json` (+ `nemotron3nano-tiny/`) | `scripts/pin_nemotron3nano_tiny.py` | `c14d53cef` |
| `qwen3next_tiny_text_golden.json` (+ `qwen3next-tiny/`) | `scripts/pin_qwen3next_tiny.py` | `c14d53cef` |
| `qwen35_deltanet_golden.json` (single-layer Gated DeltaNet op) | `scripts/pin_qwen35_deltanet.py` | `c14d53cef` |
| `qwen35_forward_golden.json` (+ `qwen35-tiny/`) | `scripts/pin_qwen35_forward.py` | `c14d53cef` |
| `qwen3_5_tiny_text_golden.json` (+ `qwen3_5-tiny/`) | `scripts/pin_qwen3_5_forward.py` | `c14d53cef` |
| `qwen3_5_moe_tiny_text_golden.json` (+ `qwen3_5_moe-tiny/`) | `scripts/pin_qwen3_5_forward.py` (`--moe`) | `c14d53cef` |
| `olmo_hybrid_forward_golden.json` (+ `olmo_hybrid-tiny/`; `_full.json` gitignored in goinfer) | `scripts/pin_olmo_hybrid_tiny.py` | `c14d53cef` |
| `kda_rehearsal_golden.json` (fla-org `naive_kda_lowerbound_gate` + `naive_recurrent_kda` op oracle) | `scripts/pin_kda_rehearsal.py` | `c14d53cef` |
| `bailing_hybrid_forward_golden.json` (+ `bailing_hybrid-tiny/`, hand-assembled oracle; full logits in gitignored goinfer `testdata/bailing_hybrid_forward_full.json`) | `scripts/pin_bailing_hybrid_tiny.py` | `c14d53cef` |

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

### Mamba-2 hybrid options with no committed golden

`granite-tiny` covers GraniteMoeHybrid with `position_embedding_type=null` (NoPE), `mamba_n_groups=1`, `mamba_conv_bias=true`,
`mamba_proj_bias=false`, `attention_bias=false`, infinite `time_step_limit` upper bound, and 8 routed experts + shared MLP;
`granite_mamba_golden.json` additionally anchors `mamba_n_groups=2` with non-trivial `D`, `dt_bias`, `norm.weight`, and
`conv1d.bias`. The remaining options (`position_embedding_type="rope"`, `mamba_proj_bias=true`, `mamba_conv_bias=false`,
`mamba_d_conv` 1 and 5, finite `time_step_limit`, `attention_bias=true`, dense `num_local_experts=0`, and v5 MoE tensor
names) have synthetic tests and were also compared once, outside the test suite, with HF transformers 5.16.1 run in float64
(float32 casts raised to float64, including multi-chunk `mamba_chunk_size=4` over 12 tokens and prompt length 3 < kernel 5);
all 4 configs agree with refforward to 2.132e-13 on the last-token logits.

`nemotron-tiny` and `nemotron3nano-tiny` cover single-op Nemotron-H with `n_groups=1`, `n_group=1`, `use_bias=false`,
`mlp_bias=false`, `use_conv_bias=true`, `norm_topk_prob=true`, and no latent MoE bottleneck. The remaining options
(`hybrid_override_pattern`, `n_groups` > 1 grouped `Zamba2RMSNormGated`, `n_group` > 1 group-limited sigmoid routing with
non-zero `e_score_correction_bias`, `norm_topk_prob=false`, `moe_latent_size` with `fc1_latent_proj` / `fc2_latent_proj`,
`use_bias=true`, `mlp_bias=true`, `use_conv_bias=false`, `time_step_min` floor clamping, `conv_kernel` 1 and 5, and
transformers 5.16+ tensor names) have synthetic tests and were also compared once with HF transformers 5.16.1 run in float64
across 4 random configs (including multi-chunk `chunk_size=3`/`4` over 10–12 tokens and prompt length 3 < kernel 5); all 4
agree with refforward to 1.804e-16 on the last-token logits.
### Gated DeltaNet options with no committed golden

`qwen3next-tiny`, `qwen35-tiny`, `qwen3_5-tiny`, and `qwen3_5_moe-tiny` cover `qwen3_next`, `qwen3_5`, and `qwen3_5_moe`
with `linear_conv_kernel_dim=4`, `partial_rotary_factor=0.25`, `attention_bias=false`, and scalar text positions.
`olmo_hybrid-tiny` covers `olmo_hybrid` with `linear_allow_neg_eigval=true`, `rope_parameters={"rope_theta": null}` (NoPE),
MHA (`num_attention_heads == num_key_value_heads`), GVA ratio 1, split `q_conv1d`/`k_conv1d`/`v_conv1d`, and `rms_norm_eps=1e-6`.
Additional options (`attention_bias=true` including fused interleaved `q_proj.bias`, `mlp_only_layers`,
`decoder_sparse_step > 1`, `norm_topk_prob=false`, `linear_conv_kernel_dim` 1 and 5 including prompts shorter than the
kernel, unequal `linear_key_head_dim`/`linear_value_head_dim`, GVA ratios 1, 2, and 3, `partial_rotary_factor` 0.5 and 1.0,
tied embeddings, non-zero add-one norm weights, multimodal wrapper `model.language_model.*` + 3-stream M-RoPE,
`olmo_hybrid` with `linear_allow_neg_eigval=false`, RoPE enabled, GQA + GVA, combined `conv1d.weight`, explicit
`layer_types`, and `rms_norm_eps=1e-2` vs hardcoded `o_norm` `1e-5`) have synthetic tests and were compared once, outside
the test suite, with HF's modelling code run in float64 on random 3–4 layer models: `qwen3_next`, `qwen3_5`, and
`qwen3_5_moe` (transformers 5.16.1) agree with refforward to 1.4e-16, and `olmo_hybrid` (transformers 5.19.0) agrees with
refforward to 6.2e-16 on the last-token logits.
### bailing_hybrid hand-assembled anchor and options with no committed golden

`bailing_hybrid_forward_golden.json` and `bailing_hybrid-tiny/` are **hand-assembled**, not produced by Hugging Face
`transformers` modelling code: `inclusionAI/Ling-3.0-tiny`'s `modeling_bailing_moe_v3.py` imports `fla.ops.kda` (which
transitively imports Triton), so `scripts/pin_bailing_hybrid_tiny.py` assembles the model around `fla-org/flash-linear-attention`'s
verbatim `naive_kda_lowerbound_gate` and `naive_recurrent_kda` reference (also pinned standalone in `kda_rehearsal_golden.json`
by `scripts/pin_kda_rehearsal.py` and transcribed independently in NumPy in `scripts/kda_oracle.py`).

`bailing_hybrid-tiny` covers 3 KDA + 1 MLA layers (`layer_group_size=4`), `short_conv_kernel_size=4`, `head_dim=8`,
q-LoRA MLA with `rope_interleave=true` and `gated_attention_proj_granularity_type="head_wise"`, and DeepSeek-V3-style
sigmoid MoE (`top_k=2`, shared expert). Options not covered by the tiny fixture — tail MLA layers when
`num_hidden_layers` is not a multiple of `layer_group_size`, decoupled `head_dim != qk_rope_head_dim`, direct `q_proj`
(`q_lora_rank=null`), `rope_interleave=false`, ungated MLA, `top_k=1` (no renormalization), `num_shared_experts=0`,
rectangular `K != V` with GVA and non-zero initial state, and other conv kernel sizes and decay lower bounds — have
synthetic tests in `forward/c8_kda_synth_test.go`. `bailing_hybrid-tiny` plus 3 random small configs (tail MLA with
decoupled `head_dim`, ungated MLA with `top_k=1` and `short_conv_kernel_size=5` on a 3-token prompt, and all-MLA
`layer_group_size=1`) were also compared once against `pin_bailing_hybrid_tiny.py` with its float32 casts raised to
float64; all 4 agree with refforward to 1.6e-15 on the last-token logits.

The released `inclusionAI/Ling-3.0-tiny` config sets `use_qk_norm=true`, `use_bias=false` and `partial_rotary_factor=0.5`.
Its modeling code reads neither of the first two and overwrites the third with 1.0, so refforward accepts and ignores them for
`bailing_hybrid`.

For released configs, refforward also accepts and ignores settings the modeling code does not use: `rope_theta`,
`partial_rotary_factor=1` and a `norm_eps` equal to `layer_norm_epsilon` on `nemotron_h`; on `laguna`, a top-level
`partial_rotary_factor` that both layer types override and a `rope_parameters.original_max_position_embeddings` equal to
`full_attention`'s.

### C12 dense decoder goldens

Fifteen dense decoders were added to goinfer on 2026-12-07 and 2026-12-08 with goldens written straight from Python, and the
scripts that wrote them were not committed. The fixtures and goldens are copied here unchanged, and refforward reproduces each
one (`forward/c12_test.go`, bar 1e-5):

| golden in `testdata/` (+ fixture) | goinfer commit | reference recorded in goinfer | refforward max abs diff |
|---|---|---|---|
| `arcee_tiny_text_golden.json` (+ `arcee-tiny/`) | `3c293cf7c` | transformers 5.15.0 float64 | 1.647e-7 |
| `seed_oss_tiny_text_golden.json` (+ `seed-oss-tiny/`) | `3c293cf7c` | transformers 5.15.0 float64 | 1.656e-7 |
| `ernie4_5_tiny_text_golden.json` (+ `ernie4-5-tiny/`) | `3c293cf7c` | transformers 5.15.0 float64 | 1.008e-7 |
| `helium_tiny_text_golden.json` (+ `helium-tiny/`) | `3c293cf7c` | transformers 5.15.0 float64 | 1.026e-7 |
| `glm4_tiny_text_golden.json` (+ `glm4-tiny/`) | `42b277666` | transformers 5.15.0 float64 | 2.290e-7 |
| `glm1_tiny_text_golden.json` (+ `glm1-tiny/`; goinfer's `glm_tiny_text_golden.json` in `decoder/testdata/`) | `683c21055` | transformers 5.15.0 float64 | 2.490e-8 |
| `stablelm_tiny_text_golden.json` (+ `stablelm-tiny/`) | `5a1fc7157` | transformers 5.15.0 float64 | 1.434e-9 |
| `olmo_tiny_text_golden.json` (+ `olmo-tiny/`) | `5a1fc7157` | transformers 5.15.0 float64 | 9.586e-8 |
| `olmo2_tiny_text_golden.json` (+ `olmo2-tiny/`) | `42b277666` | transformers 5.15.0 float64 | 3.689e-7 |
| `exaone4_tiny_text_golden.json` (+ `exaone4-tiny/`) | `42b277666` | transformers 5.15.0 float64 | 2.235e-7 |
| `hunyuan_v1_dense_tiny_text_golden.json` (+ `hunyuan-dense-tiny/`) | `76417e573` | transformers 5.16.1 float64, from a committed script: "HunYuan V1 rope alpha" below | 1.569e-7 |
| `starcoder2_tiny_text_golden.json` (+ `starcoder2-tiny/`) | `ee7fcc53a` | transformers 5.15.0 float64 | 1.536e-8 |
| `gpt_bigcode_tiny_text_golden.json` (+ `gpt-bigcode-tiny/`) | `ee7fcc53a` | transformers 5.15.0 float64 | 1.388e-15 |
| `qwen1_tiny_text_golden.json` (+ `qwen1-tiny/`; goinfer's `qwen_tiny_text_golden.json`) | `ee7fcc53a` | "PyTorch float64 QWenLMHeadModel reference" | 1.998e-15 |
| `aion_instruct_tiny_text_golden.json` (+ `aion-instruct-tiny/`) | `9088890a4` | HF float32, `modeling_aion_instruct.py`, transformers 5.16.1 | 6.093e-7 |

**What stands behind each golden.** The thirteen families that ship in transformers were re-derived on 2026-12-08: goinfer's
`scripts/verify_tiny_goldens.py` (commit `f93563dc0`) loads each committed fixture with
`AutoModelForCausalLM.from_pretrained(dir, dtype=torch.float64)` under transformers 5.16.1 and torch 2.14.0, and reproduces the
committed argmax, continuation and last-token logits for all thirteen, the worst at 2.683e-7 (`olmo2`). Two families are not in
transformers. Each was compared on 2026-12-08, once and outside the test suite, with a run of its own modeling code under
transformers 5.16.1 and torch 2.14.0:

- `qwen` (Qwen 1) is remote code, and its golden says only "PyTorch float64 reference". `modeling_qwen.py` and
  `configuration_qwen.py` at `Qwen/Qwen-1_8B` revision `fa6e214ccbbc6a55235c26ef406355b6bfdf5eed`, run in float64 on the
  committed fixture, give the committed argmax and continuation and last-token logits 1.998e-15 from the golden and 2.526e-15
  from refforward. The released code targets transformers 4.x; the run supplied the `get_head_mask` method that 5.x dropped
  (one `None` per layer).
- `aion_instruct` is remote code. Its golden's note names the upstream `modeling_aion_instruct.py` of
  `microsoft/Aion-1.0-Instruct-2.3B` under transformers 5.16.1 in float32. The copy of that file and of
  `configuration_aion_instruct.py` kept by the session that wrote the golden (sha256 `b48ac50a…` and `6f0cb6d9…`) reproduces
  the golden bit for bit in float32, and in float64 with its float32 casts raised agrees with refforward to 1.416e-15. That
  copy was not checked against the published repository.

**Precision.** The goldens are labelled float64 but most carry float32-sized noise. Against the 5.16.1 float64 re-run,
`stablelm` and `gpt_bigcode` agree to 2e-15 and the other eleven are 4.6e-9 to 2.7e-7 away; why a float64 re-run does not
reproduce those eleven more closely was not looked into (the goldens name transformers 5.15.0). Against refforward, only
`gpt_bigcode`, which has no RoPE, agrees to 1e-15: Hugging Face builds its RoPE tables with `torch.float` and `.float()`
whatever the model dtype, and its eager attention path takes the softmax in float32. With those casts raised to float64
(next paragraph) the two agree to 1.8e-13.

**Options with no committed golden.** The committed fixtures spell most config keys out, so they do not test the class defaults
or the options a fixture leaves off. On 2026-12-08 these were compared once, outside the test suite, with Hugging Face
(transformers 5.16.1) in float64 with the float32 casts raised to float64, the method described under "Float32 goldens that
exceed 1e-5". For each of the thirteen stock families a random 5-layer model was built from a config naming only its sizes, then
from that config plus one option at a time: `attention_bias`, `attention_out_bias`, `use_qkv_bias`, `use_bias`, `head_dim`,
`num_key_value_heads`, the norm epsilon under each family's key, `rope_theta` flat and inside `rope_parameters`,
`partial_rotary_factor`, `tie_word_embeddings`, `n_inner`, `activation_function`, and for `exaone4` and `starcoder2` a
`sliding_window` of 4 on a 12-token prompt, with `exaone4`'s derived pattern (default and 2), explicit `layer_types` and a null
window. Of 106 variants, 93 agree with refforward to 1.8e-13 on the last-token logits, 11 are options refforward refuses by
name (`mlp_bias`, ERNIE `use_bias`, `qk_layernorm`, `use_parallel_residual`, `clip_qkv`, `multi_query=false`,
`scale_attn_weights=false`, and activations other than each family's own), and 2 are configs Hugging Face itself cannot build
(`exaone4` with a null `sliding_window` and no `layer_types`, which refforward also refuses, and a string
`sliding_window_pattern`). The first run found two wrong defaults, since fixed and pinned in `config/c12_test.go`: the RoPE base
of `ernie4_5` (500000) and of `helium` (100000) when `rope_theta` is omitted.

The two remote-code families were swept the same way against the runs named above, on random 3- and 4-layer models:

- `qwen`, 18 variants. 11 agree to 8.8e-14: the base config, `rotary_pct` 0.5 and 0.25, `rotary_emb_base`,
  `layer_norm_epsilon`, a tied head (tied by hand, since the released code leaves tying to transformers 4.x and nothing ties
  under 5.x), 8 heads, `intermediate_size`, `softmax_in_fp32`, a `seq_length` equal to the prompt length, and a prompt longer
  than `seq_length` with both `use_dynamic_ntk` and `use_logn_attn` off. 5 are refused by refforward: a prompt longer than
  `seq_length` with either flag on (three combinations), `no_bias=false`, and `scale_attn_weights=false`. 2 the released code
  cannot build: a config with no `seq_length`, and `kv_channels * num_attention_heads != hidden_size`. The run corrected one
  default: refforward had assumed `seq_length` 1024 when the key is absent, where the released config class has no default and
  fails; refforward now requires the key, and reads `use_dynamic_ntk` and `use_logn_attn` so that the length limit applies
  only when one of them is on (`config/c12_test.go`).
- `aion_instruct`, 32 variants. 29 agree to 9.6e-14: a config naming only sizes (so `head_dim` 128, 8 KV heads, a tied head,
  every layer full attention and YaRN with factor 16 over 2048 positions), mixed and all-sliding `layer_types` with the default
  window and windows of 3 and 4 on a 12-token prompt, `head_dim`, `num_key_value_heads` (1, 2, 4, null), `attention_bias`,
  `rms_norm_eps`, an untied head, a top-level `rope_theta`, `rope_parameters` flat and keyed by layer type (one type or both
  named, default, linear and YaRN with `attention_factor`, `truncate=false` and other betas), the legacy `rope_scaling` key, and
  a `max_position_embeddings` below the prompt length. 2 are refused by refforward: an activation other than `silu`, and YaRN
  with no `original_max_position_embeddings`, which the reference accepts. 1 the reference cannot build: sliding layers with a
  null `sliding_window`.

Not reached by a golden or by those comparisons:

- `qwen` past `seq_length` with `use_dynamic_ntk` or `use_logn_attn` on, where the reference switches to an NTK-scaled RoPE
  base and log-n query scaling; refforward refuses it.
- `helium` and `hunyuan_v1_dense` with `head_dim` omitted: Hugging Face cannot run either at a size that fits a test (Helium's
  output projection needs `heads * head_dim == hidden_size` against a default of 128; HunYuan's default is null).

### C13 sparse MoE decoder goldens

Four sparse MoE decoders from the same two days, with the same history as C12: goldens written straight from Python in goinfer,
no script committed, fixtures and goldens copied here unchanged (`forward/c13_test.go`, bar 1e-5).

| golden in `testdata/` (+ fixture) | goinfer commit | reference recorded in goinfer | refforward max abs diff | 5.16.1 float64 re-run |
|---|---|---|---|---|
| `granitemoe_tiny_text_golden.json` (+ `granitemoe-tiny/`) | `ee7fcc53a` | transformers 5.15.0 float64 | 4.567e-8 | 5.505e-8 |
| `olmoe_tiny_text_golden.json` (+ `olmoe-tiny/`) | `683c21055` | transformers 5.15.0 float64 | 3.349e-8 | 5.893e-8 |
| `dots1_tiny_text_golden.json` (+ `dots1-tiny/`) | `683c21055` | transformers 5.15.0 float64 | 3.183e-8 | 3.209e-8 |
| `hunyuan_v1_moe_tiny_text_golden.json` (+ `hunyuan-moe-tiny/`) | `76417e573` | transformers 5.16.1 float64, from a committed script: "HunYuan V1 rope alpha" below | 2.324e-8 | is the golden |

All four ship in transformers and were re-derived on 2026-12-08 by goinfer's `scripts/verify_tiny_goldens.py` (commit
`f93563dc0`), which needs `experts_implementation="eager"`: the default grouped-matmul expert kernel refuses float64. The last
column is that re-run's distance from the committed golden; argmax and continuation match. The float32-sized residual has
the causes given under C12, and one more: all four routers compute their scores in float32 (`.float()`,
`type(torch.float32)` or `dtype=torch.float`).

**Options with no committed golden.** Compared once on 2026-12-08 with Hugging Face (transformers 5.16.1) in float64 with the
float32 casts raised, as for C12: random 5-layer models from configs naming only the sizes (and, for `dots1`, the three expert
counts its config class leaves null), then one option at a time. `granitemoe`: the four Granite multipliers, expert count and
top-k, `attention_bias`. `olmoe`: `norm_topk_prob`, expert count under both key names, `attention_bias`. `dots1`:
`norm_topk_prob`, group-limited routing (2 groups keep 1; 4 groups keep 2), `routed_scaling_factor`, `first_k_dense_replace`,
two shared experts, and sliding layers from `max_window_layers` and from explicit `layer_types` with a window of 4 on a
12-token prompt, with a random `e_score_correction_bias`. `hunyuan_v1_moe`: `moe_topk` as a number, as a per-layer list and
under its alias `num_experts_per_tok`, and `moe_intermediate_size` and `num_shared_expert`, which the modeling code never
reads. All four: the norm epsilon, `rope_theta`, `tie_word_embeddings`, `num_key_value_heads`. Of 55 variants, 50 agree with
refforward to 1.3e-13 on the last-token logits, 3 are options refforward refuses by name (`clip_qkv` and `sliding_window` on
`olmoe`, and a `moe_topk` list whose entries differ), and 2 are configs Hugging Face itself cannot build (`dots1` without its
expert counts, and a null `moe_intermediate_size`).

The two sets of checkpoints differ in layout, so between them both are covered. The committed fixtures store the experts
stacked, as transformers 5 holds them in memory. The comparison's checkpoints were written by `save_pretrained`, which
restores each family's released layout: one `gate_proj`/`up_proj`/`down_proj` module per expert for `olmoe`, `dots1` and
`hunyuan_v1_moe`, and `router.layer.weight`, `input_linear` and `output_linear` for `granitemoe`. That found one loader gap,
since fixed: HunYuan MoE loaded only the stacked layout. `TestHunYuanMoEPerExpertLayout` now holds its two layouts
bit-identical.

Not reached by a golden or by that comparison: `hunyuan_v1_moe` with `head_dim` omitted, which Hugging Face cannot run.

### HunYuan V1 rope alpha

Every released `hunyuan_v1_dense` and `hunyuan_v1_moe` config sets, beside `rope_theta` 10000,

    "rope_scaling": {"type": "dynamic", "alpha": 1000.0, "factor": 1.0, "beta_fast": 32, "beta_slow": 1,
                     "mscale": 1.0, "mscale_all_dim": 1.0}

(read on 2026-12-11 from `tencent/Hunyuan-0.5B-Instruct`, `-1.8B-`, `-4B-` and `-7B-Instruct`, their four `-Pretrain`
siblings and `tencent/Hunyuan-A13B-Instruct`; `tencent/Hunyuan-MT-7B` and `Hunyuan-MT-Chimera-7B` set `alpha` 100000).
transformers' `HunYuanDenseV1RotaryEmbedding` and `HunYuanMoEV1RotaryEmbedding` turn a rope type of `dynamic` with a
non-zero `alpha` into one fixed base, `rope_theta * alpha ** (head_dim / (head_dim - 2))` (1.11588e7 at `head_dim` 128),
and read none of the object's other keys on that path. The two tiny fixtures were first built with `rope_type` `default`,
so their goldens never took that branch, and refforward's config reader had no `alpha`: it resolved the released configs'
RoPE at base 10000, as goinfer did.

On 2026-12-11 both fixtures' `config.json` were given the released object (the weights are unchanged: RoPE has none) and
their goldens were recomputed by goinfer's `scripts/pin_hunyuan_tiny_rope_alpha.py` (goinfer commit `76417e573`)
under transformers 5.16.1 and torch 2.14.0 in float64, with no KV cache. The script checks the loaded model's rotary
table against the formula before it runs the prompt, since that table is a non-persistent buffer. They replace the
goldens of the C12 and C13 tables above, whose rows now name them: refforward reproduces the dense one to 1.569e-7 and the
MoE one to 2.324e-8, argmax and 8-token continuation exact (`forward/c12_test.go`, bar 1e-5; the residual is the float32
RoPE table and softmax described under C12). Before the change to refforward the same two tests fail on the new goldens
with a cosine of 0.99679 (dense) and 0.99833 (MoE). `config/hunyuan_alpha_test.go` pins the resolved base for both model
types and both spellings, the legacy `rope_scaling` the released configs use and the `rope_parameters` transformers 5
writes, and the refusals: `alpha` on any other family, on a rope type other than `dynamic`, a negative `alpha`, and a
`head_dim` of 2.

**Released weights.** Compared once on 2026-12-11, outside the test suite: `tencent/Hunyuan-0.5B-Instruct` (repository
commit `2359fb220c01`, `model.safetensors` sha256 `a754f42f019f…`) against transformers 5.16.1 in float32, last-token
logits. A 10-token prompt agrees to 1.594e-5 and a 172-token prompt to 1.004e-4 (cosine within 2.7e-11 of 1), with the
same argmax. With the alpha branch switched off in the reference itself (rope type `default`), its logits on the
172-token prompt fall to a cosine of 0.33 at the worst position against its own released configuration, so the prompt
does tell the two tables apart. That comparison also found that refforward refused every released config by name, over two keys the
reference's modeling code never reads: `use_qk_norm` (true in every released config) and `attention_head_dim` (a repeat
of `head_dim`). Both are now accepted for the two HunYuan model types when they change nothing; `use_qk_norm` false and
an `attention_head_dim` that differs from `head_dim` are still refused.

Not reached: a sequence longer than `max_position_embeddings`, where the reference's `dynamic_rope_update` swaps in the
stock dynamic-NTK table, which has no `alpha` (refforward refuses a `dynamic` rope past that length); and the MoE on
released weights (`Hunyuan-A13B`, 13B parameters), which was not run.

### C14 lfm3

LFM3 (`lfm3`) is remote code: three layer types (LFM2's gated short convolution, full attention, sliding-window attention)
over mechanisms the earlier clusters already have, plus a zero-tail partial RoPE per attention layer type, a per-head
sigmoid output gate and optional sandwich norms. goinfer wrote the golden straight from Python and committed no script; the
fixture and golden are copied here unchanged (`forward/c14_lfm3_test.go`, bar 1e-5).

| golden in `testdata/` (+ fixture) | goinfer commit | reference recorded in goinfer | refforward max abs diff |
|---|---|---|---|
| `lfm3_tiny_text_golden.json` (+ `lfm3-tiny/`) | `ca9c7d2c0` | HF float32, `modeling_lfm3.py` of `LiquidAI/LFM3-1.7B`, transformers 5.16.1 | 8.732e-7 |

Argmax and the 6-token continuation match exactly. The residual is float32-sized, as for the other float32 goldens: the
golden's logits carry float32 precision and the reference computes its RMSNorm, RoPE tables and softmax in float32.

**What stands behind it.** The golden's note names the upstream `modeling_lfm3.py`. Copies of that file,
`configuration_lfm3.py` and `lfm3_conv.py` kept by the session that wrote the golden survive outside the repositories, and
refforward's implementation was written from them. They were not checked against the published repository. On 2026-12-08
they were run once, outside the test suite, under transformers 5.16.1 and torch 2.14.0, with one change to the environment:
stock 5.16.1's base config class renames the layer type `conv` to `linear_attention` (`remap_legacy_layer_types`), while
`modeling_lfm3.py` builds its masks and picks its layers under `conv`, so unmodified it fails with
`KeyError: 'linear_attention'`. The run removed that one entry from the rename table. With it removed, the upstream code in
float32 reproduces the committed golden bit for bit, which is the evidence that the golden was made this way; in float64
with its float32 casts raised, it agrees with refforward on the fixture to 2.998e-15.

What the golden does constrain is measured by `TestLFM3GoldenExercises`: taking any one of these out of the loaded model
moves the last-token logits outside the bar. The zero-tail layout of the partial rotation (0.37 against rotating an 8-wide
prefix), the partial rotation itself (2.0e-3 against rotating the whole head), the sliding layers' own theta (3.4e-2), the
sliding window (0.49) and its width (0.31 at 5 instead of 4; the 10-token prompt is longer than the window), the output
gate on either attention layer (0.22, 0.08), the QK norm weights (0.13), each sandwich norm (0.57 to 1.8), and the
convolution's taps before the current position (1.7).

**Options with no committed golden.** The same run compared random 5-layer models built from a config naming only the
sizes, and from that config plus one option or combination at a time, 113 in all, on a 12-token prompt. 65 agree with
refforward to 9.3e-14 on the last-token logits: the sizes-only config (the `i % 4` layer pattern, 4 KV heads, `conv_L_cache`
7, both class-default RoPE entries, a window of 256); `sliding_window` from 1 to 256, and null on a model with no sliding
layers; all-conv, all-full, all-sliding and mixed `layer_types`; 1, 3 and 9 layers; `conv_bias`; `conv_L_cache` from 1 to 13;
`use_sandwich_norm` both ways; `norm_eps`; an untied head by `tie_word_embeddings` and by `tie_embedding`;
`intermediate_size`; `head_dim` 6, 8, 32 and null; 1 and 2 KV heads; 5 and 8 heads; per-type `rope_theta`; a
`partial_rotary_factor` of 0.126 to 1 on either attention type, including ones that do not divide the head evenly; and the
flat `rope_theta` / `rope_type` keys beside the entries, at a value the entries contradict. 21 are options refforward refuses
by name that the reference runs (`attention_bias=true`, `mlp_bias`, another activation, `linear` and `dynamic` RoPE on the
sliding layers, a `conv` RoPE entry, a rotation that rotates nothing, conflicting tie keys, a non-positive `sliding_window`
or `norm_eps`, top-level `rope_theta` and `partial_rotary_factor`, `rms_norm_eps`, and LFM2's `block_*` and `full_attn_idxs`
keys). 27 the reference itself cannot build or run, and refforward refuses every one of them: among them a RoPE entry with no
`rope_type` or no `rope_theta`, a missing entry for a layer type in use, `yarn` without
`original_max_position_embeddings`, `dynamic` and `longrope` on a partial rotation, a null `num_key_value_heads`, and head
counts that do not divide. The comparison found nothing to fix.

Inside the test suite the options are held by synthetic tests. `TestLFM3SyntheticOptions` compares the forward with
a second float64 writing of the same math that shares no code with it and takes its options from the test, not from
`config.Parse`. That second formulation reproduces the committed golden to the same 8.732e-7
(`TestLFM3RefMatchesGolden`), and the two agree to 1.5e-14 on random checkpoints for: a config naming only the sizes (the
`i % 4` layer pattern over 9 layers, `num_key_value_heads` 4, `conv_L_cache` 7, both class-default RoPE entries, a
`sliding_window` of 256 that does not bind); `conv_bias`; `use_sandwich_norm=false`; an untied `lm_head` through
`tie_embedding`; `head_dim` wider than hidden/heads with `conv_L_cache` 3, another `norm_eps`, a window of 2, and the RoPE
entries reversed (whole head on full attention, a truncated zero tail on sliding attention); and a model of conv layers
only with a null `sliding_window`. `TestLFM3ZeroTailRoPEByHand` checks the rotation on eight numbers. Both formulations
come from one reading of the source, so on their own they guard against a slip in the implementation and not against a
misreading; the run above is what checks the reading. `config/c14_lfm3_test.go` pins every class default as read from the
config class.

Where the source leaves a choice, refforward takes the reading that can only refuse:

- `rope_parameters` is read per attention layer type, as `Lfm3RotaryEmbedding` reads it. The flat `rope_theta` /
  `rope_type` keys that transformers writes beside the entries (the fixture has them, at a theta its sliding entry
  contradicts) are accepted and ignored. An entry must state `rope_type` and `rope_theta`: the modeling code indexes both
  without a fallback, and the run confirmed that the reference fails with a `KeyError` when either is absent.
- `tie_embedding` and `tie_word_embeddings` with different values are refused; upstream lets `tie_embedding` win.
- A null `num_key_value_heads`, top-level `rope_theta` / `rope_scaling` / `partial_rotary_factor`, `attention_bias=true`
  and LFM2's `block_*` / `full_attn_idxs` keys are refused by name; `Lfm3Config` has none of them as it was read.

Not reached by the golden, by that comparison or by any test: RoPE types other than `default` (`linear`, `dynamic`, `yarn`,
`longrope`; refused by name), a partial rotation that rotates nothing (refused), packed documents (`position_ids` that
restart), padding masks and the reference's KV and convolution caches (refforward runs one unpadded sequence in full), the
class-default window of 256 on a prompt long enough for it to bind, `lfm3_vl`, and any released LFM3 checkpoint.

### C14 olmicro

`olmicro` is a hybrid of Gated DeltaNet layers and gated full-attention layers with no position encoding. It is not in
transformers: the reference is the upstream modeling code of `allenai/olmicro-275m-base`. The fixture and golden were copied
here unchanged (`forward/c14_test.go`, bar 1e-5).

| golden in `testdata/` (+ fixture) | goinfer commit | reference recorded in goinfer | refforward max abs diff |
|---|---|---|---|
| `olmicro_tiny_text_golden.json` (+ `olmicro-tiny/`) | `e99a5943f` | transformers 5.16.1 float32, `modeling_olmicro.py` of `allenai/olmicro-275m-base`, tiny random | 1.632e-6 |

Argmax and the 6-token continuation match. The residual is float32-sized, as the golden is float32.

**What stands behind it.** The golden's note names the upstream modeling code. refforward's implementation was written from
the copy of `modeling_olmicro.py` and `configuration_olmicro.py` kept by the session that wrote the golden (sha256
`52ca5783…` and `c02d1b5b…`; not checked against the published repository), and its Gated DeltaNet is the one `olmo_hybrid`
already had. On 2026-12-08 that copy was run once, outside the test suite, under transformers 5.16.1 and torch 2.14.0, in
float64 with its float32 casts raised, on random 5-layer models built from a config naming only the sizes and from that
config plus one option or combination at a time. Of 91 variants, 68 agree with refforward to 7.9e-15 on the last-token
logits: the sizes-only config (every class default: `head_dim` 128, 8 KV heads, the linear heads and widths derived from
those, `embed_scale` = sqrt(`hidden_size`), the `i % 5 == 4` layer pattern); the attention gate, `linear_allow_neg_eigval`,
`attention_bias` and the tied head each both ways; `embed_scale` and `embedding_norm_eps`; `rms_norm_eps`; `head_dim` 6 and
16; 1, 2 and 4 KV heads; 4 heads; linear key and value head counts and widths, including more value heads than key heads and
a value width that is not twice the key width; kernels 1 to 16; other `A_log` and `dt` initializer ranges; layer orders other
than the default; 2 to 12 layers; prompts of 1, 2, 3, 5 and 40 tokens; and `rope_parameters` at three values, which changes
nothing. 8 are options refforward refuses by name that the reference runs (`use_head_qk_norm=false` with one head, an odd
`head_dim`, a layer type other than `linear_attention` or `full_attention`, `rope_theta`, `partial_rotary_factor`,
`sliding_window`, another activation). 15 the reference cannot build or run: `use_head_qk_norm=false` with more than one
head, head counts that do not divide, linear value heads that are not a multiple of the key heads, a stack with no linear
layer or no attention layer, a `layer_types` of the wrong length, nulls on the keys the class types as plain values, and a
`yarn` `rope_parameters` without `original_max_position_embeddings`. The comparison found nothing to fix. The reference ran its chunked torch form of the
delta rule (the optional flash-linear-attention kernels are not installed); the fixture itself was not re-run through the
reference.

The fixture has 4 linear layers then 1 full layer, 4 heads with 4 KV heads and `head_dim` 16 (so `heads * head_dim` equals
`hidden_size`), 2 linear key heads and 2 value heads of width 16 and 32, kernel 4, the attention gate on,
`linear_allow_neg_eigval` on, no attention bias, an untied head, and `embed_scale` 8 = sqrt(`hidden_size`).

**Inside the test suite.** `forward/c14_olmicro_synth_test.go` restates the forward from the same source
with no shared helper, and the two agree to 6e-14 on random checkpoints covering what the fixture leaves out: the gate off,
`linear_allow_neg_eigval` off, `attention_bias` on (with and without the gate), more linear value heads than key heads, fewer
KV heads than heads, `heads * head_dim` different from `hidden_size`, a value width that is not twice the key width, kernel
3, a tied head, layer orders other than the fixture's, and a config naming only its sizes (every class default: `head_dim`
128, 8 KV heads, linear heads and widths derived from those, `embed_scale` = sqrt(`hidden_size`), the `i % 5 == 4` layer
pattern). `config/olmicro_test.go` pins those defaults as read from the config class. This shows the two formulations are
the same math; both rest on one reading of the source, and the run above is what checks that reading.
`embed_scale` is nearly inert: the RMSNorm that follows divides it back out except through `embedding_norm_eps`, so the
tests pair a non-default scale with a large epsilon.

**Where the source left a choice.**

- `use_head_qk_norm=false` builds the QK norms over the whole projection but still applies them after the per-head reshape,
  which cannot broadcast with more than one head. refforward refuses it.
- The model sends every layer type other than `linear_attention` to the attention layer. refforward accepts only
  `full_attention` for those.
- Fewer linear value heads than key heads has no path in the source. refforward requires a positive multiple.
- `rope_parameters` is never read (the config class skips its standardization and the model builds no rotary embedding), so
  refforward ignores it, and refuses `rope_theta`, `rope_scaling` and `partial_rotary_factor`, which the class does not have.
- Null on a key the class types as a plain `int`, `float` or `bool` (`head_dim`, `num_key_value_heads`,
  `embedding_norm_eps`, `use_attention_gate`, `use_head_qk_norm`) is refused.

Also refused by name: `hidden_act` other than `silu`, an odd `head_dim`, `sliding_window`, `full_attention_interval`, and
external embedding patches (the reference scales and normalizes `inputs_embeds`; refforward's patches would skip both).

Not reached by anything: the released checkpoint, padding masks, and the reference's cached single-token path and optional
flash-linear-attention kernels. For a whole prompt the reference uses a chunked form of the delta rule; refforward runs the
recurrence one position at a time, which the golden and the comparison above show agree.

### C14 llama-nsa

Llama with Native Sparse Attention: Llama's block, config keys and tensor names around an attention that sums three gated
causal branches (compressed blocks, top-k selected blocks, sliding window). One golden, committed in goinfer first and copied
here unchanged (`forward/nsa_test.go`, bar 1e-12).

| golden in `testdata/` (+ fixture) | goinfer commit | reference recorded in goinfer | refforward max abs diff |
|---|---|---|---|
| `llama_nsa_tiny_text_golden.json` (+ `llama-nsa-tiny/`) | `a2c595ec4` (weights repacked in `664911610`) | "float64 PyTorch reference matching fla-org/native-sparse-attention ops/naive.py" | 4.052e-15 |

Argmax and all six continuation tokens match. `llama-nsa-tiny/model.safetensors` is goinfer's
`decoder/testdata/llama_nsa_tiny.safetensors.gz` gunzipped, bytes unchanged. goinfer has no `config.json` for it:
`llama-nsa-tiny/config.json` is derived, being the golden's own `config` object written out.

**What stands behind it.** The golden is the output of a PyTorch re-implementation of `naive.py` whose script was never
committed and is lost. refforward's implementation was written from the public source, without reading goinfer's
implementation:

- the family's model and config classes, `modeling_llama_nsa.py` and `configuration_llama_nsa.py`, shipped as custom code with
  the released checkpoint (Hugging Face Hub, `zen-E/NSA-1B`, revision `3dc3694d2f873820122b094276ae626a44f00a36`);
- the op, `fla-org/native-sparse-attention` at commit `bd67af59b90afa34b25f61d2922e612d10dba3bd`:
  `native_sparse_attention/ops/naive.py`, which `forward/nsa.go` follows, and the Triton kernel `parallel_nsa` in
  `ops/parallel.py`, which the model calls. (The model's authors install that repository and overwrite `ops/parallel.py` with
  a copy from `zhenyi4/ssa`, commit `0afede76`, that differs in an import path, a guard on the compressed gate and an extra
  return value.)

On 2026-12-08 that source was run once, outside the test suite, under transformers 5.16.1 and torch 2.14.0, in float64 with
its float32 casts raised: the released model class with `naive.py`'s `naive_nsa_with_compression` in the place of the kernel,
called with the same arguments. On the committed fixture it gives the committed argmax and continuation, last-token logits
4.163e-15 from the golden and 5.107e-15 from refforward. So the golden, lost script or not, is what `naive.py` computes.

The kernel itself was not run: it needs Triton and a GPU, and it asserts a query-to-key/value head ratio that is a multiple
of 16, so it would refuse the fixture (4 heads on 2) outright. What the run did and did not use of the released code:

- used as released: `LlamaNSAAttention` (the projections, the three sigmoid gates of `g_proj`, RoPE), the decoder layer, the
  model and the head, and `naive.py` unmodified (its `@torch.compile` on the block mean switched off by
  `TORCHDYNAMO_DISABLE=1`);
- substituted: `parallel_nsa` by `naive_nsa_with_compression`; `LigerRMSNorm` and `LigerSwiGLUMLP` (the `liger_kernel`
  package is not installed) by the released file's own `LlamaRMSNorm` and `LlamaMLP`;
- supplied, because the released file targets transformers 4.x: the 4.x default RoPE initializer
  (`ROPE_INIT_FUNCTIONS["default"]`, which 5.x no longer has), and no causal mask (the released forward builds one with a 4.x
  keyword and hands it to the attention, which never reads it).

**Options with no committed golden.** The same run compared random 3-layer models, 57 in all. 50 agree with refforward to
4.7e-14 on the last-token logits: prompts of 1 to 70 tokens around the block size, shorter than one block among them;
`block_size` 1, 2, 3, 8 and 64; `block_counts` 1, 2, 4, 8 and 16, with fewer blocks in the sequence than the count; `window_size`
0, 1, 3 and 64; group sizes 1, 2, 4, 16 (twice, at 16 and 32 heads) and a null `num_key_value_heads`; `head_dim` 6, 8, 24 and
32; `rms_norm_eps`, `rope_theta`, `intermediate_size`, 1 and 6 layers, a `max_position_embeddings` below the prompt length;
and a config naming only the sizes (so `block_size` 64, `block_counts` 16, `window_size` 512, as many KV heads as heads) on 24,
70 and 150 tokens. 6 are options refforward refuses by name that the reference runs: `block_counts` 3, `inference_mode`
`dense`, `attention_bias`, `mlp_bias`, another activation, `rope_scaling`. 1 the reference cannot build under 5.16.1: a tied
head. The comparison found nothing to fix.

**Where the reference states the op twice and the two differ.** `naive.py` reads `block_counts` blocks; the kernel rounds the
count up to a power of two and reads that many. refforward refuses a `block_counts` that is not a power of two. The kernel adds
(selected + compressed) + sliding and `naive.py` (selected + sliding) + compressed; refforward uses `naive.py`'s order.
`naive.py` computes in float32; refforward and the golden are float64.

**Top-k ties.** `torch.topk` does not document the order of equal scores, and the kernel's bitonic sort was not traced.
refforward takes the lower block index first. A tie changes what is read only when more blocks tie than there are picks left:
with `block_counts` 1, a query in the second block before that block is complete scores the first block and its own block at
exactly 1 each, and refforward then reads the first block (`TestNSATopKTieRule`). The golden has `block_counts` 2, where the
same tie picks both. The comparison above includes that case (`block_counts` 1 on 6 and 24 tokens) and agrees: on this
torch build, CPU `topk` also returns the lower index of an exact tie. That is an observation about one build, not a rule.

**What the golden does and does not pin**, measured by changing one line of `forward/nsa.go` at a time. Caught by the anchor
(logits move by 0.9 or more): the causal mask of the compressed branch in three wrong forms, not forcing the query's own block,
picking one block instead of two, reading later tokens of the own block, the window one token wider or narrower, any swap of
the three gates, the key/value head of a query head, dropping the scale from either score, and dropping the compressed branch.
Caught only by the continuation tokens, with the last-token logits unmoved: scoring a block by one query head of its group
instead of the group's sum. Not caught at all, each held instead by a hand-checked synthetic test in `forward/nsa_test.go`: the
tie order above, forcing the own block to 1 across the group and not 1 per head, a partial last block's mean dividing by the
block size (an incomplete block's compressed key is never read), and marking later picks -1 (their tokens are masked anyway).
Also not distinguished: the order in which picked blocks are summed, and scaling the query against scaling the score (the
fixture's scale is 0.25, a power of two, so the two are the same number).

**Not reached.** Inside the test suite, a prompt shorter than one block, a sequence with fewer blocks than `block_counts`,
`window_size` 0, `block_counts` 1 and a group size of 1 are held by synthetic tests (`TestNSACausalPrefixes` also holds every
prefix of a 17-token prompt bit-identical to the same position of the full run, under five settings), and group sizes above
2 by nothing; the comparison above is what covers them against the reference. Not reached by anything: the Triton kernel the
released model actually calls, and so its order of summing the branches and its rounding of `block_counts`; a tied head; the
released checkpoint itself, whose `config.json` parses (`TestParseLlamaNSAReleasedConfig`) but of which no forward has been
compared with anything. Refused by name, having nothing behind them: `attention_bias`, `rope_scaling`, `mlp_bias`, an
`inference_mode` other than `sparse` (the modeling code stores the key and never reads it), and bidirectional spans. Not
implemented: per-token `block_counts` tensors, variable-length batches (`cu_seqlens`) and the key/value cache path.

### C14 qwen4_moe

`qwen4_moe` is the text decoder of Qwen4-Exp (config `model_type` `qwen4_moe_text`): a Gated DeltaNet and attention hybrid
with a sparse MoE in every layer, in which the residual is `hc_count` parallel streams read and written through low-rank
gates (no pre-norms and no final norm), the attention layers read only the key blocks a per-layer indexer selects, and chosen
layers add an embedding of the hashed n-grams ending at each token. It is not in transformers 5.16.1. The fixture and golden
were copied here unchanged (`forward/qwen4_test.go`, bar 1e-5).

| golden in `testdata/` (+ fixture) | goinfer commit | reference recorded in goinfer | refforward max abs diff | float64 re-run |
|---|---|---|---|---|
| `qwen4_moe_tiny_text_golden.json` (+ `qwen4-moe-tiny/`) | `56480f9ab` | tiny-random `Qwen4MoeForCausalLM` (transformers main `modeling_qwen4_moe.py`, f32) | 1.749e-7 | 1.749e-7 |

Argmax and the 6-token continuation match. The residual is float32-sized, as the golden is float32: the same reference
re-run in float64 is as far from the golden as refforward is (last column), and refforward agrees with that float64 run
to 4.4e-16. Re-run in float32 as written, the reference is 1.788e-7 from its own golden.

**What stands behind it.** refforward's implementation was written from the copies of `modeling_qwen4_moe.py` and
`configuration_qwen4_moe.py` kept by the session that wrote the golden (sha256 `cdee6b7d…` and `5d714f2a…`, with the
`cache_utils.py` `ecba41a1…` and `masking_utils.py` `895d12a9…` they need from transformers main; not checked against the
published repository). Its Gated DeltaNet and sparse MoE are the ones `qwen3_5` already had. On 2026-12-08 those copies
were run once, outside the test suite, under transformers 5.16.1 and torch 2.14.0, in float64 with their float32 casts
raised: first on the committed fixture (above), then on random 4-layer models built from a config naming only the sizes
and from a small config plus one option or combination at a time. Of 105 variants, 101 agree with refforward to 2.3e-14
on the last-token logits (9.1e-15 of the largest logit):

- the sizes-only config, alone and with one n-gram layer: every class default (the `(i+1) % 4` layer pattern, `head_dim`
  256 with 2 KV heads, 512 experts with top-10, `hc_count` 4 and `hc_lowrank` 320, a 4-head indexer of width 256 with
  budget 2048 and ratio 4, 16 linear key heads and 32 value heads of width 128, `heads_per_ngram` 8 and a divisor of 128);
- layer types: all linear, all indexed, alternating, the `full_attention` alias, `full_attention_interval` 1 and 2, and
  9 layers under the default pattern;
- `hc_count` 2, 3 and 5, and `hc_lowrank` 3 and 40;
- n-gram layers: `ple_layer_ids` naming one layer, several, all four, unsorted and with a duplicate; `ple_embed_dim` below
  and above `hidden_size`; `ple_conv_kernel_size` 1, 2 and 6; `ngram_size` 2, 4 and 5; `heads_per_ngram` 1 and 8;
  `ngram_vocab_size_base` 1, 5 and 5000; `make_ngram_vocab_size_divisible_by` 1 and 128; `seed` 0, 7, -5 and 2^62;
  `eos_token_id` 0 and as a list; a vocabulary of 1000; prompts of 1, 2 and 70 tokens, with the context-resetting eos
  planted alone, doubled, first and next to last;
- the indexer: budgets 4, 8, 16 and 2048 at ratio 4, and ratios 1, 2, 3 and 8; 1, 2 and 7 heads; widths 8 and 40; prompts of
  3, 4, 8, 12, 13 and 70 tokens. In 93 of the 105 variants the prompt is long enough that the budget drops blocks;
- attention: 1 and 4 KV heads, `head_dim` 8 and 32, 6 heads, `partial_rotary_factor` 0.25, 1 and absent, `rope_theta` 100,
  no `rope_parameters`, and both values given as top-level keys;
- linear attention: `output_gate_type` `sigmoid` and `silu`, value heads equal to and three times the key heads, one key
  head, key and value widths that differ, kernels 1, 2 and 7, a 150-token prompt;
- the MoE: top-k 1, 3 and all, one expert, `norm_topk_prob` off at two top-k values, and expert and shared-expert widths 8
  and 80;
- `rms_norm_eps`, a tied head, `max_position_embeddings` below the prompt length (it changes nothing), and one model
  combining several of the above on 41 tokens.

In 97 of those 101 the reference's cached decode also runs, and there its cached logits equal its uncached ones exactly and
its 6-token greedy continuation, decoded one token at a time through its cache, equals refforward's, which re-runs the
whole sequence for every token. In the other 4 the reference's cached path fails by itself (a stack with no indexed layer,
and `ple_conv_kernel_size` 1); only the uncached logits were compared. 3 variants are options refforward refuses by name
that the reference runs: `attention_bias=true`, a `hidden_act` other than `silu`, and `num_mtp_layers`. The comparison found
nothing to fix in refforward.

The remaining variant is a tie. The indexer keeps the best-scoring key blocks with `torch.topk`, whose choice among equal
scores is implementation-defined. Scores are sums of `relu` terms, so with one indexer head whole runs of blocks score
exactly zero: on a 70-token prompt through four indexed layers, 62 selections had equal scores at the boundary, and stock
`torch.topk` ended 0.58 from refforward. refforward takes the lower block index, which is the rule of the reference's own
`select_topk_indices(deterministic=True)` (not the path its forward takes); under that rule the same model agrees to
1.8e-15. Two further models built to tie (one head in a mixed stack, two heads at ratio 2) had 12 and 2 such selections
and agreed under stock `torch.topk`.

The fixture has three linear layers then one indexed layer, 4 heads with 2 KV heads and `head_dim` 32 (twice
`hidden_size` in total), `partial_rotary_factor` 0.25, `hc_count` 4 with `hc_lowrank` 16, 4 experts with top-2, the
`sigmoid` output gate, an n-gram layer on the second layer (`ngram_size` 3, so bigrams and trigrams, with 2 heads each
and head vocabularies 67, 71, 73 and 79), and an indexer of 4 heads with budget 8 and ratio 4. Its 14-token prompt has the
eos at index 6, so the n-gram context is reset once, and the budget drops a block from 12 tokens on
(`TestQwen4FixtureSelectionBinds`).

**Prefix dependence.** The golden's continuation was decoded through the reference's cache, and refforward re-runs each
prefix. Nothing a position computes depends on later tokens: a query reads the best-scoring of the blocks completed at
or before it and the tokens of its own unfinished block, the n-gram hash reads the token and its `ngram_size - 1`
predecessors, and the n-gram convolution is causal. `TestQwen4DependsOnPrefixOnly` holds row `n-1` of a full-sequence
forward bit-identical to the forward of the `n`-token prefix over the prompt and continuation.

**Inside the test suite.** `forward/qwen4_synth_test.go` checks each new mechanism on inputs small enough to follow by
hand: SplitMix64 and the per-layer multipliers (against `math/big`), the prime head vocabularies and their padding, the
n-gram ids with the eos shift, the hyper-connection read and write gates, the grouped add-one RMS norm, the dilated causal
convolution, the n-gram layer end to end, the block scores, the selection (by cases, and against a step-by-step
transcription of the reference's `select_compression_indices`), indexed attention against the shared causal attention when
the budget covers the prompt and against a dense masked form when it does not, and the two DeltaNet output gates.
`forward/qwen4_test.go` holds the hash parameters refforward derives equal to the buffers the fixture stores, and covers
the stored-buffer path, the loaded indexed layer against the shared causal attention, and the refusals below. A mutation
check of the new files (`config/qwen4.go`, `forward/qwen4*.go`: one operator flipped per line, 201 mutants) left six
unnoticed. Five are now caught by tests added for them (ids missing for an n-gram layer, the layer-progress count, the
loaded layer's RoPE flag, the n-gram head count `ple_embed_dim` must be a multiple of, and the resolved output-gate flag);
the sixth is equivalent (a longer eos padding before the prompt, which nothing reads).

**Not reached.** A released checkpoint: none was loaded. The config class documents a checkpoint layout that stores each
n-gram table in `split_ngram_parts` shards, concatenated at load by code that is not among the kept files, so refforward
reads only the single in-memory table (`…ple_embedding.ngram_embedding.weight`) and refuses a checkpoint without it by
name. The default `ngram_vocab_size_base` of 20,000,000 is checked as a parsed default only; no table that size was
built. The multimodal wrapper (`model_type` `qwen4_moe`), its towers, embedding patches and
positions whose three M-RoPE streams differ are refused. So are the MTP layers, `attention_bias=true` and a `hidden_act`
other than `silu`, which the reference runs. Tied block scores agree with the reference only under its deterministic
rule, as above.

### MiniCPM5-MoE (`minicpm5_moe`)

`minicpm5_moe` (OpenBMB MiniCPM5-15B-A2.5B) combines `glm4_moe`-style sparse MoE (leading dense layer `first_k_dense_replace`, sigmoid router with `e_score_correction_bias`, group top-k, `routed_scaling_factor`, ungated shared expert) with per-element sigmoid attention output gating interleaved inside `q_proj.weight` (`AttnGateFusedInQ`, `use_gated_attention=true`), standard RMSNorm, and full NEOX RoPE.

- **Anchor script:** `testdata/anchor_minicpm5_moe.py` (transformers 5.27.1 `MiniCPM5MoeForCausalLM`, eager attention + eager experts, float64).
- **Fixture & golden:** `testdata/minicpm5-moe-tiny/` + `testdata/minicpm5_moe_tiny_text_golden.json` (`forward/minicpm5_test.go:TestAnchorMiniCPM5MoeTiny`, bar `1e-6`).
- **Agreement:** argmax `78 == 78`, 6-token greedy continuation exact (`[78 99 72 126 54 106]`), cosine `1.0000000000`, max abs diff `1.801e-07` (transformers' `MiniCPM5MoeTopkRouter` forces float32 router logits).

### Code the anchors do not reach

A mutation check of the new vision, heads and Kimi Delta Attention code (flip one operator per line, run the tests) left these
unnoticed: the sign of the padded-position embedding add and a normalizer sum in `vision/siglip2.go` (padded rows are not compared
by the goldens), and the option-count range in `heads/jev.go`. Everything else flipped was caught: `vision/ops.go`, both projectors
and `forward/kda.go` had no survivors, and the other survivors were `<` versus `<=` on lengths and ids.

The same check of the C12 and C13 code (`config/c12.go`, `config/c13.go`, `forward/c12_load.go`: 145 mutants, 2026-12-08) left
only equivalent mutants and error paths: the return for a config that is not a JSON object (Parse has already refused it), a
redundant flag on a value that is set, and the error check on the last tensor read of two loaders. It also found two helper
functions that nothing called, since deleted.

### Float32 goldens that exceed 1e-5

Seven comparisons of tiny vision and audio goldens miss 1e-5 and have their own bars. For each, HF transformers 5.19.0 run in
float64 (float32 casts raised to float64) is exactly as far from the golden as refforward is, and agrees with refforward to
between 1e-14 and 6e-14; an unpatched float32 HF run on the same machine is 1e-6 to 5.5e-5 from the golden, so that much is
float32 noise in the golden. The cosines are 1.0000000000.

| anchor | max abs diff | bar |
|---|---|---|
| `qwen35vl-vision-tiny` s3 (pooler_output) | 1.018e-5 | 2e-5 |
| `glm-ocr-vision-tiny` s4 (pooler_output) | 1.428e-5 | 2e-5 |
| `gemma4-vision-tiny` pooled | 1.139e-5 | 2e-5 |
| `whisper-tiny-rand` encoder, 6.5 s clip | 1.909e-5 | 2e-4 |
| `whisper-tiny-rand` encoder, 25 s clip | 1.159e-4 | 2e-4 |
| `whisper-tiny-rand` decoder logits, 6.5 s clip | 2.590e-5 | 5e-5 |
| `whisper-tiny-rand` decoder logits, 25 s clip | 2.478e-5 | 5e-5 |

refforward keeps no Python, so the comparison script is not committed. The method is the one described for Gemma 3 270M and
LFM2.5-2.6B above: load the same tiny checkpoint in HF with `dtype=torch.float64`, shim `torch.float` and `torch.float32` to
`torch.float64` in the model module and in `transformers.modeling_rope_utils`, and feed it the inputs stored in the golden.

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

## Auxiliary head and speculative drafter goldens (from goinfer, package `heads`)

| golden in `testdata/` | script | goinfer commit |
|---|---|---|
| `dflash_qwen3_4b_golden.json`, `dflash_qwen3_4b_ref.safetensors` (z-lab/Qwen3-4B-DFlash-b16, opt-in) | `scripts/pin_dflash_trace.py` | `c14d53cef` |
| `dspark_qwen3_4b_golden.json`, `dspark_qwen3_4b_ref.safetensors` (deepseek-ai/dspark_qwen3_4b_block7, opt-in) | `scripts/pin_dspark_trace.py` | `c14d53cef` |
| `clef-tiny/golden.json` (+ `clef-tiny/joint_head.safetensors`, `joint_head_config.json`, `qwen3_5-tiny-normw/`) | `scripts/pin_clef_e2e_tiny.py` | `c14d53cef` |
| `jev_head_tiny_golden.json` (+ `jev-tiny/head.safetensors`, `judge_config.json`, `calibration.json`, `adapter/`, `qwen3_5-tiny/`) | `scripts/pin_decisions_head_tiny.py` | `c14d53cef` |

### C11 anchoring notes

- **DFlash (`z-lab/Qwen3-4B-DFlash-b16`) and DSpark (`deepseek-ai/dspark_qwen3_4b_block7`):** the committed goldens and reference safetensors hold inputs (`fused_context`, `block_in`) and per-layer/trunk/Markov/confidence references for the released 4B checkpoints, which are not on this machine. Both are covered by opt-in anchors (`TestAnchorDFlashQwen3_4BOptIn`, `TestAnchorDSparkQwen3_4BOptIn` under `REFFORWARD_MODELS_DIR`), fixture integrity checks, and synthetic tests against independent references.
- **Clef (`JointSchemaHead`):** `clef-tiny/` carries the committed tiny head weights and `golden.json` from Cloudflare's unmodified `joint_schema_model.py` (`sha256 0e304cf7...`) over `qwen3_5-tiny-normw`. `cmd/refforward` anchors `clef-tiny/golden.json` end-to-end through `forward.Model` on `qwen3_5-tiny-normw` (worst diff `1.60e-6`, cosine `1.0000000000`); `TestAnchorClefTinyWithHiddenOptIn` isolates `ClefHead` against precomputed HF `qwen3_5-tiny-normw` `last_hidden_state` via `REFFORWARD_CLEF_TINY_HIDDEN` (measured: worst logit max abs diff `1.70e-6`, worst probability max abs diff `2.07e-7`, cosine `1.0000000000` across `noul`, `choice`, `score`, and 3-question `multi`). Real-checkpoint scripts (`pin_clef_d10.py`, `pin_clef_mq.py`, `pin_clef_head_synthetic.py`, `build_clef_head_golden.py`) require `Cloudflare/clef-flash` (not on this machine); `TestAnchorClefRealHeadOptIn` covers `build_clef_head_golden.py` / `pin_clef_head_synthetic.py` goldens when `REFFORWARD_MODELS_DIR/clef-flash` and `REFFORWARD_CLEF_HEAD_GOLDEN` are set.
- **JEV (`judge-tiny`, `JEV-9B`):** `TestAnchorJEVTinyCalibration` anchors temperature calibration (`softmax(logits / T)`) directly against `jev_head_tiny_golden.json` (worst prob diff `7.01e-8`, cosine `1.0000000000`) and validates loading all 25 LoRA modules in `jev-tiny/adapter/`. `cmd/refforward` anchors `jev_head_tiny_golden.json` end-to-end through `forward.Model` with the unmerged LoRA adapter on `qwen3_5-tiny` (worst diff `2.58e-6`, cosine `1.0000000000`); `TestAnchorJEVTinyWithHiddenOptIn` isolates `JEVHead.Forward` against all 5 cases of `jev_head_tiny_golden.json` given precomputed HF `qwen3_5-tiny` + unmerged LoRA hidden states via `REFFORWARD_JEV_TINY_HIDDEN` (worst logit diff `7.29e-7`, worst prob diff `1.61e-7`, cosine `1.0000000000`). `pin_decisions_d0.py` (`JEV-9B`) requires the released 9B checkpoint (not on this machine) and is skipped.
## Vision goldens (from goinfer)

| golden in `testdata/` | script | goinfer commit |
|---|---|---|
| `siglip_vision_golden.json` (+ `siglip-tiny/`) | `scripts/pin_siglip_vision.py` | `c14d53cef` |
| `siglip2_naflex_golden.json` (+ `siglip2-naflex-tiny/`) | `scripts/pin_siglip2_naflex_tiny.py` | `c14d53cef` |
| `pixtral_vision_golden.json` (+ `pixtral-vision-tiny/`) | `scripts/pin_pixtral_vision.py` | `c14d53cef` |
| `pixtral_projector_golden.json` (+ `pixtral-projector-tiny/config.json`) | `scripts/pin_pixtral_projector.py` | `c14d53cef` |
| `lfm2vl_projector_golden.json` | `scripts/pin_lfm2vl_tiny.py` | `c14d53cef` |
| `qwen25vl_vision_golden.json` (+ `qwen25vl-vision-tiny/`) | `internal/vision/testdata/oracle/pin_qwen25vl_vision.py` | `c14d53cef` |
| `qwen35vl_vision_golden.json` (+ `qwen35vl-vision-tiny/`) | `internal/vision/testdata/oracle/pin_qwen35_vision.py` | `c14d53cef` |
| `qwen3vl-vision-tiny/golden.json.gz` (+ `qwen3vl-vision-tiny/`) | `scripts/pin_qwen3vl_vision_tiny.py` | `c14d53cef` |
| `glm_ocr_vision_golden.json` (+ `glm-ocr-vision-tiny/`) | `scripts/pin_glm_ocr_vision.py` | `c14d53cef` |
| `gemma4_vision_golden.json` (+ `gemma4-vision-tiny/`) | `scripts/pin_gemma4_vision.py` | `c14d53cef` |

### LFM2-VL projector options with no committed golden

`lfm2vl_projector_golden.json` has `downsample_factor=2`, `projector_hidden_act="gelu"`, `projector_bias=true`, `projector_use_layernorm=false`, and embeds its weights in JSON. Other options (safetensors loading via `LoadLFM2VLProjector`, `projector_use_layernorm=true`, `projector_bias=false`, `downsample_factor` 1 and 3, `projector_hidden_act` `"silu"` / `"gelu_pytorch_tanh"`) have synthetic tests and were compared once outside the test suite with HF `Lfm2VlMultiModalProjector` (transformers 5.16.1) run in float64 on 3 random models; all agree with refforward to 2.2e-15.

### Pixtral tower and projector options with no committed golden

`pixtral-vision-tiny` has `hidden_act="silu"`, `rope_theta=10000`, `head_dim=16`, and `num_channels=3`; `pixtral_projector_golden.json` has `spatial_merge_size=2`, `projector_hidden_act="gelu"`, `multimodal_projector_bias=false`, and embeds its weights in JSON. Other options (tower: `hidden_act="gelu"`, `rope_theta=1e6`, 1 channel, `head_dim=10`, non-multiple image dimensions, 3 images; projector: safetensors loading via `LoadPixtralProjector`, `multimodal_projector_bias=true`, `spatial_merge_size=3`, `projector_hidden_act` `"silu"` / `"gelu_pytorch_tanh"`, `rms_norm_eps=1e-4`) have synthetic tests and were compared once outside the test suite with HF `PixtralVisionModel` and `Mistral3MultiModalProjector` (transformers 5.16.1) run in float64; all agree with refforward to 7.1e-15 (tower) and 1.3e-15 (projector).

### SigLIP and SigLIP2 NaFlex options with no committed golden

`siglip-tiny` has `hidden_act="gelu_pytorch_tanh"`, `layer_norm_eps=1e-6`, `num_channels=3`, `patch_size=8`, and its golden checks `last_hidden_state` only. `siglip2-naflex-tiny` has `vision_use_head=false`, `num_patches=16`, and `hidden_act="gelu_pytorch_tanh"`. Other options (`hidden_act` `"gelu"` and `"quick_gelu"`, other channel/patch/table sizes and `layer_norm_eps`, and `SiglipMultiheadAttentionPoolingHead` / `Siglip2MultiheadAttentionPoolingHead` `pooler_output` with padding masks) have synthetic tests and were compared once outside the test suite with HF `SiglipVisionModel` and `Siglip2VisionModel` (transformers 5.16.1) run in float64 on 3 random models each; all agree with refforward to 2.0e-15 on both `last_hidden_state` and `pooler_output`.

### Qwen2.5-VL vision options with no committed golden

`qwen25vl-vision-tiny` has `window_size=112`, `patch_size=14`, `spatial_merge_size=2` (`vit_merger_window_size=4`) on a single-frame `1x4x6` grid (merged `2x3`, which fits inside one window) with `hidden_act="silu"` and zero default linear biases. Other options (non-identity multi-window reordering and reverse-permutation, multi-frame `t=2` and multi-image batches, `spatial_merge_size=3`, `hidden_act` `"gelu"` and `"gelu_pytorch_tanh"`, all-windowed and all-full block schedules, and non-zero linear biases) have synthetic tests and were compared once outside the test suite with HF `Qwen2_5_VisionTransformerPretrainedModel` (transformers 5.16.1) run in float64 on 3 random models; all agree with refforward to 8.9e-15 on both `last_hidden_state` and `pooler_output`.

### Qwen3-VL / Qwen3.5 vision options with no committed golden and `qwen35vl-vision-tiny` bar

`qwen35vl-vision-tiny` (`pin_qwen35_vision.py`) multiplies `merger.linear_fc1.weight` by 8 so pre-activations reach ~3 to distinguish exact-erf GELU from tanh GELU, giving `s3` (`pooler_output`) magnitudes up to 29.24. Its committed float32 golden differs from HF `Qwen3_5VisionModel` (transformers 5.16.1) run in float64 by `1.018e-5` on `s3` (and a float32 HF run differs by `1.907e-5`), matching refforward's `1.018e-5` distance from the golden; refforward agrees with HF float64 to `1.8e-15` on `s2` and `2.8e-14` on `s3`. Other options not covered by `qwen35vl-vision-tiny` and `qwen3vl-vision-tiny` (multi-frame `t=2`, `spatial_merge_size=3`, `hidden_act` `"silu"` / `"gelu"`, 1-channel input, standalone `""` prefix) have synthetic tests and were compared once outside the test suite with HF `Qwen3VLVisionModel` and `Qwen3_5VisionModel` (transformers 5.16.1) run in float64 on 3 random models; all agree with refforward to `1.0e-14` across `last_hidden_state`, `pooler_output`, and `deepstack_features`.

### GLM-OCR vision options with no committed golden and `glm-ocr-vision-tiny` bar

`glm-ocr-vision-tiny` (`pin_glm_ocr_vision.py`) amplifies `merger.post_projection_norm.weight` by 2x so exact-erf GELU and tanh GELU differ loudly, giving `s4` (`pooler_output`) magnitudes up to 12.55. Its committed float32 golden differs from HF `GlmOcrVisionModel` (transformers 5.16.1) run in float64 by `1.428e-5` on `s4` (and a float32 HF run differs by `2.098e-5`), matching refforward's `1.428e-5` distance from the golden; refforward agrees with HF float64 to `1.1e-14` on `s3` (`downsample`) and `2.8e-14` on `s4` (`pooler_output`). Other options not covered by `glm-ocr-vision-tiny` (`attention_bias=false`, `spatial_merge_size=3`, multi-frame `t=2`, `in_channels` 1 and 2, `rms_norm_eps` `1e-4` and `1e-6`, `hidden_act` `"gelu"` and `"gelu_pytorch_tanh"`, standalone `""` prefix) have synthetic tests and were compared once outside the test suite with HF `GlmOcrVisionModel` (transformers 5.16.1) run in float64 on 3 random models; all agree with refforward to `5.3e-15`.

### Gemma 4 vision options with no committed golden and `gemma4-vision-tiny` bar

`gemma4-vision-tiny` (`pin_gemma4_vision.py`) scales `pooled` (`last_hidden_state`) by `sqrt(hidden_size)` (`sqrt(32) = 5.657`), giving `pooled` magnitudes up to 30.16 (while `projected`, after `Gemma4MultimodalEmbedder`'s weightless RMSNorm, stays within `1.52` and meets the `1e-5` bar at `4.262e-7`). Its committed float32 golden differs from HF `Gemma4VisionModel` (transformers 5.16.1) run in float64 by `1.139e-5` on `pooled` (and a float32 HF run differs by `1.144e-5`), matching refforward's `1.139e-5` distance from the golden; refforward agrees with HF float64 to `1.1e-14` on `pooled` and `4.4e-16` on `projected`. Other options not covered by `gemma4-vision-tiny` (`standardize=true` with `std_bias`/`std_scale`, `use_clipped_linears=false`, GQA with `num_key_value_heads < num_attention_heads`, `qDim != hidden_size`, padding patches `(-1, -1)` masked in attention and stripped after pooling, `pooling_kernel_size=2`, `hidden_activation` `"silu"` / `"gelu"`, tower-only checkpoints without `embed_vision`) have synthetic tests and were compared once outside the test suite with HF `Gemma4VisionModel` and `Gemma4MultimodalEmbedder` (transformers 5.16.1) run in float64 on 3 random models; all agree with refforward to `8.4e-15` on `pooled` and `5.2e-15` on `projected`.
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

## Released checkpoints against goinfer's released-model goldens (2026-12-03)

`refforward -ckpt <dir> -prompt-ids <golden prompt>`, last-position logits against goinfer's committed Hugging Face goldens
(short prompts, linux/amd64). These are readings, not passing anchors: most exceed the 1e-5 bar against goldens computed in
float32 or bfloat16.

- Same top token, maximum difference at most 4e-5: TinyMistral-248M (two goldens), Qwen2.5-0.5B-Instruct, TinyLlama-1.1B
  (two goldens), InternLM2.5-1.8B, Qwen3-1.7B, Qwen3-VL-2B (text), SmolLM3-3B, Olmo-3-7B, Olmo-Hybrid-7B, Aya Expanse 8B,
  Granite 4.2 3B, Phi-3 mini 4k, Gemma 3 4B (text), Ministral 3 3B (text), Command R7B.
- Same top token, larger difference: Spark X2.5 1.7B (2.9e-4), Gemma 4 E2B (0.34), Qwen1.5-MoE-A2.7B (0.23), Moonlight 16B
  (0.60), DeepSeek V2 Lite (2.1), Granite 4.0 H Tiny (0.40). Spark X2.5 has not been looked into; the others are explained below.

### The larger differences against float64 Hugging Face

Each checkpoint was cut to its first layers (all of them for Gemma 4 E2B), and run on the golden's prompt in refforward and
in transformers 5.12.0 (CPU, eager attention), once with its float32 casts raised to float64 and once in bfloat16.
Maximum last-position logit difference against refforward:

| Checkpoint | Layers | HF float64 | HF bfloat16 |
|---|---|---|---|
| Qwen1.5-MoE-A2.7B | 2 | 9.3e-14 | 0.35 |
| Granite 4.0 H Tiny | 7 | 5.9e-14 | 0.12 |
| Moonlight 16B | 3 | 7.2e-14 | 0.15 |
| Gemma 4 E2B | all | 1.6e-13 | 0.28 |
| DeepSeek V2 Lite, as shipped | 3 | 2.7 | 2.6 |
| DeepSeek V2 Lite, with the YaRN attention factor | 3 | 1.2e-13 | 0.20 |
| DeepSeek V2 Lite, with the YaRN attention factor | all | not run | 0.36 |

For the first four, the goldens' difference is bfloat16 precision. DeepSeek V2 Lite has a second cause: transformers 5.12.0
does not multiply the attention scale by `yarn_get_mscale(factor, mscale_all_dim)²`, as DeepSeek's own modeling code and
later transformers releases do (`yarn_apply_mscale`). refforward applies it; "with the YaRN attention factor" is 5.12.0 with
that factor (1.5896 here) added to its scale. The golden was computed without it.

- Phi-3's sliding window (2047) is not exercised by these prompts; only the synthetic test covers it.

### Muse Glimmer (`muse_glimmer`)

`testdata/anchor_muse_glimmer.py` builds `testdata/muse-glimmer-tiny/` in the released `meta-models/Muse-Glimmer-30B`
layout (`MuseGlimmerForConditionalGeneration` wrapping `text_config` with `model.language_model.*` + `lm_head.weight`:
weightless embedding RMSNorm, 4-norm centered sandwich with `post_norm_eps=1e-8`, weightless QK RMSNorm with
`qk_scale_factor=3.87`, `[sliding, sliding, sliding, full]` with NoPE on global layers, per-element sigmoid
`self_attn.gate_proj`, `output_multiplier` before `final_logit_softcapping`) and writes
`testdata/muse_glimmer_tiny_text_golden.json` from `transformers 5.27.1` float64 eager (torch 2.14.0;
`TestAnchorMuseGlimmerTiny`: argmax 65, 6-token continuation `[65 67 108 108 5 27]`, cosine `1.0000000000`, max abs
diff `5.598e-08`). The fixture sets `final_logit_softcapping=1.0`, not the released 20.0: its largest logit after
`output_multiplier` is about 0.29, which a cap of 20 moves by 2e-5, too little for the golden to see. With the fixture's
cap set back to 20.0 the anchor test fails at max abs diff `7.593e-03`.

### Nanbeige (`nanbeige`)

`testdata/anchor_nanbeige.py` builds `testdata/nanbeige-tiny/` from upstream `Nanbeige/Nanbeige4.3-3B`
(`configuration_nanbeige.py` + `modeling_nanbeige.py`, Apache 2.0: standard Llama Pre2 RMSNorm + GQA + NeoX RoPE +
SwiGLU MLP looped `num_loops=2` times with `skip_loop_final_norm=false`, applying `model.norm` between loops as well
as before `lm_head`) and writes `testdata/nanbeige_tiny_text_golden.json` in float64 eager (`TestAnchorNanbeigeTiny`:
argmax 47, 6-token continuation `[47 5 55 75 55 55]`, cosine `1.0000000000`).

### SenseNova Loop (`sensenova_loop`)

`testdata/anchor_sensenova_loop.py` builds `testdata/sensenova-loop-tiny/` from upstream `sensenova/SenseNova-Loop-9B-Preview`
(`modeling_sensenova_loop.py`, Apache-2.0: `qwen3_5_text` 3:1 Gated DeltaNet / full-attention backbone with
`loop_settings` `[1,5) x 2` over 6 physical layers → 10 execution steps and 2-stream Manifold-Constrained
Hyper-Connections `mhc` over `[1,5)` with 20 log-space Sinkhorn iterations) and writes
`testdata/sensenova_loop_tiny_text_golden.json` in float32 eager (`TestAnchorSenseNovaLoopTiny`: argmax 109,
6-token continuation `[109 24 111 108 108 21]`, cosine `1.0000000000`, max abs diff `3.053e-06`).

### Inkling 2 Loop (`inkling2_loop`)

`testdata/inkling2_loop_tiny_golden.json.gz` is copied verbatim from goinfer's
`decoder/testdata/inkling2-loop-tiny/golden.json.gz` (goinfer commit `9982a0e8b`, generated by
`scripts/pin_tiny_head_dim.py` from Hugging Face `transformers` commit `8e094f8970a60ca83052e2c199783b247b8fc13e`
`Inkling2LoopForCausalLM`, CPU float32 eager: 6 physical layers alternating `hybrid_sliding` and `hybrid` full
attention, core `[2, 4)` run 3 passes → 10 layer visits, block attention residuals of size 2, decoupled
`head_dim = swa_head_dim = 32`, `sliding_window_size = 4`, `d_rel = 4`, `rel_extent = 8`, `log_scaling_n_floor = 4`,
`log_scaling_alpha = 0.5`, `conv_kernel_size = 4`, 8-expert top-2 sigmoid SITU MoE with `route_scale = 8.0`,
unpadded vocab `90` of `96`, `final_logit_softcapping = 5.0`, over a 12-token prompt). Because goinfer committed only
the F32 GGUF (`decoder/testdata/inkling2-loop-tiny/inkling2-loop-tiny.gguf`, converted by `llama.cpp` `9fa7a33cbb`
`conversion/inkling2.py`), `testdata/inkling2-loop-tiny/model.safetensors` and `config.json` invert that lossless F32
GGUF mapping back to canonical Hugging Face `Inkling2LoopForCausalLM` safetensors layout (all 173 tensors bit-exact
F32). `TestAnchorInkling2LoopTiny` checks all 10 visits × 12 positions (worst cosine `1.0000000000`, max abs diff
`1.986e-05` on float32 states of magnitude up to 17.3) and all 12 positions' logits (12/12 argmax exact, last argmax
`59`, worst cosine `1.0000000000`, max abs diff `4.713e-06`, last-position diff `4.446e-06`).
