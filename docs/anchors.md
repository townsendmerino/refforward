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

## Vision goldens (from goinfer)

| golden in `testdata/` | script | goinfer commit |
|---|---|---|
| `siglip_vision_golden.json` (+ `siglip-tiny/`) | `scripts/pin_siglip_vision.py` | `c14d53cef` |
| `siglip2_naflex_golden.json` (+ `siglip2-naflex-tiny/`) | `scripts/pin_siglip2_naflex_tiny.py` | `c14d53cef` |
| `pixtral_vision_golden.json` (+ `pixtral-vision-tiny/`) | `scripts/pin_pixtral_vision.py` | `c14d53cef` |
| `pixtral_projector_golden.json` (+ `pixtral-projector-tiny/config.json`) | `scripts/pin_pixtral_projector.py` | `c14d53cef` |
| `lfm2vl_projector_golden.json` | `scripts/pin_lfm2vl_tiny.py` | `c14d53cef` |

### LFM2-VL projector options with no committed golden

`lfm2vl_projector_golden.json` has `downsample_factor=2`, `projector_hidden_act="gelu"`, `projector_bias=true`, `projector_use_layernorm=false`, and embeds its weights in JSON. Other options (safetensors loading via `LoadLFM2VLProjector`, `projector_use_layernorm=true`, `projector_bias=false`, `downsample_factor` 1 and 3, `projector_hidden_act` `"silu"` / `"gelu_pytorch_tanh"`) have synthetic tests and were compared once outside the test suite with HF `Lfm2VlMultiModalProjector` (transformers 5.16.1) run in float64 on 3 random models; all agree with refforward to 2.2e-15.

### Pixtral tower and projector options with no committed golden

`pixtral-vision-tiny` has `hidden_act="silu"`, `rope_theta=10000`, `head_dim=16`, and `num_channels=3`; `pixtral_projector_golden.json` has `spatial_merge_size=2`, `projector_hidden_act="gelu"`, `multimodal_projector_bias=false`, and embeds its weights in JSON. Other options (tower: `hidden_act="gelu"`, `rope_theta=1e6`, 1 channel, `head_dim=10`, non-multiple image dimensions, 3 images; projector: safetensors loading via `LoadPixtralProjector`, `multimodal_projector_bias=true`, `spatial_merge_size=3`, `projector_hidden_act` `"silu"` / `"gelu_pytorch_tanh"`, `rms_norm_eps=1e-4`) have synthetic tests and were compared once outside the test suite with HF `PixtralVisionModel` and `Mistral3MultiModalProjector` (transformers 5.16.1) run in float64; all agree with refforward to 7.1e-15 (tower) and 1.3e-15 (projector).

### SigLIP and SigLIP2 NaFlex options with no committed golden

`siglip-tiny` has `hidden_act="gelu_pytorch_tanh"`, `layer_norm_eps=1e-6`, `num_channels=3`, `patch_size=8`, and its golden checks `last_hidden_state` only. `siglip2-naflex-tiny` has `vision_use_head=false`, `num_patches=16`, and `hidden_act="gelu_pytorch_tanh"`. Other options (`hidden_act` `"gelu"` and `"quick_gelu"`, other channel/patch/table sizes and `layer_norm_eps`, and `SiglipMultiheadAttentionPoolingHead` / `Siglip2MultiheadAttentionPoolingHead` `pooler_output` with padding masks) have synthetic tests and were compared once outside the test suite with HF `SiglipVisionModel` and `Siglip2VisionModel` (transformers 5.16.1) run in float64 on 3 random models each; all agree with refforward to 2.0e-15 on both `last_hidden_state` and `pooler_output`.
