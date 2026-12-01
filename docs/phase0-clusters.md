# Phase 0: Python Oracle Survey and Architecture Clusters

Survey of every Python script in `goinfer/scripts/` that imports `torch`, `transformers`,
`safetensors`, or `numpy` (209 scripts, AST-verified across 325 `.py` files) and every
script in `aikit/scripts/oracle/` (25 scripts total: 18 directly importing those four
packages plus 7 importing `sentence_transformers`, `model2vec`, or `tokenizers`).

## Tagging legend

- **forward-oracle** — runs a model, tower, or layer forward pass and emits reference
  tensors (logits, hidden states, pooled embeddings, continuations, or op outputs).
- **weight-space** — builds, converts, shards, unpacks, or analyzes weights/codebooks
  without running a forward pass.
- **probe** — one-off debugging, trace diffing, grading, acceptance measurement, or
  non-forward oracle (tokenizer, chat/tool template, image/audio preprocessing, served
  client); retire or keep outside `refforward`, do not port.

---

## 1. Script inventory (234 scripts)

### 1a. `goinfer/scripts/` (209 scripts)

| Script | Repo | Kind | Architecture | What it emits |
| --- | --- | --- | --- | --- |
| `anchor_e4b_hf.py` | goinfer | probe | gemma4 (E4B) | One-off HF f32 disagreement dump (`e4b-anchor/dump.json`) |
| `anchor_s10h_hf.py` | goinfer | probe | qwen3_vl | One-off HF f32 anchor summary (`anchor-summary.json`, `.meta.json`) |
| `build_clef_head_golden.py` | goinfer | forward-oracle | clef (JointSchemaHead) | Clef joint-head golden from real D10 backbone hidden states (`golden.json`) |
| `convert_dflash_f32.py` | goinfer | weight-space | dflash | Converts bf16 DFlash drafter safetensors to f32 |
| `diff_gemma4_12b.py` | goinfer | probe | gemma4 (12B) | Per-layer cosine/norm diff between goinfer and HF trace JSONs |
| `diff_mellum_layers.py` | goinfer | probe | mellum2 | Per-layer residual comparison vs HF (`layers_cos.json`) |
| `dump_gemma4_12b_trace.py` | goinfer | probe | gemma4 (12B) | Per-layer bf16 activation trace for K=V debugging (`gemma4_12b_trace.json`) |
| `extract_mxfp4_golden.py` | goinfer | weight-space | gpt_oss (MXFP4) | Bit-exactness fixture for MXFP4 weight unpacker |
| `g31b_controls.py` | goinfer | probe | gemma4 (31B) | Plumbing control checks for step (b') evaluation |
| `g31b_grade.py` | goinfer | probe | gemma4 (31B) | Offline grader comparing `.seqs.json` runs (`.grade.json`) |
| `g31b_hf_stream.py` | goinfer | forward-oracle | gemma4 (31B) | Layer-streamed HF f32 reference forward for Gemma 4 31B |
| `gemma4_int8_restore_probe.py` | goinfer | weight-space | gemma4 (26B-A4B) | Offline int8-per-row restorage weight reconstruction probe |
| `gemma4_quant_recon.py` | goinfer | weight-space | gemma4 (26B-A4B) | Offline int4 weight reconstruction experiment (numpy) |
| `gemma4_scale_probe.py` | goinfer | weight-space | gemma4 (26B-A4B) | Offline symmetric vs affine weight-scale reconstruction probe |
| `gen_chat_goldens.py` | goinfer | probe | multi-family (chat) | HF `apply_chat_template` byte-exact goldens (`{fam}.json`) |
| `gen_tool_goldens.py` | goinfer | probe | multi-family (tools) | HF `apply_chat_template(tools=...)` goldens (`tools_{fam}.json`) |
| `gptoss_hf_oracle.py` | goinfer | forward-oracle | gpt_oss (20B) | Real-checkpoint HF logits golden (`gptoss_20b_golden.json`) |
| `gptoss_tiny_golden.py` | goinfer | forward-oracle | gpt_oss | Tiny random GptOss checkpoint (GGUF) + logits golden (`gptoss_tiny_golden.json`) |
| `head_precision_grade.py` | goinfer | probe | multi-family | Offline grader for `--embed-int4` option D (`result.json`) |
| `head_precision_hf.py` | goinfer | probe | multi-family | One-off HF measurement for `--embed-int4` option D (`meta.json`) |
| `hf_router_flips.py` | goinfer | probe | mellum2 | One-off probe of HF top-8 MoE router flips |
| `inkling2/compare_real.py` | goinfer | probe | inkling2_loop | Diffs goinfer per-visit `visits.bin` vs llama.cpp `l_out-*.bin` |
| `inkling2/pin_chat.py` | goinfer | probe | inkling2_loop (chat) | HF `apply_chat_template` goldens (`inkling2_chat_goldens.json`) |
| `inkling2/pin_ops.py` | goinfer | forward-oracle | inkling2_loop (ops) | Per-op tensors: clip, logscale, block-attn-res mix, message gate, short-conv (`ops_golden.json`) |
| `inkling2/pin_tiny.py` | goinfer | forward-oracle | inkling2_loop | Tiny random checkpoint + per-visit layer outputs and logits (`golden.json`) |
| `kda_oracle.py` | goinfer | forward-oracle | kda (op) | NumPy sequential reference transcription of Kimi Delta Attention recurrence |
| `make_gemma4_moe_unified.py` | goinfer | weight-space | gemma4 (MoE) | Repacks tiny gemma4-MoE safetensors into unified `ForConditionalGeneration` layout |
| `make_resample_clips.py` | goinfer | probe | audio (resample) | Offline resampled WAV clips + `.provenance.json` |
| `mk_phi3_synth.py` | goinfer | weight-space | phi3 | Writes random safetensors at phi3-mini-4k dims (no forward golden) |
| `mx_mtp_accept.py` | goinfer | probe | qwen3_5_moe (MTP) | Offline CPU acceptance measurement of MTP draft head (`route-trace.json.gz`) |
| `pin_bailing_hybrid_tiny.py` | goinfer | forward-oracle | bailing_hybrid | Tiny checkpoint + forward logits (`bailing_hybrid_forward_golden.json`, `*_full.json`) |
| `pin_chat_think_history.py` | goinfer | probe | multi-family (chat) | HF chat template reasoning-history goldens |
| `pin_chat_think_modes.py` | goinfer | probe | multi-family (chat) | HF chat template thinking-mode goldens |
| `pin_clef_d10.py` | goinfer | forward-oracle | clef + qwen3_5 | Clef-flash records, encoder outputs, `last_hidden_state`, per-option probs (`probs_f32.jsonl`, `probs_bf16.jsonl`) |
| `pin_clef_e2e_tiny.py` | goinfer | forward-oracle | clef + qwen3_5 | Tiny e2e Clef head safetensors + pipeline golden (`golden.json`) |
| `pin_clef_head_synthetic.py` | goinfer | forward-oracle | clef (JointSchemaHead) | Synthetic development golden for `JointSchemaHead` on random hidden states (`golden.json`) |
| `pin_clef_mq.py` | goinfer | forward-oracle | clef + qwen3_5 | Multi-question (5-Q) Clef-flash f32 reference probs (`probs_f32.jsonl`) |
| `pin_cohere2_r7b.py` | goinfer | forward-oracle | cohere2 | Real Command-R7B logits + continuation (`cohere2_r7b_golden.json.gz`) |
| `pin_cohere2_tiny.py` | goinfer | forward-oracle | cohere2 | Tiny random checkpoint + last logits + continuation (`cohere2_tiny_golden.json`) |
| `pin_cohere_aya.py` | goinfer | forward-oracle | cohere | Real Aya-Expanse-8B logits + continuation (`cohere_aya_golden.json.gz`) |
| `pin_cohere_tiny.py` | goinfer | forward-oracle | cohere | Tiny random checkpoint + last logits + continuation (`cohere_tiny_golden.json`) |
| `pin_decisions_d0.py` | goinfer | forward-oracle | jev (qwen3_5 + LoRA + head) | Real JEV-9B bf16/f32 distributions (`jev9b_ref_bf16.jsonl`, `jev9b_ref_f32.jsonl`, `route_a_b0.jsonl`) |
| `pin_decisions_head_tiny.py` | goinfer | forward-oracle | jev (qwen3_5 + LoRA + head) | Tiny JEV judge dir + unmerged LoRA + 24-slot head golden (`head_tiny_golden.json`) |
| `pin_decisions_truncation.py` | goinfer | probe | jev (tokenizer) | State-truncation token-ID golden (`truncation_golden.json`) |
| `pin_deepseek_moonlight.py` | goinfer | forward-oracle | deepseek_v3 | Real Moonlight-16B-A3B bf16 logits + continuation (`deepseek_moonlight_golden.json.gz`) |
| `pin_deepseek_tiny.py` | goinfer | forward-oracle | deepseek_v3 | Tiny DeepSeek-V3 checkpoint + logits + continuation (`deepseek_tiny_text_golden.json`) |
| `pin_deepseek_v2lite.py` | goinfer | forward-oracle | deepseek_v2 | Real DeepSeek-V2-Lite bf16 logits + continuation (`deepseek_v2lite_golden.json`) |
| `pin_dflash_trace.py` | goinfer | forward-oracle | dflash (Qwen3-4B) | Per-layer trunk outputs + draft logits (`dflash_qwen3_4b_golden.json`, `*_ref.safetensors`) |
| `pin_dspark_trace.py` | goinfer | forward-oracle | dspark (Qwen3-4B) | Trunk + base/Markov logits + confidence (`dspark_qwen3_4b_golden.json`, `*_ref.safetensors`) |
| `pin_embeddinggemma2_audio.py` | goinfer | forward-oracle | embedding_gemma2 (audio) | Real audio embeddings + log-mel + tower stages (`golden.json`, `*.f32`) |
| `pin_embeddinggemma2_real.py` | goinfer | forward-oracle | embedding_gemma2 (text) | Real normalized 768-d embeddings + Matryoshka truncation recall (`golden.json`) |
| `pin_embeddinggemma2_tiny.py` | goinfer | forward-oracle | embedding_gemma2 (text) | Tiny checkpoint + per-layer hidden states, mean-pooled & L2-norm embeddings in f32/f64 (`golden.json`) |
| `pin_embeddinggemma2_vision.py` | goinfer | forward-oracle | embedding_gemma2 (vision) | Real image embeddings + tower stages |
| `pin_flint_tiny.py` | goinfer | forward-oracle | flint | Tiny checkpoint + forward & window-boundary goldens (`flint_tiny_golden.json`) |
| `pin_gemma12_real.py` | goinfer | forward-oracle | gemma, gemma2 | Real Gemma-2B / CodeGemma-2B / Gemma-2-2B f32 goldens (`gemma12_real_golden.json.gz`) |
| `pin_gemma3_4b_text.py` | goinfer | forward-oracle | gemma3 | Real Gemma-3-4B text-only logits (`gemma3_4b_text_golden.json.gz`) |
| `pin_gemma3_real.py` | goinfer | forward-oracle | gemma3_vl | Real Gemma-3-4B VL image+text golden (`gemma3_real_golden.json.gz`) |
| `pin_gemma3_vl_image.py` | goinfer | forward-oracle | gemma3_vl | Tiny Gemma 3 VL image->logits golden (`gemma3_vl_tiny_image_golden.json`) |
| `pin_gemma3_vl_tiny.py` | goinfer | forward-oracle | gemma3_vl | Tiny Gemma 3 VL checkpoint + text-only golden (`gemma3_vl_tiny_text_golden.json`) |
| `pin_gemma4_12b.py` | goinfer | forward-oracle | gemma4 (12B) | Real Gemma 4 12B bf16 logits + continuation (`gemma4_12b_forward_golden.json`) |
| `pin_gemma4_audio_tiny.py` | goinfer | forward-oracle | gemma4_audio | Tiny audio tower checkpoint + log-mel & per-stage outputs (`golden.json.gz`) |
| `pin_gemma4_dense_scaled.py` | goinfer | forward-oracle | gemma4 (dense) | Scaled random dense Gemma 4 checkpoint + golden (`gemma4_dense_scaled_golden.json`) |
| `pin_gemma4_dense_twogeom.py` | goinfer | forward-oracle | gemma4 (dense, K=V) | Tiny dual-geometry K=V Gemma 4 checkpoint + golden (`gemma4_dense_twogeom_golden.json`) |
| `pin_gemma4_e2b_audio.py` | goinfer | forward-oracle | gemma4_audio (E2B) | Real E2B audio tower + `embed_audio` golden (`golden.json`) |
| `pin_gemma4_e2b_audio_full.py` | goinfer | forward-oracle | gemma4 (E2B audio+text) | Real E2B end-to-end audio+text f32 argmax (`ids.json`, `hf_argmax.json`) |
| `pin_gemma4_emodel_tiny.py` | goinfer | forward-oracle | gemma4 (E-model) | Tiny PLE + KV-sharing + double-wide MLP checkpoint + per-pos logits (`gemma4_emodel_tiny_golden.json`) |
| `pin_gemma4_forward.py` | goinfer | forward-oracle | gemma4 (E2B) | Real E2B text-only last logits (`gemma4_forward_golden.json`) |
| `pin_gemma4_moe_ffn.py` | goinfer | forward-oracle | gemma4 (MoE FFN op) | Isolated parallel dense+MoE FFN sub-block golden (`gemma4_moe_ffn_golden.json`) |
| `pin_gemma4_moe_forward.py` | goinfer | forward-oracle | gemma4 (MoE) | Tiny Gemma 4 MoE checkpoint + logits + continuation (`gemma4_moe_forward_golden.json`) |
| `pin_gemma4_moe_kv_forward.py` | goinfer | forward-oracle | gemma4 (MoE, K=V) | Tiny Gemma 4 MoE + global K=V checkpoint + golden (`gemma4_moe_kv_forward_golden.json`) |
| `pin_gemma4_moe_scaled.py` | goinfer | weight-space | gemma4 (MoE) | Scaled random sharded Gemma 4 MoE fixture for expert-cache test (no HF golden) |
| `pin_gemma4_old.py` | goinfer | probe | gemma4 (chat) | Legacy Gemma 4 chat template golden |
| `pin_gemma4_preprocess_pixels.py` | goinfer | probe | gemma4 (preprocess) | `Gemma4ImageProcessor` pixel preprocessing golden |
| `pin_gemma4_vision.py` | goinfer | forward-oracle | gemma4_vision | Tiny vision tower + embedder checkpoint + soft tokens (`gemma4_vision_golden.json`) |
| `pin_gemma4_vision_real.py` | goinfer | forward-oracle | gemma4_vision (E2B) | Real E2B vision tower + embedder soft tokens (`gemma4_vision_real_golden.json.gz`) |
| `pin_gemma4_vision_real_26b.py` | goinfer | forward-oracle | gemma4_vision (26B) | Real 26B vision tower (`standardize=true`) golden (`gemma4_vision_real_26b_golden.json.gz`) |
| `pin_gemma4_vl_bidir_image.py` | goinfer | forward-oracle | gemma4_vl | Tiny bidir-vision Gemma 4 VL image->logits golden (`gemma4_vl_bidir_tiny_image_golden.json`) |
| `pin_gemma4_vl_bidir_scaled.py` | goinfer | forward-oracle | gemma4_vl | Scaled bidir-vision Gemma 4 VL checkpoint + text & image goldens |
| `pin_gemma4_vl_bidir_tiny.py` | goinfer | forward-oracle | gemma4_vl | Tiny bidir-vision Gemma 4 VL checkpoint + text golden (`gemma4_vl_bidir_tiny_text_golden.json`) |
| `pin_gemma4_vl_image.py` | goinfer | forward-oracle | gemma4_vl | Tiny Gemma 4 VL image->logits golden (`gemma4_vl_tiny_image_golden.json`) |
| `pin_gemma4_vl_tiny.py` | goinfer | forward-oracle | gemma4_vl | Tiny Gemma 4 VL checkpoint + text golden (`gemma4_vl_tiny_text_golden.json`) |
| `pin_gemma_tiny.py` | goinfer | forward-oracle | gemma, gemma2 | Tiny Gemma 1, Gemma 2, Gemma 2-hd checkpoints + forward goldens |
| `pin_gemma_tiny_gguf.py` | goinfer | weight-space | gemma, gemma2 | Converts tiny Gemma 1/2 safetensors to F32 GGUF |
| `pin_glm_ocr_e2e.py` | goinfer | forward-oracle | glm_ocr (VL) | Real GLM-OCR end-to-end f32 golden (`golden_{name}.json.gz`) |
| `pin_glm_ocr_tiny.py` | goinfer | forward-oracle | glm_ocr (text) | Tiny checkpoint + text golden, m-RoPE golden, cos/sin op golden |
| `pin_glm_ocr_tokenizer.py` | goinfer | probe | glm_ocr (tokenizer) | HF tokenization golden (`glm_ocr_tokenizer_golden.json`) |
| `pin_glm_ocr_vision.py` | goinfer | forward-oracle | glm_ocr_vision | Tiny/real vision tower checkpoint + merged features (`glm_ocr_vision_golden.json` / `.f32`) |
| `pin_glm_tiny.py` | goinfer | forward-oracle | glm4_moe | Tiny GLM-4.5 checkpoint + text logits + continuation (`glm_tiny_text_golden.json`) |
| `pin_glm_tiny_bias.py` | goinfer | forward-oracle | glm4_moe | Tiny GLM-4.5 with `attention_bias=True` + golden (`glm_tiny_bias_text_golden.json`) |
| `pin_glm_tiny_gguf.py` | goinfer | weight-space | glm4_moe | Converts tiny GLM-4.5 safetensors to F32 GGUF |
| `pin_gpt2_real.py` | goinfer | forward-oracle | gpt2 | Real GPT-2 small f32 logits (`gpt2_forward_golden.json`, `*_full.json`) |
| `pin_granite_dense_real.py` | goinfer | forward-oracle | granite (dense) | Real dense Granite 4.2 logits + continuation (`granite_dense_real_golden.json.gz`) |
| `pin_granite_dense_tiny.py` | goinfer | forward-oracle | granite (dense) | Tiny dense Granite 4.2 checkpoint + forward logits (`granite_dense_forward_golden.json`) |
| `pin_granite_mamba.py` | goinfer | forward-oracle | granitemoehybrid (Mamba-2 op) | Isolated single Mamba-2 layer weights + output (`granite_mamba_golden.json`) |
| `pin_granite_real.py` | goinfer | forward-oracle | granitemoehybrid | Real Granite-4.0-H-Tiny bf16 logits + continuation (`granite_real_golden.json.gz`) |
| `pin_granite_tiny.py` | goinfer | forward-oracle | granitemoehybrid | Tiny Granite-4.0-H checkpoint + logits + continuation (`granite_tiny_text_golden.json`) |
| `pin_harmony_history.py` | goinfer | probe | gpt_oss (chat) | HF chat template history golden for Harmony format |
| `pin_harmony_tools.py` | goinfer | probe | gpt_oss (tools) | HF tool-calling template golden for Harmony format |
| `pin_internlm2_real.py` | goinfer | forward-oracle | internlm2 | Real InternLM2.5-1.8B logits + continuation (`internlm2_real_golden.json.gz`) |
| `pin_internlm2_tiny.py` | goinfer | forward-oracle | internlm2 | Tiny grouped-interleaved `wqkv` checkpoint + golden (`internlm2_tiny_text_golden.json`) |
| `pin_internlm3_tiny.py` | goinfer | forward-oracle | internlm3 | Tiny Llama + `dynamic` NTK config checkpoint + golden (`internlm3_tiny_text_golden.json`) |
| `pin_kda_rehearsal.py` | goinfer | forward-oracle | kda (op) | Reference `naive_recurrent_kda` + gate op golden (`kda_rehearsal_golden.json`) |
| `pin_kimi_tiny.py` | goinfer | forward-oracle | kimi_k2 (deepseek_v3) | Tiny Kimi-K2-shaped DeepSeek-V3 checkpoint + golden (`kimi_tiny_text_golden.json`) |
| `pin_laguna_tiny.py` | goinfer | forward-oracle | laguna (xs21, xs2, m1) | Three tiny checkpoints + text goldens (`laguna_{tag}_tiny_text_golden.json`) |
| `pin_lfm2_real.py` | goinfer | forward-oracle | lfm2 | Real LFM2.5-2.6B logits + continuation (`lfm2_real_golden.json.gz`) |
| `pin_lfm2_tiny.py` | goinfer | forward-oracle | lfm2 | Tiny LFM2 short-conv+attn checkpoint + golden (`lfm2_tiny_text_golden.json`) |
| `pin_lfm2vl_real.py` | goinfer | forward-oracle | lfm2_vl | Real LFM2.5-VL image+text reference (`ids.json`, `golden.json`) |
| `pin_lfm2vl_tiny.py` | goinfer | forward-oracle | lfm2_vl (projector + layout) | Layout + `Lfm2VlMultiModalProjector` goldens (`lfm2vl_layout_golden.json`, `lfm2vl_projector_golden.json`) |
| `pin_llama4_tiny.py` | goinfer | forward-oracle | llama4 | Tiny Llama 4 iRoPE + MoE checkpoint + golden (`llama4_tiny_text_golden.json`) |
| `pin_llama_attnfa_tiny.py` | goinfer | weight-space | llama | Builds tiny `head_dim=128` Llama safetensors for Metal self-hash test (no golden) |
| `pin_llama_real.py` | goinfer | forward-oracle | llama | Real TinyLlama-1.1B f32 logits + continuation (`llama_real_golden.json`) |
| `pin_llama_tiny.py` | goinfer | forward-oracle | llama | Tiny Llama checkpoint + logits + continuation (`llama_tiny_text_golden.json`) |
| `pin_mellum2.py` | goinfer | forward-oracle | mellum2 | Real Mellum2-12B-A2.5B bf16 chat + past-window goldens (`*_forward_golden.json`, `*_window_golden.json`) |
| `pin_ministral3_real.py` | goinfer | forward-oracle | ministral3 (mistral3 text) | Real Ministral 3 text-only golden (`ministral3_real_golden.json.gz`) |
| `pin_ministral3_tiny.py` | goinfer | forward-oracle | ministral3 | Tiny Ministral 3 (YaRN + `llama_4_scaling_beta`) checkpoint + golden |
| `pin_mistral_real.py` | goinfer | forward-oracle | mistral | Real TinyMistral-248M f32 logits + continuation (`mistral_real_golden.json`) |
| `pin_mistral_tiny_window.py` | goinfer | forward-oracle | mistral (sliding) | Tiny Mistral (`sliding_window=16`) checkpoint + golden (`mistral_tiny_window_golden.json`) |
| `pin_mixtral_tiny.py` | goinfer | forward-oracle | mixtral | Tiny Mixtral MoE checkpoint + forward golden (`mixtral_forward_golden.json`, `*_full.json`) |
| `pin_nemotron35lightning_real.py` | goinfer | forward-oracle | nemotron_h (MoE) | Real Nemotron-3.5-Lightning-30B-A3B bf16 golden (`nemotron35lightning_real_golden.json`) |
| `pin_nemotron3nano_real.py` | goinfer | forward-oracle | nemotron_h (MoE) | Real Nemotron-3-Nano-30B-A3B bf16 golden (`nemotron3nano_real_golden.json.gz`) |
| `pin_nemotron3nano_tiny.py` | goinfer | forward-oracle | nemotron_h (MoE) | Tiny Nemotron 3 Nano MoE checkpoint + golden (`nemotron3nano_tiny_text_golden.json`) |
| `pin_nemotron_real.py` | goinfer | forward-oracle | nemotron_h (dense) | Real Nemotron-Nano-9B-v2 bf16 golden (`nemotron_real_golden.json.gz`) |
| `pin_nemotron_tiny.py` | goinfer | forward-oracle | nemotron_h (dense) | Tiny Nemotron-H checkpoint + golden (`nemotron_tiny_text_golden.json`) |
| `pin_olmo3_real.py` | goinfer | forward-oracle | olmo3 | Real Olmo 3 golden (`olmo3_real_golden.json.gz`) |
| `pin_olmo3_tiny.py` | goinfer | forward-oracle | olmo3 | Tiny Olmo 3 checkpoint + forward golden (`olmo3_forward_golden.json`, `*_full.json`) |
| `pin_olmo_hybrid_real.py` | goinfer | forward-oracle | olmo_hybrid | Real Olmo Hybrid golden (`olmo_hybrid_real_golden.json.gz`) |
| `pin_olmo_hybrid_tiny.py` | goinfer | forward-oracle | olmo_hybrid | Tiny Olmo Hybrid checkpoint + forward golden (`olmo_hybrid_forward_golden.json`, `*_full.json`) |
| `pin_phi3_mini.py` | goinfer | forward-oracle | phi3 | Real Phi-3-mini-4k f32 golden (`phi3_mini_golden.json`) |
| `pin_phi3_tiny.py` | goinfer | forward-oracle | phi3 | Tiny Phi-3 fused-qkv/gate_up checkpoint + golden (`phi3_tiny_text_golden.json`) |
| `pin_pixtral_projector.py` | goinfer | forward-oracle | mistral3 (projector) | Tiny `Mistral3MultiModalProjector` checkpoint + golden (`pixtral_projector_golden.json`) |
| `pin_pixtral_real.py` | goinfer | forward-oracle | mistral3 (Pixtral VL) | Real Ministral 3 VL image+text reference (`ids.json`, `golden.json`) |
| `pin_pixtral_vision.py` | goinfer | forward-oracle | pixtral_vision | Tiny Pixtral ViT checkpoint + per-stage outputs (`pixtral_vision_golden.json`) |
| `pin_prompt_hidden.py` | goinfer | forward-oracle | qwen3_5, qwen3_5_moe | Final-norm last-position hidden states (`prompt_hidden_golden.json`) |
| `pin_prompt_hidden_all.py` | goinfer | forward-oracle | qwen3_5, qwen3_5_moe | Final-norm all-position hidden states (`prompt_hidden_all_golden.json`) |
| `pin_qwen25_tools.py` | goinfer | probe | qwen2 (tools) | ChatML Hermes multi-tool template golden |
| `pin_qwen25vl_image.py` | goinfer | forward-oracle | qwen2_5_vl | Tiny Qwen2.5-VL image->logits golden (`qwen25vl_tiny_image_golden.json`) |
| `pin_qwen25vl_preprocess.py` | goinfer | probe | qwen2_5_vl (preprocess) | `Qwen2_5_VLImageProcessor` pixel/grid goldens |
| `pin_qwen25vl_real.py` | goinfer | forward-oracle | qwen2_5_vl | Real Qwen2.5-VL-3B golden (`qwen25vl_real_golden.json.gz`) |
| `pin_qwen25vl_tiny.py` | goinfer | forward-oracle | qwen2_5_vl | Tiny Qwen2.5-VL checkpoint + text-only golden (`qwen25vl_tiny_text_golden.json`) |
| `pin_qwen2_real.py` | goinfer | forward-oracle | qwen2 | Real Qwen2.5-0.5B f32 logits + continuation (`qwen2_real_golden.json.gz`) |
| `pin_qwen2moe_real.py` | goinfer | forward-oracle | qwen2_moe | Real Qwen1.5-MoE-A2.7B bf16 golden (`qwen2moe_real_golden.json.gz`) |
| `pin_qwen35_deltanet.py` | goinfer | forward-oracle | qwen3_5_moe (DeltaNet op) | Single Gated DeltaNet layer weights + output (`qwen35_deltanet_golden.json`) |
| `pin_qwen35_forward.py` | goinfer | forward-oracle | qwen3_5_moe | Tiny Qwen3.5/3.6-MoE checkpoint + logits + continuation (`qwen35_forward_golden.json`) |
| `pin_qwen35_lora.py` | goinfer | forward-oracle | qwen3_5 (LoRA) | PEFT merged LoRA final-norm hidden states (`qwen35_lora_golden.json`) |
| `pin_qwen35_slice.py` | goinfer | forward-oracle | qwen3_5_moe | 4-layer f32 slice of real Qwen3.6-35B-A3B (`slice4_f32.json`) |
| `pin_qwen35_tools.py` | goinfer | probe | qwen3_5 (tools) | Native Qwen3.5 tool-calling template golden |
| `pin_qwen35_vl_preprocess.py` | goinfer | probe | qwen3_5_vl (preprocess) | NumPy image preprocessing golden (`qwen35vl_preprocess_golden.json`) |
| `pin_qwen35_vl_real.py` | goinfer | forward-oracle | qwen3_5_vl | Real Qwen3.5+ VL f32 greedy goldens (`{name}_{k}.json`) |
| `pin_qwen35_vl_tiny.py` | goinfer | forward-oracle | qwen3_5_vl | Tiny Qwen3.5 VL checkpoint + image golden (`qwen35vl_tiny_image_golden.json`) |
| `pin_qwen3_5_forward.py` | goinfer | forward-oracle | qwen3_5 (dense) | Tiny dense Qwen3.5/3.8 checkpoint + golden (`qwen3_5_tiny_text_golden.json`) |
| `pin_qwen3_embedding.py` | goinfer | forward-oracle | qwen3 (embed) | Real Qwen3-Embedding-0.6B last-token L2-norm embeddings (`qwen3_embedding_golden.json`) |
| `pin_qwen3_real.py` | goinfer | forward-oracle | qwen3 | Real Qwen3-1.7B f32 logits + continuation (`qwen3_real_golden.json.gz`) |
| `pin_qwen3asr_features.py` | goinfer | probe | qwen3_asr (audio FE) | `Qwen3ASRFeatureExtractor` log-mel golden (`meta.json`) |
| `pin_qwen3asr_real.py` | goinfer | forward-oracle | qwen3_asr | Real Qwen3-ASR-0.6B audio tower + projector golden |
| `pin_qwen3asr_tiny.py` | goinfer | forward-oracle | qwen3_asr | Tiny Qwen3-ASR checkpoint + audio tower/projector golden |
| `pin_qwen3moe_real.py` | goinfer | forward-oracle | qwen3_moe | Real Qwen3-30B-A3B bf16 golden (`qwen3moe_real_golden.json.gz`) |
| `pin_qwen3moe_tiny.py` | goinfer | forward-oracle | qwen3_moe | Tiny Qwen3-MoE checkpoint + forward golden (`qwen3moe_forward_golden.json`, `*_full.json`) |
| `pin_qwen3moe_tiny_k3.py` | goinfer | forward-oracle | qwen3_moe | Top-k=3 variant tiny Qwen3-MoE checkpoint + golden (`qwen3moe_k3_forward_golden.json`) |
| `pin_qwen3next_real.py` | goinfer | forward-oracle | qwen3_next | Real Qwen3-Next-80B-A3B bf16 golden (`qwen3next_real_golden.json.gz`) |
| `pin_qwen3next_tiny.py` | goinfer | forward-oracle | qwen3_next | Tiny Qwen3-Next checkpoint + golden (`qwen3next_tiny_text_golden.json`) |
| `pin_qwen3vl_image_real.py` | goinfer | forward-oracle | qwen3_vl | Real Qwen3-VL image+text f32 argmax (`inputs.json`, `hf_argmax.json`) |
| `pin_qwen3vl_real.py` | goinfer | forward-oracle | qwen3_vl (text) | Real Qwen3-VL-2B text-only golden (`qwen3vl_real_golden.json.gz`) |
| `pin_qwen3vl_tiny.py` | goinfer | forward-oracle | qwen3_vl (text) | Tiny Qwen3-VL checkpoint + text-only golden (`qwen3vl_tiny_text_golden.json`) |
| `pin_qwen3vl_tower_real.py` | goinfer | forward-oracle | qwen3_vl_vision | Real Qwen3-VL-2B vision tower per-stage golden (`golden.json`) |
| `pin_qwen3vl_vision_tiny.py` | goinfer | forward-oracle | qwen3_vl_vision | Tiny Qwen3-VL vision tower with DeepStack checkpoint + golden (`golden.json.gz`) |
| `pin_qwen3vlmoe_tiny.py` | goinfer | forward-oracle | qwen3_vl_moe | Tiny Qwen3-VL-MoE checkpoint + text & image-spliced logits (`qwen3vlmoe_tiny_golden.json`) |
| `pin_resample_poly_golden.py` | goinfer | probe | audio (resample) | `scipy.signal.resample_poly` filter golden (`resample_poly_golden.json`) |
| `pin_sequential_oracle.py` | goinfer | forward-oracle | laguna, qwen3_5 | Disk-offloaded real bf16 goldens (`laguna_real_golden.json`, `qwen3_5_real_golden.json.gz`) |
| `pin_siglip2_naflex_tiny.py` | goinfer | forward-oracle | siglip2_naflex | Tiny SigLIP2 NaFlex ViT checkpoint + per-stage + resize goldens (`siglip2_naflex_golden.json`) |
| `pin_siglip_vision.py` | goinfer | forward-oracle | siglip_vision | Tiny SigLIP ViT checkpoint + `last_hidden_state` (`siglip_vision_golden.json`) |
| `pin_slice_oracle.py` | goinfer | forward-oracle | generic (e.g. laguna, qwen3_next) | N-layer real-weight slice golden (`{PREFIX}_{TAG}_slice_golden.json`) |
| `pin_smollm3_3b.py` | goinfer | forward-oracle | smollm3 | Real SmolLM3-3B golden (`smollm3_3b_golden.json.gz`) |
| `pin_smollm3_tiny.py` | goinfer | forward-oracle | smollm3 | Tiny SmolLM3 (per-layer NoPE) checkpoint + golden (`smollm3_forward_golden.json`) |
| `pin_spark2_5_real.py` | goinfer | forward-oracle | spark2_5 | Real Spark-X2.5-1.7B golden (`spark2_5_real_golden.json.gz`) |
| `pin_spark2_5_tiny.py` | goinfer | forward-oracle | spark2_5 | Tiny Spark-X2.5 checkpoint + golden (`spark2_5_tiny_text_golden.json`) |
| `pin_tekken.py` | goinfer | probe | mistral (tokenizer) | Mistral Tekken tokenizer golden |
| `pin_two_images_tiny.py` | goinfer | forward-oracle | gemma3_vl, gemma4_vl, qwen2_5_vl, qwen3_5_vl | Multi-image (2 images) VL goldens (`{k}_tiny_two_images_golden.json`) |
| `pin_voxtral_nolang.py` | goinfer | probe | voxtral (processor) | Processor transcription request IDs without language (`voxtral_nolang_ids.json`) |
| `pin_voxtral_real.py` | goinfer | forward-oracle | voxtral | Real Voxtral Mini 3B audio+text generation reference (`*.ids.json`, `*.gen.json`) |
| `pin_voxtral_tiny.py` | goinfer | forward-oracle | voxtral | Tiny Voxtral checkpoint + projector, logits, continuation |
| `pin_whisper_decoder_real.py` | goinfer | forward-oracle | whisper | Real Whisper generation reference (`libri.prompt.json`, `libri.gen.json`, `libri.lang.json`) |
| `pin_whisper_decoder_tiny.py` | goinfer | forward-oracle | whisper | Tiny Whisper decoder greedy golden (`{name}.greedy.json`) |
| `pin_whisper_features.py` | goinfer | probe | whisper (audio FE) | `WhisperFeatureExtractor` log-mel golden (`meta.json`) |
| `pin_whisper_longest.py` | goinfer | probe | whisper (audio FE) | `WhisperFeatureExtractor` long-clip golden (`meta.json`) |
| `pin_whisper_policy_real.py` | goinfer | forward-oracle | whisper | Real Whisper-small decoding-policy golden (`golden.json`) |
| `pin_whisper_policy_tiny.py` | goinfer | forward-oracle | whisper | Tiny Whisper decoding-policy golden (`policy_golden.json`) |
| `pin_whisper_real.py` | goinfer | forward-oracle | whisper (encoder) | Real Whisper encoder hidden states (`meta.json` + `.f32`) |
| `pin_whisper_tiny.py` | goinfer | forward-oracle | whisper | Tiny Whisper checkpoint + encoder golden (`golden.zip`) |
| `pin_whisper_ts_real.py` | goinfer | forward-oracle | whisper | Real Whisper-small timestamp decoding golden (`golden.json`) |
| `pin_whisper_ts_tiny.py` | goinfer | forward-oracle | whisper | Tiny Whisper timestamp decoding checkpoint + golden (`golden.json`) |
| `probe_tool_templates.py` | goinfer | probe | multi-family (tools) | Exploratory probe printing family tool-calling templates |
| `q3vlmoe_cuda_grade.py` | goinfer | probe | qwen3_vl_moe | Offline grader for CUDA paged-expert runs (`.cuda.grade.json`) |
| `q3vlmoe_grade.py` | goinfer | probe | qwen3_vl_moe | Offline grader for Qwen3-VL-MoE `.seqs.json` runs (`.grade.json`) |
| `q3vlmoe_hf_stream.py` | goinfer | forward-oracle | qwen3_vl_moe | Layer-streamed HF f32 forward reference for Qwen3-VL-MoE 30B |
| `q3vlmoe_stream_controls.py` | goinfer | probe | qwen3_vl_moe | Control checks for streamed 30B run (`controls.json`) |
| `qwen35vl_images.py` | goinfer | probe | qwen3_5_vl (images) | Procedural PNG generator helper (no model forward) |
| `ref_dflash_accept.py` | goinfer | probe | dflash | Reference acceptance-rate measurement for P10 kill-gate 2 |
| `ref_dspark_accept.py` | goinfer | probe | dspark | Reference acceptance-rate measurement for DSpark kill-gate 2 |
| `s10j_gate.py` | goinfer | probe | qwen3_vl | Instrument gate comparing Go dump vs served first-token distribution |
| `s14c4_grade.py` | goinfer | probe | qwen3_asr | Offline WER/sequence grader for Qwen3-ASR |
| `s14c4_hf.py` | goinfer | forward-oracle | qwen3_asr | Real Qwen3-ASR-0.6B f32 greedy reference (`refs.json`) |
| `s14c4d_grade.py` | goinfer | probe | qwen3_asr | Offline grader for Qwen3-ASR (s14c4d) |
| `s14f_hf.py` | goinfer | forward-oracle | whisper | Real Whisper f32 reference arm (`refs.json`) |
| `s14i_served.py` | goinfer | probe | whisper | HTTP client testing served `/v1/audio/transcriptions` |
| `s896_aa_table.py` | goinfer | probe | qwen3_vl | A/A comparison table over two `anchor-summary.json` files |
| `s896_gate_grade.py` | goinfer | probe | qwen3_vl | One-off 896px investigation HF half + grader |
| `s896_hf_layers.py` | goinfer | probe | qwen3_vl | One-off 896px per-layer HF activation dump (`.layers.json`) |
| `shard_checkpoint.py` | goinfer | weight-space | generic | Splits single-file safetensors into N shards + `model.safetensors.index.json` |
| `vision_tower_downstream.py` | goinfer | probe | gemma3_vl | Served CUDA downstream vision-attention driver |

### 1b. `aikit/scripts/oracle/` (25 scripts)

Note: the 7 scripts marked `*(indirect)*` import `sentence_transformers`, `model2vec`, or
`tokenizers` rather than importing `torch`/`transformers`/`safetensors`/`numpy` directly;
they are included for completeness.

| Script | Repo | Kind | Architecture | What it emits |
| --- | --- | --- | --- | --- |
| `encoder_model.py` | aikit | probe | nomic-bert | Helper wrapper around `CodeRankEmbed` imported by `pin_encoder.py` |
| `gen_iq_grids.py` | aikit | weight-space | gguf (IQ2_S/IQ3_S) | Emits `embed/iq_grids.go` dequant codebook tables |
| `gen_siglip_bench.py` | aikit | weight-space | siglip_vision | Generates real-sized random SigLIP safetensors for throughput bench (no golden) |
| `parity_dump.py` | aikit | probe | tokenizer | Dumps HF reference tokenizer outputs (`parity.jsonl`) |
| `pin_bge.py` *(indirect)* | aikit | forward-oracle | bert (CLS pool) | `bge-small-en-v1.5` `last_hidden_state` + L2-norm CLS embeddings (`bge_golden.json`) |
| `pin_bge_m3.py` *(indirect)* | aikit | forward-oracle | xlm-roberta (CLS pool) | `bge-m3` `last_hidden_state` + L2-norm CLS embeddings + encode golden (`bge_m3_golden.json`) |
| `pin_bicubic_resize.py` | aikit | probe | vision (resize) | `vision.ResizeBicubicAA` op golden |
| `pin_coverage.py` | aikit | forward-oracle | bert / xlm-roberta (CLS/mean) | `bge-large`, `mxbai-large`, `arctic-embed-m`, `paraphrase-multilingual` hidden + embeddings |
| `pin_crossencoder.py` | aikit | forward-oracle | bert (seq-cls) | `ms-marco-MiniLM-L-6-v2` pairwise relevance logits (`crossencoder_golden.json`) |
| `pin_e5.py` *(indirect)* | aikit | forward-oracle | xlm-roberta (mean pool) | `multilingual-e5-base` hidden + L2-norm mean embeddings (`e5_golden.json`) |
| `pin_encoder.py` | aikit | forward-oracle | nomic-bert (CLS pool) | `CodeRankEmbed` raw CLS hidden states (`encoder_golden.json`) |
| `pin_granite.py` | aikit | forward-oracle | roberta (CLS pool) | `granite-embedding-125m-english` hidden + L2-norm CLS embeddings (`granite_golden.json`) |
| `pin_gte.py` | aikit | forward-oracle | gte (RoPE + GeGLU, CLS) | `snowflake-arctic-embed-m-v2.0` hidden + L2-norm CLS embeddings (`gte_golden.json`) |
| `pin_inference.py` | aikit | forward-oracle | model2vec | `potion-code-16M` token IDs, intermediates, embeddings (`ken_golden.json`) |
| `pin_iq_dequant.py` | aikit | weight-space | gguf (IQ4_NL/XS) | Dequant parity fixture against `gguf` Python (`iq_dequant_golden.json`) |
| `pin_minilm.py` | aikit | forward-oracle | bert (mean pool) | `all-MiniLM-L6-v2` `last_hidden_state` + L2-norm mean embeddings (`minilm_golden.json`) |
| `pin_nomic_embed.py` *(indirect)* | aikit | forward-oracle | nomic-bert (mean pool) | `nomic-embed-text-v1.5` hidden + L2-norm mean embeddings (`nomic_embed_golden.json`) |
| `pin_nomic_moe.py` *(indirect)* | aikit | forward-oracle | nomic-bert-moe (mean pool) | `nomic-embed-text-v2-moe` hidden + L2-norm mean embeddings (`nomic_moe_golden.json`) |
| `pin_qwen25vl_vision.py` | aikit | forward-oracle | qwen2_5_vl_vision | Tiny Qwen2.5-VL ViT checkpoint + pre-merge & merged features (`qwen25vl_vision_golden.json`) |
| `pin_qwen35_vision.py` | aikit | forward-oracle | qwen3_5_vision | Tiny/real Qwen3.5 ViT checkpoint + merged features (`qwen35vl_vision_golden.json` / `.gz`) |
| `pin_retrieval.py` *(indirect)* | aikit | forward-oracle | model2vec | `potion-retrieval-32M` embeddings (`retrieval_model_golden.json`) |
| `pin_siglip_vision.py` | aikit | forward-oracle | siglip_vision | Tiny SigLIP ViT checkpoint + `last_hidden_state` (`siglip_vision_golden.json`) |
| `pin_splade.py` | aikit | forward-oracle | bert (MLM + max-pool) | `splade-cocondenser` sparse term IDs & `log(1+ReLU)` max weights (`splade_golden.json`) |
| `pin_xlmr.py` | aikit | forward-oracle | xlm-roberta (raw hidden) | `xlm-roberta-base` `last_hidden_state` (`xlmr_golden.json`) |
| `pin_xlmr_tokenizer.py` *(indirect)* | aikit | probe | xlm-roberta (tokenizer) | Precompiled normalizer + encode goldens (`xlmr_norm_golden.json`, `xlmr_encode_golden.json`) |

### Inventory totals

| Repo | `forward-oracle` | `weight-space` | `probe` | Total |
| --- | ---: | ---: | ---: | ---: |
| `goinfer/scripts/` | 148 | 12 | 49 | 209 |
| `aikit/scripts/oracle/` | 18 | 3 | 4 | 25 |
| **Total** | **166** | **15** | **53** | **234** |

---

## 2. Forward-oracle architecture clusters

Grouping the 166 `forward-oracle` scripts by shared forward math across the five axes
(attention, norm placement, RoPE flavor, MLP/MoE, and encoder pooling/heads):

| # | Cluster | Architectures (representative scripts) | Attention | Norm placement | RoPE flavor | MLP / MoE | Pooling / Head / Extras |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **C1** | **Llama dense baseline** *(Phase 1)* | `llama` (`pin_llama_tiny.py`, `pin_llama_real.py`), `qwen2` (`pin_qwen2_real.py`), `mistral` full (`pin_mistral_real.py`), `phi3` (`pin_phi3_tiny.py`, `pin_phi3_mini.py`), `internlm2` (`pin_internlm2_tiny.py`, `pin_internlm2_real.py`), `internlm3` (`pin_internlm3_tiny.py`), `granite` dense (`pin_granite_dense_tiny.py`, `pin_granite_dense_real.py`) | Causal GQA/MHA; optional QKV bias (`qwen2`); fused QKV (`phi3`) or grouped-interleaved `wqkv` (`internlm2`) | Pre-RMSNorm (2/layer + final) | Standard NeoX `rotate_half` (`internlm3` `dynamic` NTK is identity in-window per `pin_internlm3_tiny.py`) | Dense SwiGLU (fused `gate_up_proj` on `phi3`) | Causal LM head (tied/untied); `granite` adds 4 scalar multipliers (embed, attn, resid, logits) |
| **C2** | **Llama + attention/norm/RoPE switches (dense)** | `qwen3` (`pin_qwen3_real.py`, `pin_qwen3_embedding.py`), `mistral` windowed (`pin_mistral_tiny_window.py`), `smollm3` (`pin_smollm3_tiny.py`, `pin_smollm3_3b.py`), `ministral3` (`pin_ministral3_tiny.py`, `pin_ministral3_real.py`), `olmo3` (`pin_olmo3_tiny.py`, `pin_olmo3_real.py`), `spark2_5` (`pin_spark2_5_tiny.py`, `pin_spark2_5_real.py`), `glm_ocr` text (`pin_glm_ocr_tiny.py`), `qwen2_5_vl` text (`pin_qwen25vl_tiny.py`), `qwen3_vl` text (`pin_qwen3vl_tiny.py`, `pin_qwen3vl_real.py`) | Causal GQA/MHA + sliding window (`mistral`, `olmo3`, `spark2_5`), head-wise sigmoid output gate (`spark2_5`), `llama_4_scaling_beta` Q scale (`ministral3`), DeepStack residual add (`qwen3_vl`) | Pre-RMSNorm + per-head QK-RMSNorm (`qwen3`, `qwen3_vl`); whole-vector QK-RMSNorm + `NormPostOnly` (`olmo3`); 4-norm sandwich (`glm_ocr`) | Standard, NoPE per-layer (`smollm3`), YaRN (`ministral3`, `olmo3`), per-layer partial RoPE (`spark2_5`), chunked M-RoPE (`qwen2_5_vl`), interleaved M-RoPE (`qwen3_vl`), pairwise M-RoPE (`glm_ocr`) | Dense SwiGLU (`spark2_5`: exact-erf GeGLU) | Causal LM head; `qwen3_embedding` adds last-token pool + L2 norm (`pin_qwen3_embedding.py`) |
| **C3** | **Sparse MoE on GQA skeleton** | `mixtral` (`pin_mixtral_tiny.py`), `qwen2_moe` (`pin_qwen2moe_real.py`), `qwen3_moe` (`pin_qwen3moe_tiny.py`, `pin_qwen3moe_real.py`), `qwen3_vl_moe` (`pin_qwen3vlmoe_tiny.py`, `q3vlmoe_hf_stream.py`), `glm4_moe` (`pin_glm_tiny.py`, `pin_glm_tiny_bias.py`), `flint` (`pin_flint_tiny.py`), `llama4` (`pin_llama4_tiny.py`), `laguna` (`pin_laguna_tiny.py`, `pin_sequential_oracle.py`), `gpt_oss` (`gptoss_tiny_golden.py`, `gptoss_hf_oracle.py`), `mellum2` (`pin_mellum2.py`) | C1/C2 GQA + sliding/full interleave (`flint`, `laguna`, `gpt_oss`, `mellum2`), learned attn sinks (`flint`; `gpt_oss` per script context), per-layer Q heads & per-head/per-element output gate (`laguna`), attn-temp tuning on NoPE (`llama4`) | Pre-RMSNorm; per-head QK-RMSNorm (`qwen3_moe`, `qwen3_vl_moe`, `glm4_moe`, `flint`); parameter-free L2 QK-norm (`llama4`). *(Exact norm/router details for `mellum2` and `gpt_oss` are not fully stated in `pin_mellum2.py` / `gptoss_tiny_golden.py`.)* | Standard, partial (`glm4_moe`), YaRN (`gpt_oss`, `mellum2`, `laguna`), NoPE interleave (`flint`, `llama4`), interleaved complex (`llama4`), interleaved M-RoPE (`qwen3_vl_moe`) | Sparse SwiGLU MoE: softmax top-k (`mixtral`, `qwen3_moe`, `qwen3_vl_moe`), softmax + sigmoid-gated shared expert (`qwen2_moe`), sigmoid top-k + ungated shared expert + dense prefix (`glm4_moe`, `flint`, `llama4`), dense prefix + MoE (`laguna`) | Causal LM head; MTP layers ignored at load (`glm4_moe`) |
| **C4** | **Bidirectional text encoders & Model2Vec** *(aikit)* | BERT/RoBERTa/XLM-R (`pin_minilm.py`, `pin_bge.py`, `pin_coverage.py`, `pin_granite.py`, `pin_xlmr.py`, `pin_e5.py`, `pin_bge_m3.py`, `pin_crossencoder.py`, `pin_splade.py`); RoPE encoders: `nomic-bert` (`pin_encoder.py`, `pin_nomic_embed.py`, `pin_nomic_moe.py`), `gte` (`pin_gte.py`); `model2vec` (`pin_inference.py`, `pin_retrieval.py`) | Bidirectional MHA (unmasked/pad-masked); packed QKV (`gte`, `nomic-bert`). `model2vec`: no attention | Post-LayerNorm with bias (standard BERT/RoBERTa/XLM-R/Nomic/GTE) | Learned absolute pos (offset 0 for BERT; `pad_id+1=2` for RoBERTa/XLM-R); standard RoPE (`nomic-bert`, `gte`) | Non-gated GELU (`bert`/`roberta`/`xlmr`); SwiGLU (`nomic-bert` v1.5); GeGLU (`gte`); odd-layer top-2-of-8 GELU MoE (`nomic-bert-moe`) | Pooling: mean, CLS, + L2 norm; seq-classification head (`pin_crossencoder.py`); MLM + `log(1+ReLU)` max-pool (`pin_splade.py`); `model2vec` direct lookup/mapping + mean |
| **C5** | **Classic LayerNorm / parallel-block decoders** | `gpt2` (`pin_gpt2_real.py`), `cohere` (`pin_cohere_tiny.py`, `pin_cohere_aya.py`), `cohere2` (`pin_cohere2_tiny.py`, `pin_cohere2_r7b.py`) | Causal MHA/GQA (`gpt2`: fused Conv1D `[in,out]` QKV+bias); `cohere2`: interleaved sliding/full | `gpt2`: pre-LayerNorm with bias; `cohere`/`cohere2`: bias-free LayerNorm, parallel attn+MLP sharing `input_layernorm` | `gpt2`: learned absolute pos; `cohere`: GPT-J interleaved RoPE; `cohere2`: GPT-J RoPE on sliding, NoPE on global | `gpt2`: non-gated GELU; `cohere`/`cohere2`: dense SwiGLU | Tied head; `cohere`/`cohere2` apply `logit_scale` multiplier |
| **C6** | **Gemma family (1 / 2 / 3 / 4 & EmbeddingGemma 2)** | `gemma` & `gemma2` (`pin_gemma_tiny.py`, `pin_gemma12_real.py`), `gemma3` (`pin_gemma3_4b_text.py`, `pin_gemma3_vl_tiny.py`), `gemma4` (`pin_gemma4_forward.py`, `pin_gemma4_12b.py`, `pin_gemma4_dense_twogeom.py`, `pin_gemma4_dense_scaled.py`, `pin_gemma4_emodel_tiny.py`, `pin_gemma4_moe_ffn.py`, `pin_gemma4_moe_forward.py`, `pin_gemma4_moe_kv_forward.py`, `g31b_hf_stream.py`), `embedding_gemma2` (`pin_embeddinggemma2_tiny.py`, `pin_embeddinggemma2_real.py`) | MQA/GQA, alternating sliding/full, `query_pre_attn_scalar`, attn softcap (`gemma2`), dual head dims + `K=V` with weightless `v_norm` (`gemma4`), cross-layer KV sharing (`gemma4` E-model), bidirectional sliding/full (`embedding_gemma2`, `gemma4` VL vision spans) | Add-one RMSNorm (`1+w`): pre-norm (`gemma`), 4-norm sandwich (`gemma2`/`3`/`4`), per-head QK-norm (`gemma3`/`4`), `layer_scalar` & PLE norms (`gemma4`) | Standard / dual-theta (`gemma3`), proportional partial RoPE on global (`gemma4`) | Dense GeGLU (`gelu_pytorch_tanh`), double-wide MLP on KV-shared layers (`gemma4` E-model); parallel dense GeGLU + routed MoE with router pre-norm/scale & per-expert scale (`gemma4` MoE) | `sqrt(hidden)` embed scale; final logit softcap (`gemma2`/`4`); PLE per-layer residual gate (`gemma4` E-model); `embedding_gemma2`: projection + mean pool + L2 norm |
| **C7** | **Multi-head Latent Attention (MLA)** | `deepseek_v2` (`pin_deepseek_v2lite.py`), `deepseek_v3` (`pin_deepseek_tiny.py`, `pin_deepseek_moonlight.py`), `kimi_k2` (`pin_kimi_tiny.py`) | MLA: optional q-LoRA bottleneck, compressed KV latent (`kv_lora_rank`), decoupled `qk_nope_head_dim` + `qk_rope_head_dim`, `v_head_dim` | Pre-RMSNorm + latent RMSNorms (`q_a_layernorm`, `kv_a_layernorm`) | Decoupled partial RoPE + YaRN attention factor (`pin_deepseek_v2lite.py`, `pin_deepseek_moonlight.py`) | Dense prefix (`first_k_dense_replace`) + DeepSeekMoE (sigmoid/softmax + `e_score_correction_bias` + group-limited top-k + ungated shared expert) | Causal LM head |
| **C8** | **Hybrid linear-recurrent / SSM / short-conv / looped** | `lfm2` (`pin_lfm2_tiny.py`, `pin_lfm2_real.py`), `granitemoehybrid` (`pin_granite_mamba.py`, `pin_granite_tiny.py`, `pin_granite_real.py`), `nemotron_h` (`pin_nemotron_tiny.py`, `pin_nemotron_real.py`, `pin_nemotron3nano_tiny.py`, `pin_nemotron3nano_real.py`, `pin_nemotron35lightning_real.py`), `qwen3_5` / `qwen3_5_moe` / `qwen3_next` (`pin_qwen35_deltanet.py`, `pin_qwen35_forward.py`, `pin_qwen3_5_forward.py`, `pin_qwen35_slice.py`, `pin_qwen3next_tiny.py`, `pin_qwen3next_real.py`, `pin_prompt_hidden*.py`, `pin_qwen35_lora.py`), `olmo_hybrid` (`pin_olmo_hybrid_tiny.py`, `pin_olmo_hybrid_real.py`), `bailing_hybrid` (`pin_bailing_hybrid_tiny.py`, `pin_kda_rehearsal.py`, `kda_oracle.py`), `inkling2_loop` (`inkling2/pin_ops.py`, `inkling2/pin_tiny.py`) | Mixers interleaved with GQA/MLA: short causal conv (`lfm2`), Mamba-2 SSM (`granitemoehybrid`, `nemotron_h`), Gated DeltaNet with causal conv1d + GVA (`qwen3_5*`, `qwen3_next`, `olmo_hybrid`), Kimi Delta Attention (`bailing_hybrid`), looped core + short-conv + depth block-attn residuals + scaled L2 clip (`inkling2_loop`) | Pre-RMSNorm + gated RMSNorm on DeltaNet/KDA; add-one RMSNorm (`qwen3_5`); per-layer-kind norm (`olmo_hybrid`: `NormPre2` on DeltaNet, `NormPostOnly` on full attn); QK-norm on attn layers | Standard/partial RoPE on attn layers; all NoPE on `olmo_hybrid` (`pin_olmo_hybrid_tiny.py`) | SwiGLU dense/MoE (`lfm2`, `qwen3_5*`, `qwen3_next`, `granitemoehybrid`, `bailing_hybrid`, `inkling2_loop`); non-gated `relu^2` dense/MoE (`nemotron_h`) | Single-op-per-block layout (`nemotron_h`); 4 Granite multipliers (`granitemoehybrid`); LoRA merge (`pin_qwen35_lora.py`); `PromptHidden` / `PromptHiddenAll` dumps |
| **C9** | **Vision encoders (ViTs + projectors)** | `siglip` (`pin_siglip_vision.py` in both repos), `siglip2_naflex` (`pin_siglip2_naflex_tiny.py`), `pixtral` (`pin_pixtral_vision.py`, `pin_pixtral_projector.py`), `qwen2_5_vl` ViT (`pin_qwen25vl_vision.py`), `qwen3_vl` / `qwen3_5` ViT (`pin_qwen35_vision.py`, `pin_qwen3vl_vision_tiny.py`, `pin_qwen3vl_tower_real.py`), `glm_ocr` ViT (`pin_glm_ocr_vision.py`), `gemma4` ViT (`pin_gemma4_vision.py`, `pin_gemma4_vision_real*.py`), `lfm2_vl` projector (`pin_lfm2vl_tiny.py`) | Bidirectional MHA; windowed+full (`qwen2_5_vl`), block-diagonal multi-image (`pixtral`), padded NaFlex (`siglip2_naflex`); Conv2d or Conv3d patch embed | Pre-LayerNorm (`siglip`, `siglip2`, `qwen3_vl`, `qwen3_5`); pre-RMSNorm (`pixtral`, `qwen2_5_vl`, `glm_ocr` + QK-RMSNorm); `Gemma4ClippableLinear` (`gemma4`) | Learned abs pos (`siglip`), bilinear-interpolated pos (`siglip2`, `qwen3_vl`/`3_5`), 2D axial RoPE (`pixtral`, `qwen2_5_vl`, `qwen3_vl`/`3_5`, `glm_ocr`, `gemma4`) | Non-gated gelu-tanh (`siglip`, `siglip2`, `qwen3_vl`/`3_5`); SwiGLU (`pixtral`, `qwen2_5_vl`, `glm_ocr`) | Spatial patch mergers, DeepStack intermediate taps (`qwen3_vl`), Conv2d downsample (`glm_ocr`), pooling kernel + multimodal embedders |
| **C10** | **Audio encoders, ASR & e2e multimodal** | `whisper` (`pin_whisper_*`, `s14f_hf.py`), `voxtral` (`pin_voxtral_tiny.py`, `pin_voxtral_real.py`), `qwen3_asr` (`pin_qwen3asr_tiny.py`, `pin_qwen3asr_real.py`, `s14c4_hf.py`), `gemma4_audio` (`pin_gemma4_audio_tiny.py`, `pin_gemma4_e2b_audio*.py`, `pin_embeddinggemma2_audio.py`); e2e VL drivers (`pin_gemma3_vl_image.py`, `pin_gemma3_real.py`, `pin_gemma4_vl_*`, `pin_qwen25vl_image.py`, `pin_qwen25vl_real.py`, `pin_qwen3vl_image_real.py`, `pin_qwen35_vl_*`, `pin_glm_ocr_e2e.py`, `pin_lfm2vl_real.py`, `pin_pixtral_real.py`, `pin_two_images_tiny.py`, `pin_embeddinggemma2_vision.py`) | Conv1d/Conv2d mel subsampler + bidirectional/windowed encoder MHA; Whisper causal + cross-attention decoder; e2e VL splices C9 tower embeddings into C2/C3/C6/C8 decoders | Pre-LayerNorm (`whisper`, `voxtral`, `qwen3_asr`); `Gemma4ClippableLinear` + audio norms (`gemma4_audio`) | Learned/sinusoidal pos (`whisper`, `voxtral`, `qwen3_asr`); relative/conformer audio attn (`gemma4_audio`) | Non-gated GELU (`whisper`, `voxtral`, `qwen3_asr`); audio conformer FFN (`gemma4_audio`) | Log-mel input features; Whisper autoregressive decoding/timestamps/policy; VL placeholder token splicing |
| **C11** | **Auxiliary heads & speculative drafters** | `dflash` (`pin_dflash_trace.py`), `dspark` (`pin_dspark_trace.py`), `clef` (`pin_clef_d10.py`, `pin_clef_e2e_tiny.py`, `pin_clef_head_synthetic.py`, `pin_clef_mq.py`, `build_clef_head_golden.py`), `jev` (`pin_decisions_d0.py`, `pin_decisions_head_tiny.py`) | Non-causal cross-attention over fused target hidden states (`dflash`, `dspark`); cross-attn over backbone `last_hidden_state` + multi-question self-attn (`clef`); standard backbone + unmerged LoRA (`jev`) | RMSNorm (`dflash`/`dspark` `hidden_norm` + layer norms); head norms (`clef`) | Full-context `cos` for K, suffix `cos` for Q (`dflash`/`dspark`) | SwiGLU (`dflash`/`dspark`); head FFN (`clef`) | Target/own LM head + rank-256 Markov & confidence heads (`dspark`); calibrated 24-slot linear head (`jev`); per-option softmax (`clef`) |

---

## 3. Distinct math pieces (size estimate)

Counting orthogonal reusable math primitives across C1–C10 (excluding one-off auxiliary heads in C11):

1. **Norms (5):** RMSNorm (`w`), Add-one RMSNorm (`1+w`), Weightless RMSNorm (`v_norm`), LayerNorm (with bias), Bias-free LayerNorm, plus placement modes (pre, post-only, 4-norm sandwich, parallel-shared, per-head/whole-vector/L2 QK-norm).
2. **Position encodings (7):** NeoX `rotate_half` RoPE, GPT-J / complex interleaved RoPE, Partial RoPE, YaRN (+ `attention_factor` / `mscale`), M-RoPE (chunked / interleaved / pairwise 3D), 2D axial ViT RoPE, Learned absolute positions (with optional `pad_id+1` offset and bilinear grid resampling).
3. **Sequence mixers (8):** Causal GQA/MHA, Sliding-window causal mask, Bidirectional (full / sliding / block-diagonal) mask, Attention sinks & logit softcapping & output gating (`sigmoid` / `llama_4_scaling_beta` / `K=V`), Multi-head Latent Attention (MLA), Short causal Conv1d (`lfm2`), Mamba-2 SSM, Gated DeltaNet & Kimi Delta Attention (KDA) recurrences (plus Whisper encoder-decoder cross-attention and Inkling2 looped message-gate/depth-mix as family-specific extras).
4. **FFN & MoE (6):** SwiGLU, GeGLU (`gelu_pytorch_tanh` & exact-erf), Non-gated GELU, Non-gated `relu^2`, Softmax top-k MoE (+ optional gated/ungated shared expert), Sigmoid top-k MoE (+ `e_score_correction_bias` + group-limited routing + Gemma 4 parallel dense+MoE).
5. **Patch/audio frontends & pooling/heads (6):** Conv2d/Conv3d patch embedding, Spatial patch mergers & DeepStack taps, Conv1d/Conv2d audio subsamplers, Encoder pooling (CLS, mean, last-token, L2 norm), Sequence-classification & SPLADE MLM heads, Model2Vec static lookup.

**Total: ~32 distinct reusable math pieces** cover all 10 core architecture clusters (157 of the 166 `forward-oracle` scripts; the remaining 9 are C11 auxiliary heads/drafters).

---

## 4. Proposed Phase 2 order (cheapest first)

| Order | Cluster | Effort | Scripts retired (approx.) | Why this order |
| --- | --- | :---: | ---: | --- |
| 1 | **C1 remainder** (`phi3`, `internlm2`, `internlm3`, `granite` dense) | **S** | ~8 | Zero new core math beyond Phase 1: tensor split/de-interleave at load + 4 scalar multipliers + accepting `dynamic` NTK in-window. |
| 2 | **C2 — Dense GQA switches** (`qwen3`, `qwen3_embedding`, `mistral` sliding, `smollm3`, `ministral3`, `olmo3`, `spark2_5`, `glm_ocr` text, `qwen2_5_vl`/`qwen3_vl` text) | **S–M** | ~18 | Small orthogonal flags on the Phase 1 forward (QK-norm, sliding window, NoPE, YaRN, partial/M-RoPE, post-only/sandwich norm, last-token pool). Unlocks C3 and VL text decoders. |
| 3 | **C4 — Bidirectional text encoders & Model2Vec** (aikit) | **S–M** | ~15 | Retires almost all of `aikit/scripts/oracle/` in one pass: bidirectional mask, post-LayerNorm, learned abs pos (+ `posOff`), GELU/GeGLU, CLS/mean/SPLADE/cross-encoder heads, plus trivial Model2Vec lookup. |
| 4 | **C5 — Classic LayerNorm / parallel blocks** (`gpt2`, `cohere`, `cohere2`) | **S** | ~5 | Reuses LayerNorm from C4 + sliding/NoPE from C2; adds parallel residual block, GPT-J RoPE, Conv1D transpose, `logit_scale`. |
| 5 | **C3 — Sparse MoE on GQA skeleton** (`mixtral`, `qwen2_moe`, `qwen3_moe`, `qwen3_vl_moe`, `glm4_moe`, `flint`, `llama4`, `laguna`, `gpt_oss`, `mellum2`) | **M** | ~17 | Adds router + top-k expert dispatch (softmax & sigmoid + shared expert) on top of C2; immediately covers a large slice of `goinfer` MoE goldens. |
| 6 | **C6 — Gemma 1–4 & EmbeddingGemma 2** | **M** | ~20 | Self-contained family with many active scripts: add-one RMSNorm, sandwich norms, GeGLU, softcaps, `K=V` + `v_norm`, PLE/KV-sharing, parallel dense+MoE, bidirectional embedding pool. |
| 7 | **C7 — Multi-head Latent Attention** (`deepseek_v2`, `deepseek_v3`, `kimi_k2`) | **M** | ~4 | Reuses C3's DeepSeekMoE; isolates MLA latent projection + decoupled RoPE/NoPE attention. |
| 8 | **C8 — Hybrid recurrent / SSM / short-conv / looped** (`lfm2`, `granitemoehybrid`, `nemotron_h`, `qwen3_5*`, `qwen3_next`, `olmo_hybrid`, `bailing_hybrid`, `inkling2_loop`) | **L** | ~28 | Highest per-op complexity: sequential causal conv1d, Mamba-2, Gated DeltaNet, KDA, and Inkling2 looped core. Implement in order: `lfm2` (short-conv) -> `qwen3_5`/`olmo_hybrid` (DeltaNet) -> `granitemoehybrid`/`nemotron_h` (Mamba-2) -> `bailing_hybrid` (KDA) -> `inkling2_loop`. |
| 9 | **C9 — Vision encoders & projectors** (`siglip`, `siglip2_naflex`, `pixtral`, `qwen2_5_vl`, `qwen3_vl`/`3_5`, `glm_ocr`, `gemma4`) | **L** | ~16 | Adds Conv2d/Conv3d patch embed, 2D axial RoPE, bilinear pos resampling, spatial mergers, DeepStack, and `Gemma4ClippableLinear`. |
| 10 | **C10 — Audio encoders, ASR & e2e VL composition** (`whisper`, `voxtral`, `qwen3_asr`, `gemma4_audio`, VL image->logits) | **L** | ~25 | Composes C9 towers into C2/C3/C6/C8 decoders plus adds Conv1d/Conv2d audio subsamplers, Whisper cross-attention decoder, and conformer blocks. |
| 11 | **C11 — Auxiliary heads & drafters** (`dflash`, `dspark`, `clef`, `jev`) | **M** (optional) | ~9 | Niche/non-standard forward graphs (cross-attn speculative drafters, Clef schema head, unmerged PEFT LoRA). Defer until C1–C10 are cut over, or keep anchored in Python if churn is low. |
