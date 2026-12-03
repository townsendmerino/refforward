// Package vision implements pure-Go, float64 reference forward passes for
// Hugging Face vision encoders and multimodal projectors.
//
// Supported models:
//   - SigLIP vision tower (SiglipVisionModel, model_type "siglip_vision_model")
//   - SigLIP2 NaFlex vision tower (Siglip2VisionModel, model_type "siglip2_vision_model")
//   - Pixtral vision tower (PixtralVisionModel, model_type "pixtral") and Mistral 3 multimodal projector (Mistral3MultiModalProjector)
//   - LFM2-VL multimodal projector (Lfm2VlMultiModalProjector, model_type "lfm2_vl")
//   - Qwen2.5-VL vision tower (Qwen2_5_VisionTransformerPretrainedModel, model_type "qwen2_5_vl_vision")
//   - Qwen3-VL / Qwen3.5 vision tower (Qwen3VLVisionModel / Qwen3_5VisionModel, model_type "qwen3_vl_vision" / "qwen3_5_vision")
//   - GLM-OCR vision tower (GlmOcrVisionModel, model_type "glm_ocr_vision")
//   - Gemma 4 vision tower & multimodal embedder (Gemma4VisionModel / Gemma4MultimodalEmbedder, model_type "gemma4_vision")
//
// Inputs are the tensors produced by each model's image processor (pixel
// values, flattened patches, or tower hidden states); this package performs no
// image decoding or preprocessing. All arithmetic is IEEE-754 float64 with
// FMA fusion disabled and transcendentals from internal/fmath so outputs are
// bit-identical across architectures.
package vision
