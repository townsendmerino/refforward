// Package audio provides pure-Go, float64 reference forward passes for
// Hugging Face audio encoders and speech-to-text models: Whisper (encoder,
// decoder, and greedy token IDs), Voxtral (audio encoder and multimodal
// projector), Qwen3-ASR (audio encoder and multimodal projector), and Gemma 4
// (conformer audio tower and optional multimodal embedder).
//
// Inputs are the precomputed log-mel spectrogram tensors (and token IDs where
// applicable); this package performs no audio resampling or STFT/mel
// extraction. Every floating-point product feeding an addition or subtraction
// is wrapped in float64(...) and non-exact transcendentals go through
// internal/fmath so outputs are bit-identical across architectures.
package audio
