// Package heads implements pure-Go, float64 reference forward passes for
// auxiliary heads and speculative block drafters:
//
//   - dflash: non-causal cross-attention block-diffusion drafter over fused
//     target hidden states (z-lab/Qwen3-4B-DFlash-b16 and compatible checkpoints).
//   - dspark: semi-autoregressive block drafter sharing the DFlash trunk with
//     its own embedding/LM head, a sequential rank-256 Markov head, and a
//     per-position confidence head (deepseek-ai/dspark_qwen3_4b_block7).
//   - clef: Cloudflare JointSchemaHead (evidence routing, transformer decoder,
//     lexical prior, and residual option scorer).
//   - jev: calibrated 24-slot linear decision head with per-kind temperature
//     scaling (autotrust/JEV-9B and judge-tiny) and unmerged PEFT LoRA helpers.
//
// All floating-point products feeding additions or subtractions are wrapped in
// float64(...) to prevent FMA fusion, and all transcendentals come from
// internal/fmath so outputs are bit-identical across architectures.
package heads
