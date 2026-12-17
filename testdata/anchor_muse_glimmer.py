#!/usr/bin/env python3
"""Build a tiny muse_glimmer checkpoint in released safetensors layout and compute its HF float64 golden."""
import json
import os
import sys
import torch
from safetensors.torch import save_file
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration


def main():
    out_dir = sys.argv[1]
    golden_path = sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)

    torch.manual_seed(42)

    # Set every non-default key from meta-models/Muse-Glimmer-30B/config.json:
    # head_dim != hidden_size/num_attention_heads, 3 sliding + 1 full (NoPE) cadence,
    # sliding_window=4 (smaller than prompt length 10 so windowing is exercised),
    # rms_norm_eps=1e-5, post_norm_eps=1e-8, qk_scale_factor=3.87,
    # output_multiplier=0.19611613513818404, tie_word_embeddings=false.
    # final_logit_softcapping is 1.0, not the released 20.0: this fixture's largest
    # |logit| after output_multiplier is about 0.29, which a cap of 20 moves by at most 2e-5,
    # under the parity bar, so the golden could not see the cap. At 1.0 it moves the largest
    # logit by about 8e-3, and its order relative to output_multiplier matters.
    cfg_dict = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "image_token_id": 126,
        "video_token_id": 125,
        "out_hidden_size": 32,
        "projector_hidden_act": "gelu",
        "projector_hidden_size": 32,
        "text_config": {
            "attention_bias": False,
            "attention_dropout": 0.0,
            "bos_token_id": 0,
            "eos_token_id": 1,
            "final_logit_softcapping": 1.0,
            "head_dim": 16,
            "hidden_activation": "silu",
            "hidden_size": 32,
            "initializer_range": 0.02,
            "intermediate_size": 64,
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0],
            "layer_types": [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
            "max_position_embeddings": 256,
            "model_type": "muse_glimmer_text",
            "num_attention_heads": 4,
            "num_hidden_layers": 4,
            "num_key_value_heads": 2,
            "output_multiplier": 0.19611613513818404,
            "pad_token_id": None,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {
                "rope_theta": 500000.0,
                "rope_type": "default",
            },
            "sliding_window": 4,
            "tie_word_embeddings": False,
            "use_cache": True,
            "vocab_size": 128,
        },
        "vision_config": {
            "hidden_act": "gelu",
            "hidden_size": 16,
            "intermediate_size": 32,
            "layer_norm_eps": 1e-5,
            "layer_types": ["window_attention", "full_attention"],
            "max_position_embeddings": 16,
            "merge_size": 2,
            "model_type": "muse_glimmer_vision",
            "num_attention_heads": 2,
            "num_hidden_layers": 2,
            "patch_size": 14,
            "patch_temporal": 2,
            "pos_emb_height": 4,
            "pos_emb_width": 4,
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        },
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg_dict, f, indent=2)

    cfg = MuseGlimmerConfig.from_dict(cfg_dict)
    model = MuseGlimmerForConditionalGeneration(cfg).eval()

    # Initialize language_model + lm_head deterministically.
    # Layer norms are MuseGlimmerTextCenteredRMSNorm (1+w), so center near 0;
    # final language_model.norm is MuseGlimmerRMSNorm (w), so center near 1.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not (name.startswith("model.language_model.") or name.startswith("lm_head.")):
                continue
            if name == "model.language_model.norm.weight":
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif "layernorm" in name:
                p.copy_(0.1 * torch.randn_like(p))
            else:
                p.copy_(0.08 * torch.randn_like(p))

    # Save only language_model + lm_head tensors in the released layout.
    sd = {}
    for k, v in model.state_dict().items():
        if k.startswith("model.language_model.") or k.startswith("lm_head."):
            sd[k] = v.detach().to(torch.float32).contiguous()
    save_file(sd, os.path.join(out_dir, "model.safetensors"))

    # Run float64 eager forward (no KV cache) for the anchor golden.
    model = model.to(torch.float64)
    model.config.text_config._attn_implementation = "eager"
    model.config._attn_implementation = "eager"
    prompt_ids = [1, 7, 42, 100, 5, 19, 2, 13, 88, 3]
    with torch.no_grad():
        inp = torch.tensor([prompt_ids], dtype=torch.long)
        logits = model(input_ids=inp, use_cache=False).logits[0, -1].tolist()
        argmax = int(max(range(len(logits)), key=lambda i: logits[i]))
        cur = list(prompt_ids)
        cont = []
        for _ in range(6):
            lg = model(input_ids=torch.tensor([cur], dtype=torch.long), use_cache=False).logits[0, -1]
            nxt = int(torch.argmax(lg).item())
            cont.append(nxt)
            cur.append(nxt)

    golden = {
        "note": "tiny-random MuseGlimmerForConditionalGeneration (transformers 5.27.1 modeling_muse_glimmer.py, f64)",
        "prompt_ids": prompt_ids,
        "argmax": argmax,
        "last_logits": logits,
        "n_new": len(cont),
        "continuation_ids": cont,
    }
    with open(golden_path, "w") as f:
        json.dump(golden, f)
    print(f"OK: saved {len(sd)} tensors, argmax={argmax}, cont={cont}")


if __name__ == "__main__":
    main()
