#!/usr/bin/env python3
"""Build a tiny sensenova_loop checkpoint and compute its HF eager anchor golden.

Loads sensenova/SenseNova-Loop-9B-Preview's modeling_sensenova_loop.py (Apache-2.0)
and runs float32 eager forward with loop_settings (start=1, end=5, eval_count=2)
and 2-stream mHC (start=1, end=5, streams=2, iterations=20, fixed_identity=False,
pre_scale=1.0).
"""
import importlib.util
import json
import os
import sys
import torch
from safetensors.torch import save_file


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    out_dir = sys.argv[1]
    golden_path = sys.argv[2]
    modeling_path = sys.argv[3]
    os.makedirs(out_dir, exist_ok=True)

    mod = load_module("modeling_sensenova_loop", modeling_path)
    torch.manual_seed(42)

    cfg_dict = {
        "architectures": ["SenseNovaLoopForConditionalGeneration"],
        "model_type": "sensenova_loop",
        "bos_token_id": None,
        "eos_token_id": 1,
        "pad_token_id": 0,
        "hidden_size": 32,
        "tie_word_embeddings": False,
        "use_cache": True,
        "loop_settings": {
            "counts": [2],
            "start": 1,
            "end": 5,
            "eval_count": 2,
        },
        "mhc": {
            "start": 1,
            "end": 5,
            "streams": 2,
            "iterations": 20,
            "fixed_identity": False,
            "pre_scale": 1.0,
        },
        "text_config": {
            "model_type": "qwen3_5_text",
            "attention_bias": False,
            "attention_dropout": 0.0,
            "attn_output_gate": True,
            "bos_token_id": None,
            "dtype": "float32",
            "eos_token_id": 1,
            "pad_token_id": 0,
            "full_attention_interval": 4,
            "head_dim": 32,
            "hidden_act": "silu",
            "hidden_size": 32,
            "initializer_range": 0.02,
            "intermediate_size": 64,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
                "linear_attention",
                "full_attention",
            ],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 16,
            "mamba_ssm_dtype": "float32",
            "max_position_embeddings": 256,
            "mlp_only_layers": [],
            "num_attention_heads": 4,
            "num_hidden_layers": 6,
            "num_key_value_heads": 2,
            "partial_rotary_factor": 0.25,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [2, 1, 1],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default",
            },
            "tie_word_embeddings": False,
            "use_cache": True,
            "vocab_size": 128,
        },
        "vision_config": {
            "deepstack_visual_indexes": [],
            "depth": 1,
            "dtype": "float32",
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 32,
            "in_channels": 3,
            "intermediate_size": 64,
            "model_type": "qwen3_5_vision",
            "num_heads": 4,
            "num_position_embeddings": 16,
            "out_hidden_size": 32,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg_dict, f, indent=2)

    cfg = mod.SenseNovaLoopConfig.from_dict(cfg_dict)
    cfg._attn_implementation = "eager"
    cfg.text_config._attn_implementation = "eager"
    model = mod.SenseNovaLoopForConditionalGeneration(cfg).eval()

    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.startswith("model.visual."):
                continue
            if "mhc_" in name:
                # Non-zero random mHC router weights & biases so Sinkhorn and pre/post gates do real work.
                p.copy_(0.15 * torch.randn_like(p))
            elif name.endswith("A_log"):
                p.copy_(-0.5 + 0.3 * torch.randn_like(p))
            elif name.endswith("dt_bias"):
                p.copy_(0.1 * torch.randn_like(p))
            elif "norm.weight" in name and "linear_attn.norm" not in name:
                # qwen3_5 uses (1 + w) centered RMSNorm on input/post/qk/final norms.
                p.copy_(0.1 * torch.randn_like(p))
            elif "linear_attn.norm.weight" in name:
                # Gated RMSNorm in linear_attn uses standard weight (not +1).
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(0.08 * torch.randn_like(p))

    # Save text backbone + lm_head tensors (drop unused dummy visual tower to keep tiny fixture compact).
    sd = {
        k: v.detach().to(torch.float32).contiguous()
        for k, v in model.state_dict().items()
        if not k.startswith("model.visual.")
    }
    save_file(sd, os.path.join(out_dir, "model.safetensors"))

    prompt_ids = [1, 7, 42, 100, 5, 19, 2, 13, 88, 3]
    with torch.no_grad():
        inp = torch.tensor([prompt_ids], dtype=torch.long)
        out = model(input_ids=inp, use_cache=False)
        logits = out.logits[0, -1].to(torch.float64).tolist()
        argmax = int(max(range(len(logits)), key=lambda i: logits[i]))
        cur = list(prompt_ids)
        cont = []
        for _ in range(6):
            lg = model(input_ids=torch.tensor([cur], dtype=torch.long), use_cache=False).logits[0, -1]
            nxt = int(torch.argmax(lg).item())
            cont.append(nxt)
            cur.append(nxt)

    golden = {
        "note": "tiny-random SenseNovaLoopForConditionalGeneration (sensenova/SenseNova-Loop-9B-Preview modeling_sensenova_loop.py, loop [1,5)x2 + 2-stream mHC, f32 eager)",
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
