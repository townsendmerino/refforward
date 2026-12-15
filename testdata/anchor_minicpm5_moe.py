#!/usr/bin/env python3
"""Build a tiny minicpm5_moe checkpoint in released safetensors layout and compute its HF float64 golden."""
import json
import os
import sys
import torch
from safetensors.torch import save_file
from transformers import MiniCPM5MoeConfig, MiniCPM5MoeForCausalLM


def main():
    out_dir = sys.argv[1]
    golden_path = sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)

    torch.manual_seed(42)

    # Set every non-default key from openbmb/MiniCPM5-15B-A2.5B/config.json:
    # head_dim != hidden_size/num_attention_heads, first_k_dense_replace=1,
    # n_shared_experts=1, routed_scaling_factor=3.66, rope_theta=5000000,
    # rms_norm_eps=1e-6, tie_word_embeddings=false, use_gated_attention=true.
    cfg_dict = {
        "architectures": ["MiniCPM5MoEForCausalLM"],
        "model_type": "minicpm5_moe",
        "bos_token_id": 0,
        "eos_token_id": [1, 2],
        "pad_token_id": 1,
        "hidden_act": "silu",
        "hidden_size": 32,
        "initializer_range": 0.02,
        "intermediate_size": 64,
        "max_position_embeddings": 256,
        "num_attention_heads": 4,
        "num_hidden_layers": 2,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rms_norm_eps": 1e-6,
        "rope_scaling": None,
        "rope_theta": 5000000,
        "tie_word_embeddings": False,
        "torch_dtype": "float32",
        "use_cache": True,
        "vocab_size": 128,
        "moe_intermediate_size": 24,
        "n_routed_experts": 6,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "first_k_dense_replace": 1,
        "routed_scaling_factor": 3.66,
        "n_group": 1,
        "topk_group": 1,
        "norm_topk_prob": True,
        "use_gated_attention": True,
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg_dict, f, indent=2)

    cfg = MiniCPM5MoeConfig.from_dict(cfg_dict)
    model = MiniCPM5MoeForCausalLM(cfg).eval()

    # Initialize all parameters and buffers (including e_score_correction_bias) deterministically
    # so routing bias, RMSNorm weights, and projections all exercise non-trivial values.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(0.08 * torch.randn_like(p))
        for name, b in model.named_buffers():
            if "e_score_correction_bias" in name:
                b.copy_(0.05 * torch.randn_like(b))

    # Save in the released openbmb/MiniCPM5-15B-A2.5B safetensors layout:
    # - self_attn.q_proj.weight (renamed from q_gate_proj.weight)
    # - mlp.experts.{e}.{gate,up,down}_proj.weight (unstacked from fused 3D tensors)
    sd = {}
    for k, v in model.state_dict().items():
        if k.endswith(".self_attn.q_gate_proj.weight"):
            sd[k.replace(".q_gate_proj.", ".q_proj.")] = v.detach().to(torch.float32).contiguous()
        elif k.endswith(".mlp.experts.gate_up_proj"):
            prefix = k[: -len("gate_up_proj")]
            inter = cfg.moe_intermediate_size
            for e in range(cfg.n_routed_experts):
                sd[f"{prefix}{e}.gate_proj.weight"] = v[e, :inter].detach().to(torch.float32).contiguous()
                sd[f"{prefix}{e}.up_proj.weight"] = v[e, inter:].detach().to(torch.float32).contiguous()
        elif k.endswith(".mlp.experts.down_proj"):
            prefix = k[: -len("down_proj")]
            for e in range(cfg.n_routed_experts):
                sd[f"{prefix}{e}.down_proj.weight"] = v[e].detach().to(torch.float32).contiguous()
        else:
            sd[k] = v.detach().to(torch.float32).contiguous()
    save_file(sd, os.path.join(out_dir, "model.safetensors"))

    # Run float64 eager forward (no KV cache) for the anchor golden.
    model = model.to(torch.float64)
    model.config._attn_implementation = "eager"
    model.config._experts_implementation = "eager"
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
        "note": "tiny-random MiniCPM5MoeForCausalLM (transformers 5.27.1 modeling_minicpm5_moe.py, f64)",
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
