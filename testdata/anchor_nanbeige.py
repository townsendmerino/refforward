#!/usr/bin/env python3
"""Build a tiny nanbeige (looped Llama) checkpoint and compute its float64 eager anchor golden.

Loads Nanbeige/Nanbeige4.3-3B's configuration_nanbeige.py + modeling_nanbeige.py
(Apache 2.0) and runs float64 eager forward with num_loops=2, skip_loop_final_norm=False.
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
    src_dir = sys.argv[3]
    os.makedirs(out_dir, exist_ok=True)

    # Load upstream configuration_nanbeige.py and modeling_nanbeige.py.
    sys.path.insert(0, src_dir)
    cfg_mod = load_module("configuration_nanbeige", os.path.join(src_dir, "configuration_nanbeige.py"))
    # modeling_nanbeige.py uses relative import `.configuration_nanbeige`; register a dummy package.
    import types
    pkg = types.ModuleType("nanbeige_pkg")
    pkg.__path__ = [src_dir]
    sys.modules["nanbeige_pkg"] = pkg
    sys.modules["nanbeige_pkg.configuration_nanbeige"] = cfg_mod
    mod_mod = load_module("nanbeige_pkg.modeling_nanbeige", os.path.join(src_dir, "modeling_nanbeige.py"))

    torch.manual_seed(42)

    cfg_dict = {
        "architectures": ["NanbeigeForCausalLM"],
        "model_type": "nanbeige",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 0,
        "head_dim": 16,
        "hidden_act": "silu",
        "hidden_size": 32,
        "initializer_range": 0.02,
        "intermediate_size": 64,
        "kv_channels": 16,
        "loop_loss_weights": [],
        "max_position_embeddings": 256,
        "num_attention_heads": 4,
        "num_hidden_layers": 2,
        "num_key_value_heads": 2,
        "num_loops": 2,
        "rms_norm_eps": 1e-5,
        "rope_scaling": None,
        "rope_theta": 120000000,
        "skip_loop_final_norm": False,
        "tie_word_embeddings": False,
        "torch_dtype": "float32",
        "use_cache": True,
        "vocab_size": 128,
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg_dict, f, indent=2)

    cfg = cfg_mod.NanbeigeConfig.from_dict(cfg_dict)
    cfg._attn_implementation = "eager"
    model = mod_mod.NanbeigeForCausalLM(cfg).eval()

    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(0.08 * torch.randn_like(p))

    sd = {k: v.detach().to(torch.float32).contiguous() for k, v in model.state_dict().items()}
    save_file(sd, os.path.join(out_dir, "model.safetensors"))

    model = model.to(torch.float64)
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
        "note": "tiny-random NanbeigeForCausalLM (Nanbeige/Nanbeige4.3-3B modeling_nanbeige.py, num_loops=2, f64)",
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
