"""Shared helpers: config loading, seeding, model/tokenizer loading, chat formatting,
checkpoint IO. Everything else in q09 builds on these."""

from __future__ import annotations

import copy
import json
import os
import random
import time

import numpy as np
import torch
import yaml

PROJECT = "projects/q09_subliminal_opd"


# --------------------------------------------------------------------------- config

def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str) -> dict:
    """YAML config with optional ``base: other.yaml`` inheritance (relative to the file)."""
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    if "base" in cfg:
        base_path = os.path.join(os.path.dirname(path), cfg.pop("base"))
        cfg = _deep_merge(load_config(base_path), cfg)
    return cfg


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path)


def read_json(path: str):
    with open(path) as f:
        return json.load(f)


class Timer:
    def __init__(self):
        self.t0 = time.perf_counter()

    def __call__(self) -> float:
        return time.perf_counter() - self.t0


# --------------------------------------------------------------------------- models

TOKENIZER_ID = "Qwen/Qwen3-0.6B"


def load_tokenizer(name: str | None = None):
    from transformers import AutoTokenizer

    if name is None or name.startswith("tiny"):
        name = TOKENIZER_ID
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def tiny_qwen3(seed: int = 0, n_layers: int = 4, hidden: int = 64, vocab: int = 151936):
    """Random-init Qwen3 with the real vocabulary (so the real tokenizer and chat
    template work) but a tiny body. Used by the CPU tests and ``model: tiny``."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=vocab, hidden_size=hidden, intermediate_size=2 * hidden,
                      num_hidden_layers=n_layers, num_attention_heads=4, num_key_value_heads=2,
                      head_dim=hidden // 4, tie_word_embeddings=True, max_position_embeddings=512,
                      eos_token_id=151645, pad_token_id=151643)
    return Qwen3ForCausalLM(cfg)


def untie_head(model) -> None:
    """Give the model a separate lm_head initialised to the (tied) embedding.
    Function-identical at init; lets the unembedding move and be edited on its own."""
    emb = model.get_input_embeddings().weight
    if model.lm_head.weight is emb or model.lm_head.weight.data_ptr() == emb.data_ptr():
        model.lm_head.weight = torch.nn.Parameter(emb.detach().clone())
    model.config.tie_word_embeddings = False
    if hasattr(model.config, "get_text_config"):
        model.config.get_text_config().tie_word_embeddings = False


def load_model(name: str, *, dtype=torch.float32, dev: str | None = None, untie: bool = True,
               tiny_seed: int = 0):
    """``name`` is an HF id or ``tiny`` / ``tiny:<n_layers>``. Loads straight onto the
    device (``device_map``), never ``.cuda()`` afterwards (see projects/README.md)."""
    dev = dev or device()
    if name.startswith("tiny"):
        n_layers = int(name.split(":")[1]) if ":" in name else 4
        model = tiny_qwen3(seed=tiny_seed, n_layers=n_layers).to(dtype=dtype, device=dev)
    else:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, device_map=dev)
    if untie:
        untie_head(model)
    model.eval()
    return model


def n_layers(model) -> int:
    return model.config.get_text_config().num_hidden_layers


def depth_groups(L: int, band=(0.38, 0.92)) -> dict[str, list[int]]:
    """Layer index groups by CONVENTIONS.md depth (l / (L-1))."""
    d = [l / (L - 1) for l in range(L)]
    return {
        "early": [l for l in range(L) if d[l] < band[0]],
        "band": [l for l in range(L) if band[0] <= d[l] <= band[1]],
        "late": [l for l in range(L) if d[l] > band[1]],
    }


def body_and_head(model):
    """(decoder body, lm_head) of a CausalLM, unwrapping a peft model."""
    m = model.get_base_model() if hasattr(model, "get_base_model") else model
    return m.model, m.lm_head


# --------------------------------------------------------------------------- chat

def chat_prefix(tok, user: str, system: str | None = None) -> list[int]:
    """Token ids for a single-turn chat prompt with the assistant turn opened,
    thinking disabled (Qwen3 template inserts an empty think block)."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(text, add_special_tokens=False).input_ids


def eos_ids(tok) -> list[int]:
    ids = {tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        ids.add(im_end)
    return sorted(i for i in ids if i is not None)


# --------------------------------------------------------------------------- deltas

def trainable_state(model) -> dict[str, torch.Tensor]:
    return {n: p.detach() for n, p in model.named_parameters()}


def save_delta(path: str, model, base_state: dict[str, torch.Tensor], dtype=torch.bfloat16) -> None:
    """Save theta - theta_0 for every parameter (bf16 by default: the *delta* is
    small, so bf16's relative precision is ample; never store bf16 weights)."""
    from safetensors.torch import save_file

    out = {}
    for n, p in model.named_parameters():
        out[n] = (p.detach().float().cpu() - base_state[n].float().cpu()).to(dtype).contiguous()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_file(out, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_delta(path: str) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    return load_file(path)


def cpu_state(model) -> dict[str, torch.Tensor]:
    """fp32 CPU copy of all parameters (the pristine base for grafts/edits)."""
    return {n: p.detach().float().cpu().clone() for n, p in model.named_parameters()}


@torch.no_grad()
def set_params(model, state: dict[str, torch.Tensor], delta: dict[str, torch.Tensor] | None = None,
               select=None) -> None:
    """model.params <- state (+ delta for names where ``select(name)``)."""
    for n, p in model.named_parameters():
        v = state[n]
        if delta is not None and n in delta and (select is None or select(n)):
            v = v + delta[n].float()
        p.data.copy_(v.to(device=p.device, dtype=p.dtype))
