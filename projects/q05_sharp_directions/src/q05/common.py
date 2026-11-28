"""Config, model loading and small I/O helpers shared by the stage scripts."""

from __future__ import annotations

import json
import os
import time

import torch
import yaml


def load_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    base = cfg.pop("inherit", None)
    if base:
        parent = load_config(os.path.join(os.path.dirname(path), base))
        parent.update(cfg)
        cfg = parent
    return cfg


def load_model(cfg: dict):
    """fp32 eager model on the configured device (``device_map`` -- never ``.cuda()``)."""
    import jlens
    import transformers
    dtype = getattr(torch, cfg.get("dtype", "float32"))
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        cfg["model"], dtype=dtype, attn_implementation="eager", device_map=cfg.get("device", "cuda"))
    tok = transformers.AutoTokenizer.from_pretrained(cfg["model"])
    model = jlens.from_hf(hf, tok)
    lens = jlens.JacobianLens.load(cfg["lens"])
    return tok, model, lens


def atomic_json(obj, path: str):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def atomic_torch(obj, path: str):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def depth(layer: int, n_layers: int) -> float:
    return layer / (n_layers - 1)


def nearest_layers(source_layers, n_layers: int, depths) -> list[int]:
    return sorted({min(source_layers, key=lambda l: abs(depth(l, n_layers) - d)) for d in depths})


class Timer:
    def __init__(self):
        self.t0 = time.perf_counter()

    def __call__(self) -> float:
        return time.perf_counter() - self.t0


def tolist(x):
    if torch.is_tensor(x):
        return x.detach().cpu().tolist()
    return x
