"""Prompts, Phase 1c reproduction helpers and the Phase 1c join."""

from __future__ import annotations

import json
import os

import torch

PHASE1C_DEPTHS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
EXP_DIR = "external/jacobian-lens/data/experiments"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(HERE, "..", "..", "configs", "data"))


def load_json(path):
    with open(path) as f:
        return json.load(f)


def phase1c_prompts(n_probe: int = 16, n_wiki: int = 8, exp_dir: str = EXP_DIR) -> list[str]:
    """Exactly scripts/linearity_radius.py:build_prompts."""
    items = load_json(f"{exp_dir}/probe-swap.json")["items"]
    prompts = [it["prompt"].rstrip() for it in items[:n_probe]]
    if n_wiki:
        prompts += [t[:300] for t in wikitext_records(1000 + n_wiki)[1000:]]
    return prompts


def wikitext_records(n: int, min_chars: int = 600) -> list[str]:
    """jlens.examples.load_wikitext_prompts (streaming); if the Hub is unreachable
    (HF_HUB_OFFLINE), the same records in the same order from the local datasets cache."""
    from jlens.examples import load_wikitext_prompts
    try:
        return load_wikitext_prompts(n, min_chars=min_chars)
    except Exception as e:  # noqa: BLE001
        print(f"wikitext streaming failed ({type(e).__name__}); using the local cache", flush=True)
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
        out = []
        for rec in ds:
            if len(rec["text"].strip()) >= min_chars:
                out.append(rec["text"])
                if len(out) == n:
                    break
        return out


def probe_items(exp_dir: str = EXP_DIR) -> list[dict]:
    return load_json(f"{exp_dir}/probe-swap.json")["items"]


def phase1c_layers(source_layers, n_layers: int, depths=PHASE1C_DEPTHS) -> list[int]:
    return sorted({min(source_layers, key=lambda l: abs(l / (n_layers - 1) - d)) for d in depths})


def phase1c_positions(T: int) -> list[int]:
    return sorted({T - 1, max(2, T // 2)})


def replay_random_iso(prompt_lengths: list[int], layers: list[int], d: int, device) -> dict:
    """Replay the isotropic random directions of Phase 1c: one torch.randn(d) per
    (prompt, position, layer) in loop order from a generator seeded 0 on ``device``.
    Only reproduces 1c bit-for-bit on the same device type (cuda); the join verifies it
    by matching g1_norm. Returns {(prompt_idx, pos, layer): unit vector}."""
    gen = torch.Generator(device=device).manual_seed(0)
    out = {}
    for pi, T in enumerate(prompt_lengths):
        for pos in phase1c_positions(T):
            for layer in layers:
                r = torch.randn(d, device=device, generator=gen)
                out[(pi, pos, layer)] = r / r.norm()
    return out


def load_phase1c(path: str) -> dict:
    """{(prompt_idx, pos, layer, direction): row} from a 1c json."""
    rows = load_json(path)["rows"]
    return {(r["prompt_idx"], r["pos"], r["layer"], r["direction"]): r for r in rows}


def wiki_chunks(model, n: int, length: int = 64, skip: int = 2000, min_chars: int = 600,
                texts: list[str] | None = None) -> list[torch.Tensor]:
    """``n`` WikiText-103 records encoded with ``model.encode`` and cut to exactly ``length``
    tokens (equal length, so they batch without padding). ``skip`` keeps them disjoint from
    the 1c / lens-fitting prompts. ``texts`` overrides the corpus (tests)."""
    if texts is None:
        texts = wikitext_records(skip + 4 * n, min_chars=min_chars)[skip:]
    out = []
    for t in texts:
        ids = model.encode(t, max_length=length)[0]
        if ids.shape[0] == length:
            out.append(ids)
        if len(out) == n:
            break
    return out


def concept_templates() -> list[str]:
    return load_json(os.path.join(DATA_DIR, "concept_templates.json"))["templates"]


def sentiment_pairs() -> dict:
    return load_json(os.path.join(DATA_DIR, "sentiment_caa.json"))
