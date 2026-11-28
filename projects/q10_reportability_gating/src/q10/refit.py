"""Refit the Jacobian lens on a LoRA-merged model, with exactly the recipe and prompt
list of the reference lens (``scripts/fit_lens.py`` defaults: the first N WikiText-103
records, 2000 chars, 128 tokens, bf16, final-block target), and compare it to the
reference. Without this, "J-energy rose after training" could mean the J-space itself
moved rather than the state moving into it.

Checkpoints the running sum every ``ckpt_every`` prompts; resumes from it.
"""

from __future__ import annotations

import json
import os
import time

import jlens
import torch
from jlens.examples import load_wikitext_prompts
from jlens.fitting import jacobian_for_prompt
from jlens.lens import JacobianLens

from . import modelio


def refit(cfg, log=print):
    out = cfg["out"]
    os.makedirs(out, exist_ok=True)
    final = os.path.join(out, f"lens_n{cfg['n_prompts']}.pt")
    if not os.path.exists(final):
        hf, tok = modelio.load_model(cfg["model"], device=cfg.get("device", "cuda"), dtype=cfg.get("dtype", "bfloat16"),
                                     adapter=cfg.get("adapter"))
        if cfg.get("adapter"):
            hf = hf.merge_and_unload()
        model = jlens.from_hf(hf, tok, compile=cfg.get("compile", False))
        layers = list(range(model.n_layers - 1))
        texts = [p[: cfg.get("max_chars", 2000)] for p in load_wikitext_prompts(cfg["n_prompts"])]
        ck = os.path.join(out, "ckpt.pt")
        if os.path.exists(ck):
            st = torch.load(ck, weights_only=False)
            sums, n_done, start = st["sums"], st["n_done"], st["next"]
            log(f"resuming at prompt {start} ({n_done} done)")
        else:
            sums, n_done, start = {l: torch.zeros(model.d_model, model.d_model) for l in layers}, 0, 0
        t0 = time.perf_counter()
        for i in range(start, len(texts)):
            try:
                per, _, _ = jacobian_for_prompt(model, texts[i], layers, dim_batch=cfg.get("dim_batch", 64),
                                                max_seq_len=cfg.get("max_seq_len", 128))
            except ValueError as e:
                log(f"skip {i}: {e}")
                continue
            for l in layers:
                sums[l] += per[l]
            n_done += 1
            if (i + 1) % cfg.get("ckpt_every", 10) == 0 or i + 1 == len(texts):
                torch.save({"sums": sums, "n_done": n_done, "next": i + 1}, ck + ".tmp")
                os.replace(ck + ".tmp", ck)
                log(f"prompt {i + 1}/{len(texts)} ({time.perf_counter() - t0:.0f}s)")
        JacobianLens({l: sums[l] / n_done for l in layers}, n_prompts=n_done, d_model=model.d_model).save(final)
        del model, hf
    if cfg.get("reference"):
        cmp = compare(JacobianLens.load(final), JacobianLens.load(cfg["reference"]))
        with open(os.path.join(out, "compare.json"), "w") as f:
            json.dump(cmp, f, indent=1)
        log(f"lens vs reference: median matrix cos {cmp['median_cos']:.4f}")
    return final


def compare(a: JacobianLens, b: JacobianLens) -> dict:
    per = {}
    for l in a.source_layers:
        if l not in b.jacobians:
            continue
        A, B = a.jacobians[l].float(), b.jacobians[l].float()
        per[l] = {"cos": float((A * B).sum() / (A.norm() * B.norm())),
                  "rel_diff": float((A - B).norm() / B.norm())}
    cs = sorted(v["cos"] for v in per.values())
    return {"per_layer": per, "median_cos": cs[len(cs) // 2] if cs else float("nan")}
