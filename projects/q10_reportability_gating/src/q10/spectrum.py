"""Readout spectrum of the J-lens at every fitted layer, and the ranks each pre-registered
rule selects (participation ratio, 50/90/99% of ||W_c J_l||_F^2). This is how the
J-rank is fixed *before* any report is seen. Cheap: one d x d eigendecomposition per
layer. Runs on CPU for Qwen3-0.6B."""

from __future__ import annotations

import json
import os

import torch

from . import lensops, modelio


def run(cfg, log=print):
    hf, tok = modelio.load_model(cfg["model"], device=cfg.get("device", "cuda"), dtype=cfg.get("dtype", "bfloat16"))
    lens = modelio.load_lens(cfg["lens"])
    geom = lensops.LensGeom(hf, lens, center=cfg.get("center", True))
    d = geom.d
    out = {"model": cfg["model"], "d_model": d, "layers": {}}
    for l in lens.source_layers:
        vals, _ = geom.eig(l)
        rec = {"depth": modelio.depth(hf, l)}
        for rule in ["pr", "e50", "e90", "e99"]:
            rec[rule] = geom.rank_for(l, rule)
        c = torch.cumsum(vals, 0) / vals.sum()
        rec["energy_at_frac"] = {str(f): float(c[max(0, round(f * d) - 1)]) for f in (1 / 64, 1 / 16, 1 / 8, 1 / 4, 1 / 2)}
        out["layers"][l] = rec
        log(f"L{l:>2} {100 * rec['depth']:>3.0f}%  PR {rec['pr']:>5}  e50 {rec['e50']:>5}  e90 {rec['e90']:>5}  "
            f"e99 {rec['e99']:>5}  energy@d/16 {rec['energy_at_frac'][str(1 / 16)]:.3f}")
    os.makedirs(cfg["out"], exist_ok=True)
    with open(os.path.join(cfg["out"], "spectrum.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out
