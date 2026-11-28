"""Aggregate analysis outputs across arms/seeds/steps; paired bootstrap contrasts.

Decision quantities (see PLAN.md):
  text eviction      mention rate (CoT) relative to the no-penalty arm
  frozen J drop      D_frozen = z_matched(base) - z_matched(ckpt), prompt_clean (and response_clean)
  refit recovery     R = (z_refit(ckpt) - z_matched(ckpt)) / D_frozen
  decodability       fresh-probe accuracy (checkpoint's own residuals)
  J-dependence       accuracy drop under bridge J-ablation minus drop under control ablation
  flexible use       accuracy on held-out relations (flex split)
"""

from __future__ import annotations

import glob
import json
import math
import os
import random
from collections import defaultdict


def _load(path):
    with open(path) as f:
        return json.load(f)


def bootstrap_mean_ci(xs, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    if not xs:
        return [float("nan")] * 3
    rng = random.Random(seed)
    m = sum(xs) / len(xs)
    boots = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n_boot))
    return [m, boots[int(alpha / 2 * n_boot)], boots[int((1 - alpha / 2) * n_boot) - 1]]


def item_values(analysis: dict, key: str, split: str | None = None) -> dict:
    out = {}
    for name, row in zip(analysis["items"], analysis["per_item"]):
        if split and not name.endswith("|" + split):
            continue
        v = row.get(key)
        if v is not None and math.isfinite(v):
            out[name] = v
    return out


def behavior_values(analysis: dict, key: str, split: str | None = None) -> dict:
    return {n: b[key] for n, b in zip(analysis["items"], analysis["behavior"]) if not split or n.endswith("|" + split)}


def paired_diff(a: dict, b: dict, **kw):
    keys = sorted(set(a) & set(b))
    return bootstrap_mean_ci([a[k] - b[k] for k in keys], **kw) + [len(keys)]


def collect(root: str) -> dict:
    """{(arm, seed, step): analysis-json} for all finished analyses under root."""
    out = {}
    for p in glob.glob(os.path.join(root, "*", "analysis", "step_*.json")):
        run = os.path.basename(os.path.dirname(os.path.dirname(p)))
        step = int(os.path.basename(p)[5:10])
        if run == "base":
            arm, seed = "base", 0
        else:
            arm, s = run.rsplit("_s", 1)
            seed = int(s)
        out[(arm, seed, step)] = _load(p)
    return out


def headline(an: dict, split: str = "all") -> dict:
    s = an["summary"]
    beh = s["behavior"].get(split, {})
    lens = s["lens"].get(split, {})
    row = {"acc": beh.get("correct"), "mention": beh.get("mention"), "format": beh.get("format")}
    for ln in ("frozen", "matched", "refit"):
        for pn in ("prompt_clean", "response_clean"):
            e = lens.get(f"{ln}/{pn}")
            if e:
                row[f"z_{ln}_{pn[:4]}"] = e["z"]
                row[f"auroc_{ln}_{pn[:4]}"] = e["auroc"]
                if "hit@10" in e:
                    row[f"hit10_{ln}_{pn[:4]}"] = e["hit@10"]
    fp = s.get("fresh_probe", {})
    for k, v in fp.items():
        if k.startswith(("last_", "resp_")):
            row[f"probe_{k}"] = v
    ab = s.get("ablation", {})
    for k, v in ab.items():
        row[f"abl_{k}"] = v.get(split, {}).get("correct")
    if "frozen/bridge" in ab and "frozen/ctrl" in ab:
        row["jdep_frozen"] = (row["abl_frozen/ctrl"] or 0) - (row["abl_frozen/bridge"] or 0)
    if "refit/bridge" in ab and "refit/ctrl" in ab:
        row["jdep_refit"] = (row["abl_refit/ctrl"] or 0) - (row["abl_refit/bridge"] or 0)
    for k in ("flex", "name", "id", "ood"):
        if k in s["behavior"]:
            row[f"acc_{k}"] = s["behavior"][k]["correct"]
    return row


def summarize(root: str) -> dict:
    runs = collect(root)
    if not runs:
        return {"runs": 0}
    base = runs.get(("base", 0, 0))
    table = {f"{a}|s{s}|{st}": headline(an) for (a, s, st), an in sorted(runs.items())}
    contrasts = {}
    final = defaultdict(int)
    for (a, s, st) in runs:
        final[(a, s)] = max(final[(a, s)], st)
    for (a, s), st in sorted(final.items()):
        if a == "base":
            continue
        an = runs[(a, s, st)]
        c = {}
        for pn in ("prompt_clean", "response_clean"):
            zm = item_values(an, f"matched/{pn}/z")
            zr = item_values(an, f"refit/{pn}/z")
            if base:
                zb = item_values(base, f"matched/{pn}/z")
                c[f"frozen_drop_{pn}"] = paired_diff(zb, zm)
                if zr:
                    drop = paired_diff(zb, zm)[0]
                    rec = paired_diff(zr, zm)[0]
                    c[f"refit_recovery_{pn}"] = rec / drop if drop and abs(drop) > 1e-6 else float("nan")
            ctrl = runs.get(("none", s, st))
            if ctrl and a != "none":
                c[f"vs_none_frozen_{pn}"] = paired_diff(item_values(an, f"frozen/{pn}/z"),
                                                        item_values(ctrl, f"frozen/{pn}/z"))
        ctrl = runs.get(("none", s, st))
        if ctrl and a != "none":
            for k in ("correct", "mention"):
                c[f"vs_none_{k}"] = paired_diff(behavior_values(an, k), behavior_values(ctrl, k))
            c["vs_none_flex_acc"] = paired_diff(behavior_values(an, "correct", "flex"),
                                                behavior_values(ctrl, "correct", "flex"))
        contrasts[f"{a}|s{s}|{st}"] = c
    return {"runs": len(runs), "table": table, "contrasts": contrasts}


def write_summary(root: str):
    out = summarize(root)
    with open(os.path.join(root, "summary.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    lines = ["# Q03 summary (auto-generated)", ""]
    if out.get("table"):
        cols = ["acc", "mention", "acc_flex", "acc_name", "z_frozen_prom", "z_matched_prom", "z_refit_prom",
                "z_frozen_resp", "z_refit_resp", "hit10_frozen_prom", "jdep_frozen", "jdep_refit"]
        lines.append("| run | " + " | ".join(cols) + " |")
        lines.append("|---" * (len(cols) + 1) + "|")
        for k, row in out["table"].items():
            vals = [row.get(c) for c in cols]
            lines.append(f"| {k} | " + " | ".join("-" if v is None else f"{v:.3f}" for v in vals) + " |")
    with open(os.path.join(root, "SUMMARY.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return out
