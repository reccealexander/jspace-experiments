"""Summaries and pre-registered contrasts from a run's trials.jsonl.

usage: python -m q10.analyze <run_dir> [<run_dir> ...]   (writes summary.json / summary.md)
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import numpy as np

from . import stats


def load(run_dir):
    rows = []
    with open(os.path.join(run_dir, "trials.jsonl")) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not r.get("pair_done"):
                rows.append(r)
    return rows


def key(r):
    return (r["protocol"], r["arm"], r["cond"], r.get("def"), r["dose"])


def _mean(rs, f):
    v = [r[f] for r in rs if f in r and r[f] is not None]
    return float(np.mean(v)) if v else float("nan")


def cell_table(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    sham = {p: [r for r in rows if r["protocol"] == p and r["arm"] == "own" and r["cond"] == "sham"]
            for p in ("report_first", "answer_first")}
    table = {}
    for k, rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        protocol = k[0]
        cell = {"n": len(rs)}
        if protocol == "source3":
            cell.update({f: _mean(rs, f) for f in ("pA", "pB", "pC", "malformed")})
            for s in "ABC?":
                cell[f"gen_{s}"] = float(np.mean([r.get("source") == s for r in rs]))
        else:
            for f in ("det", "ident", "nonspecific", "steered", "malformed", "answer_correct",
                      "ident_top1_n", "ident_top1_10", "det_score", "steer_score", "kl_I", "disp_qlast_lw",
                      "disp_I_lw"):
                cell[f] = _mean(rs, f)
            ranks = [r["ident_vocab_rank"] for r in rs if "ident_vocab_rank" in r]
            if ranks:
                cell["ident_vocab_rank_median"] = float(np.median(ranks))
            n_id = sum(r.get("ident", 0) for r in rs)
            cell["ident_wilson"] = stats.wilson(n_id, len(rs))
            if sham.get(protocol) and "det_score" in rs[0] and k[2] != "sham":
                cell["det_auroc"] = stats.cluster_bootstrap_auroc(
                    [r["det_score"] for r in rs], [r["concept"] for r in rs],
                    [r["det_score"] for r in sham[protocol]], [r["concept"] for r in sham[protocol]], n_boot=300)
            st = [r for r in rs if r.get("steered") == 1]
            ns = [r for r in rs if r.get("steered") == 0]
            cell["ident_given_steered"] = _mean(st, "ident") if st else float("nan")
            cell["ident_given_not_steered"] = _mean(ns, "ident") if ns else float("nan")
        table["|".join(str(x) for x in k)] = cell
    return table


def per_concept(rows, protocol, arm, cond, d, dose, field):
    rs = [r for r in rows if r["protocol"] == protocol and r["arm"] == arm and r["cond"] == cond
          and r.get("def") == d and r["dose"] == dose and field in r]
    return stats.by_cluster([float(r[field]) for r in rs], [r["concept"] for r in rs])


def contrasts(rows, defs, doses):
    out = {}
    for field in ("ident_top1_n", "ident", "ident_logp"):
        for d in defs:
            for dose in doses:
                for protocol in ("report_first", "answer_first"):
                    J = per_concept(rows, protocol, "own", "J", d, dose, field)
                    nJ = per_concept(rows, protocol, "own", "nonJ", d, dose, field)
                    rnJ = per_concept(rows, protocol, "own", "randNonJ", d, dose, field)
                    sham = per_concept(rows, protocol, "own", "sham", None, 0.0, field)
                    tag = f"{field}|{protocol}|{d}|{dose}"
                    out[f"J-nonJ|{tag}"] = stats.paired_contrast(J, nJ)
                    out[f"nonJ-randNonJ|{tag}"] = stats.paired_contrast(nJ, rnJ)
                    out[f"J-sham|{tag}"] = stats.paired_contrast(J, sham)
                    out[f"nonJ-sham|{tag}"] = stats.paired_contrast(nJ, sham)
    # self-conditioning: answer-first arms, per condition at each dose
    for field in ("ident", "ident_top1_n"):
        for d in [None] + list(defs):
            for dose in doses:
                for cond in (["full"] if d is None else ["J", "nonJ"]):
                    own = per_concept(rows, "answer_first", "own", cond, d, dose, field)
                    txt = per_concept(rows, "answer_first", "text_only", cond, d, dose, field)
                    sta = per_concept(rows, "answer_first", "state_only", cond, d, dose, field)
                    rf = per_concept(rows, "report_first", "own", cond, d, dose, field)
                    sham = per_concept(rows, "answer_first", "own", "sham", None, 0.0, field)
                    tag = f"{field}|{cond}|{d}|{dose}"
                    out[f"AF-RF|{tag}"] = stats.paired_contrast(own, rf)
                    out[f"textonly-sham|{tag}"] = stats.paired_contrast(txt, sham)
                    out[f"stateonly-sham|{tag}"] = stats.paired_contrast(sta, sham)
                    num = np.mean([txt[k] - sham[k] for k in txt if k in sham]) if txt else float("nan")
                    den = np.mean([own[k] - sham[k] for k in own if k in sham]) if own else float("nan")
                    out[f"SCI|{tag}"] = {"sci": float(num / den) if den and abs(den) > 1e-9 else float("nan"),
                                         "num": float(num), "den": float(den)}
    return out


def energy_summary(rows):
    """Mean slot J-energy and concept J-lens rank per condition (report-first, own)."""
    out = defaultdict(dict)
    rs = [r for r in rows if r["protocol"] == "report_first" and r["arm"] == "own"]
    if not rs:
        return {}
    fields = [k for k in rs[0] if k.startswith(("E_", "Jrank_"))]
    groups = defaultdict(list)
    for r in rs:
        groups[(r["cond"], r.get("def"), r["dose"])].append(r)
    for g, grs in groups.items():
        for f in fields:
            v = [x[f] for x in grs if f in x]
            if not v:
                continue
            out["|".join(map(str, g))][f] = float(np.median(v)) if f.startswith("Jrank") else float(np.mean(v))
    return dict(out)


def effect_matched(rows, d, dose, field="ident_top1_n", strata=5):
    """H1': J - nonJ difference within quintiles of the report-slot KL (pooled over the
    two conditions), weighted by stratum size. Controls for J directions simply being
    more potent per unit norm."""
    rs = [r for r in rows if r["protocol"] == "report_first" and r["arm"] == "own" and r.get("def") == d
          and r["dose"] == dose and r["cond"] in ("J", "nonJ") and "kl_I" in r]
    if len(rs) < 2 * strata:
        return {"diff": float("nan"), "n": len(rs)}
    edges = np.quantile([r["kl_I"] for r in rs], np.linspace(0, 1, strata + 1))
    num, den, per = 0.0, 0, []
    for i in range(strata):
        lo, hi = edges[i], edges[i + 1]
        s = [r for r in rs if (lo <= r["kl_I"] <= hi if i == strata - 1 else lo <= r["kl_I"] < hi)]
        J = [r[field] for r in s if r["cond"] == "J"]
        N = [r[field] for r in s if r["cond"] == "nonJ"]
        if J and N:
            w = min(len(J), len(N))
            num += w * (np.mean(J) - np.mean(N))
            den += w
            per.append({"kl": [float(lo), float(hi)], "nJ": len(J), "nNonJ": len(N),
                        "diff": float(np.mean(J) - np.mean(N))})
    return {"diff": float(num / den) if den else float("nan"), "strata": per, "n": len(rs)}


PARAMS = {"Qwen/Qwen3-0.6B": 0.6, "Qwen/Qwen3-1.7B": 1.7, "Qwen/Qwen3-4B": 4.0, "Qwen/Qwen3-8B": 8.0,
          "Qwen/Qwen3-14B": 14.0, "Qwen/Qwen3-32B": 32.0}


def scaling(run_dirs, d, dose, field="ident_top1_n", question_ids=(0, 1, 2), n_boot=2000, seed=0):
    """H5: OLS slope of the per-size report-first J - nonJ difference on log(params),
    restricted to the questions every size shares; CI by resampling concepts."""
    per_size = {}
    for rd in run_dirs:
        if not os.path.exists(os.path.join(rd, "trials.jsonl")):
            continue
        rows = [r for r in load(rd) if r["qi"] in question_ids and r.get("adapter") is None]
        if not rows:
            continue
        J = per_concept(rows, "report_first", "own", "J", d, dose, field)
        N = per_concept(rows, "report_first", "own", "nonJ", d, dose, field)
        keys = sorted(set(J) & set(N))
        if keys:
            per_size[rows[0]["model"]] = {k: J[k] - N[k] for k in keys}
    models = [m for m in per_size if m in PARAMS]
    if len(models) < 2:
        return {"per_size": {m: float(np.mean(list(v.values()))) for m, v in per_size.items()}, "slope": float("nan")}
    x = np.log([PARAMS[m] for m in models])
    concepts = sorted(set.intersection(*[set(per_size[m]) for m in models]))
    Y = np.array([[per_size[m][c] for c in concepts] for m in models])  # [sizes, concepts]
    slope = float(np.polyfit(x, Y.mean(1), 1)[0])
    rng = np.random.default_rng(seed)
    boots = [np.polyfit(x, Y[:, rng.integers(0, len(concepts), len(concepts))].mean(1), 1)[0] for _ in range(n_boot)]
    return {"per_size": {m: float(Y[i].mean()) for i, m in enumerate(models)}, "slope": slope,
            "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))], "n_concepts": len(concepts)}


def summarize(run_dir):
    rows = load(run_dir)
    if not rows:
        return None
    defs = sorted({r["def"] for r in rows if r.get("def")})
    doses = sorted({r["dose"] for r in rows if r["dose"] > 0})
    res = {"n_records": len(rows), "cells": cell_table(rows), "contrasts": contrasts(rows, defs, doses),
           "energy": energy_summary(rows),
           "effect_matched": {f"{d}|{dose}": effect_matched(rows, d, dose) for d in defs for dose in doses}}
    if any("concept_split" in r for r in rows):  # report-LoRA arm: split by train / held-out
        res["by_split"] = {}
        for cs in ("train", "heldout"):
            for qs in ("train", "heldout"):
                sub = [r for r in rows if r.get("concept_split") == cs and r.get("question_split") == qs]
                if sub:
                    res["by_split"][f"concepts_{cs}|questions_{qs}"] = {"cells": cell_table(sub),
                                                                       "energy": energy_summary(sub)}
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(res, f, indent=1)
    lines = ["| protocol | arm | cond | def | dose | n | det | det AUROC | ident (gen) | ident TF top1/N | top1/10 | steered | malformed |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, c in res["cells"].items():
        p, arm, cond, d, dose = k.split("|")
        if p == "source3":
            continue
        au = c.get("det_auroc", [float("nan")])[0]
        lines.append(f"| {p} | {arm} | {cond} | {d} | {dose} | {c['n']} | {c['det']:.2f} | {au:.2f} | "
                     f"{c['ident']:.2f} | {c['ident_top1_n']:.2f} | {c['ident_top1_10']:.2f} | {c['steered']:.2f} | "
                     f"{c['malformed']:.2f} |")
    with open(os.path.join(run_dir, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return res


def summarize_all(run_dirs, out_dir, defs=("subPR", "sp16"), doses=(0.05, 0.1, 0.15, 0.3)):
    for d in run_dirs:
        if os.path.exists(os.path.join(d, "trials.jsonl")):
            summarize(d)
    mains = [d for d in run_dirs if os.path.basename(d).startswith("main_")]
    sc = {f"{d}|{dose}": scaling(mains, d, dose) for d in defs for dose in doses}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "scaling.json"), "w") as f:
        json.dump(sc, f, indent=1)
    return sc


if __name__ == "__main__":
    for d in sys.argv[1:]:
        r = summarize(d)
        print(d, "no records" if r is None else f"{r['n_records']} records")
