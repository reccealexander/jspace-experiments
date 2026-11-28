"""Summaries and the pre-registered decision rule for Q01 (see PLAN.md).

usage: python projects/q01_cross_position_composition/src/analyze.py <out_dir> [--all-items]

Unit of analysis: the item (F1: function x argument, pooled over the natural/slot
variants and layers; F2: two-hop item; F3: binding prompt), restricted to items the
model answers correctly at baseline unless --all-items. Per item, the statistic is
the mean over its rows (layers, variants).
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q01.metrics import bootstrap_ci, holm, paired_test, wilson  # noqa: E402

PRIMARY = {"F1": "jx", "F2": "jx", "F3": "bound"}
COMPARE = {"F1": ["jsT", "jsA", "sx0", "lx", "ux"], "F2": ["jsT", "jsA", "sx0", "lx", "ux"],
           "F3": ["unbound", "jsT", "sx0", "lx", "ux"]}
ROUTES = ("attn_qk", "attn_pv", "mlp", "norm")


def load(out_dir, fam):
    path = os.path.join(out_dir, f"{fam}.jsonl")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def lg(x):
    return None if x is None else math.log10(x)


def per_item(rows, kind, field, fn=lg):
    acc = defaultdict(list)
    for r in rows:
        p = r.get("pairs", {}).get(kind)
        if p is None or p.get(field) is None:
            continue
        acc[r["item"]].append(fn(p[field]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def summarize_family(rows, fam, all_items=False):
    if not all_items:
        ok = defaultdict(list)
        for r in rows:  # baseline correctness from prompts that contain the argument
            if r.get("variant") != "slot":
                ok[r["item"]].append(r.get("correct", 0))
        keep = {k for k, v in ok.items() if np.mean(v) >= 0.5}
        rows = [r for r in rows if r["item"] in keep]
    kinds = sorted({k for r in rows for k in r.get("pairs", {})})
    out = {"n_rows": len(rows), "n_items": len({r["item"] for r in rows}), "kinds": {}}
    for kind in kinds:
        ps = [r["pairs"][kind] for r in rows if kind in r.get("pairs", {})]
        ranks = [p["rank_I"] for p in ps if p.get("rank_I") is not None]
        d = {"n": len(ps)}
        if ranks:
            d["median_rank_I"] = float(np.median(ranks))
            d["top10_I"] = float(np.mean([x <= 10 for x in ranks]))
            d["top100_I"] = float(np.mean([x <= 100 for x in ranks]))
            d["median_rank_sum"] = float(np.median([p["rank_sum"] for p in ps if p.get("rank_sum")]))
            dr = [p["rank_I_defl"] for p in ps if p.get("rank_I_defl") is not None]
            if dr:
                d["median_rank_I_defl"] = float(np.median(dr))
            for e in ("0.1", "0.3"):
                fr = [p.get(f"rank_fd{e}") for p in ps if p.get(f"rank_fd{e}") is not None]
                if fr:
                    d[f"median_rank_fd{e}"] = float(np.median(fr))
            d["median_strength"] = float(np.median([p["strength"] for p in ps]))
            item_lr = per_item(rows, kind, "rank_I")
            d["item_log10_rank"] = bootstrap_ci(list(item_lr.values()))
        for idf in ("ident_rel", "ident_arg", "ident_rel_sum", "ident_arg_sum"):
            item_id = per_item(rows, kind, idf, fn=float)
            if item_id:
                vals = list(item_id.values())
                d[idf] = {"mean": float(np.mean(vals)), "ci": bootstrap_ci(vals)[1:],
                          "wilson_rows": wilson(sum(p.get(idf) or 0 for p in ps),
                                                sum(p.get(idf) is not None for p in ps))}
        if any("bind_I" in p for p in ps):
            b = [p["bind_I"] for p in ps]
            d["bind_I_pos_frac"] = float(np.mean([x > 0 for x in b]))
            d["bind_I_median"] = float(np.median(b))
        if any("additivity_relerr" in p for p in ps):
            d["additivity_relerr_max"] = float(max(p["additivity_relerr"] for p in ps if "additivity_relerr" in p))
            sh = defaultdict(list)
            rk = defaultdict(list)
            for p in ps:
                if "route_mlp_cI" not in p:
                    continue
                key = "bind" if "route_mlp_bind" in p else "cI"
                vals = {rt: p[f"route_{rt}_{key}"] for rt in ROUTES}
                tot_abs = sum(abs(v) for v in vals.values()) or 1e-30
                for rt, v in vals.items():
                    sh[rt].append(abs(v) / tot_abs)
                    rk[rt].append(p[f"route_{rt}_rank"])
                sh["attn_signed"].append((vals["attn_qk"] + vals["attn_pv"]) / (sum(vals.values()) or 1e-30))
            d["route_abs_share_median"] = {k: float(np.median(v)) for k, v in sh.items()}
            d["route_rank_median"] = {k: float(np.median(v)) for k, v in rk.items()}
            d["frozen_norm_ratio_median"] = float(np.median([p["frozen_norm_ratio"] for p in ps if "frozen_norm_ratio" in p]))
            d["frozen_rank_median"] = float(np.median([p["frozen_rank"] for p in ps if "frozen_rank" in p]))
        if any("check_relerr" in p for p in ps):
            d["check_relerr_median"] = float(np.median([p["check_relerr"] for p in ps if "check_relerr" in p]))
            d["check_relerr_max"] = float(max(p["check_relerr"] for p in ps if "check_relerr" in p))
        if any("attr_by_pos" in p for p in ps):
            pos_share = defaultdict(list)
            err = []
            for p in ps:
                if "attr_by_pos" not in p:
                    continue
                tot = sum(abs(v) for g in p["attr_by_pos"].values() for v in g.values()) or 1e-30
                for g, dd in p["attr_by_pos"].items():
                    for n, v in dd.items():
                        pos_share[f"{g}@{n}"].append(abs(v) / tot)
                err.append(abs(p["attr_total"] - p["cI"] if "bind_I" not in p else p["attr_total"] - p["bind_I"])
                           / max(abs(p["attr_total"]), 1e-12))
            d["attr_pos_abs_share_median"] = {k: float(np.median(v)) for k, v in pos_share.items()}
            d["attr_sum_relerr_median"] = float(np.median(err))
        out["kinds"][kind] = d
    prim = PRIMARY[fam]
    tests = {}
    base = per_item(rows, prim, "rank_I")
    for other in COMPARE[fam]:
        o = per_item(rows, other, "rank_I")
        keys = sorted(set(base) & set(o))
        tests[f"{prim}_vs_{other}"] = paired_test([base[k] for k in keys], [o[k] for k in keys])
    adj = holm({k: v["p"] for k, v in tests.items() if not math.isnan(v["p"])})
    for k in tests:
        tests[k]["p_holm"] = adj.get(k, float("nan"))
    out["tests_log10_rank"] = tests
    if fam == "F3":
        b = per_item(rows, "bound", "bind_I", fn=float)
        u = per_item(rows, "unbound", "bind_I", fn=float)
        keys = sorted(set(b) & set(u))
        out["binding_contrast"] = paired_test([b[k] for k in keys], [u[k] for k in keys])
        out["binding_contrast"]["frac_bound_gt_unbound"] = float(np.mean([b[k] > u[k] for k in keys])) if keys else None
    return out


def head_enrichment(out_dir, rows_by_fam, kinds=("jx", "dx", "bound"), frac_key="top5pct"):
    """P2c: are the heads most attributed (|score|+|softmax|+|pv| top-8 lists) enriched in
    the J-lens OV broadcast heads? Hypergeometric test over heads in the band."""
    from scipy.stats import hypergeom

    path = os.path.join(out_dir, "heads.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        H = json.load(f)
    band = {int(l) for l in H["band"]}
    n_heads = sum(len(g) for g in H["gains"].values())
    bc = {(int(l), int(h)) for l, h, _ in H[frac_key]}
    out = {}
    for fam, rows in rows_by_fam.items():
        for kind in kinds:
            score = defaultdict(float)
            for r in rows:
                p = r.get("pairs", {}).get(kind, {})
                for lst in (p.get("attr_top_heads") or {}).values():
                    for l, h, v in lst:
                        if l in band:
                            score[(l, h)] += abs(v)
            if not score:
                continue
            top = {k for k, _ in sorted(score.items(), key=lambda kv: -kv[1])[:max(1, len(bc))]}
            k = len(top & bc)
            out[f"{fam}/{kind}"] = {"n_top": len(top), "overlap": k, "n_broadcast": len(bc), "n_heads": n_heads,
                                    "p": float(hypergeom.sf(k - 1, n_heads, len(bc), len(top)))}
    return out


def decision(summ):
    """Pre-registered rule (PLAN.md section 'Decision rule')."""
    v = {}
    f1 = summ.get("F1", {}).get("kinds", {})
    jx = f1.get("jx", {})
    idr = jx.get("ident_rel", {})
    t = summ.get("F1", {}).get("tests_log10_rank", {})

    def better(name):
        x = t.get(name, {})
        return x.get("p_holm", 1) < 0.05 and x.get("median_diff", 0) < 0

    h1_f1 = bool(idr and idr["mean"] >= 0.40 and idr["ci"][0] > 0.25 and better("jx_vs_jsT") and better("jx_vs_sx0"))
    f2t = summ.get("F2", {}).get("tests_log10_rank", {}).get("jx_vs_sx0", {})
    f3c = summ.get("F3", {}).get("binding_contrast", {})
    rep = (f2t.get("p", 1) < 0.05 and f2t.get("median_diff", 0) < 0) or \
          (f3c.get("p", 1) < 0.05 and f3c.get("median_diff", 0) > 0)
    dx = f1.get("dx", {}).get("ident_rel", {})
    v["H1_F1_criterion"] = h1_f1
    v["H1_replication"] = bool(rep)
    v["positive_control_dx_ident_rel"] = dx.get("mean")
    if h1_f1 and rep:
        v["H1"] = "SUPPORTED"
    elif not h1_f1 and dx and dx.get("mean", 0) >= 0.40:
        v["H1"] = "REFUTED (instrument sensitive: dx passes, J-lens pairs do not)"
    elif not h1_f1:
        v["H1"] = "NULL, UNINFORMATIVE (positive control dx also fails)"
    else:
        v["H1"] = "PARTIAL (F1 only)"
    sh = jx.get("route_abs_share_median", {})
    if sh:
        attn = sh.get("attn_qk", 0) + sh.get("attn_pv", 0)
        v["H2_attn_share"] = attn
        v["H2_mlp_share"] = sh.get("mlp")
        v["H2"] = "SUPPORTED" if attn >= 0.5 and sh.get("mlp", 1) <= 0.25 else \
            ("REFUTED (MLP route dominates)" if sh.get("mlp", 0) > attn else "MIXED")
    return v


def fmt(summ):
    lines = []
    for fam, s in summ.items():
        if fam in ("decision", "head_enrichment"):
            continue
        lines.append(f"== {fam}: {s['n_items']} items, {s['n_rows']} rows (baseline-correct items)")
        lines.append(f"{'kind':>7} {'n':>5} {'medR_I':>8} {'top10':>6} {'medR_defl':>9} {'medR_sum':>8} "
                     f"{'id_rel':>6} {'id_arg':>6} {'strength':>8}")
        for k, d in s["kinds"].items():
            lines.append(f"{k:>7} {d['n']:>5} {d.get('median_rank_I', float('nan')):>8.0f} "
                         f"{d.get('top10_I', float('nan')):>6.2f} {d.get('median_rank_I_defl', float('nan')):>9.0f} "
                         f"{d.get('median_rank_sum', float('nan')):>8.0f} "
                         f"{d.get('ident_rel', {}).get('mean', float('nan')):>6.2f} "
                         f"{d.get('ident_arg', {}).get('mean', float('nan')):>6.2f} "
                         f"{d.get('median_strength', float('nan')):>8.3f}")
        for k, d in s["kinds"].items():
            if "route_abs_share_median" in d:
                lines.append(f"  routes[{k}]: abs share {d['route_abs_share_median']}; rank {d['route_rank_median']}; "
                             f"additivity err max {d['additivity_relerr_max']:.1e}; frozen |I_f|/|I| "
                             f"{d['frozen_norm_ratio_median']:.2f}")
            if "check_relerr_median" in d:
                lines.append(f"  check[{k}]: nested-jvp vs rev-over-rev rel err median {d['check_relerr_median']:.1e} "
                             f"max {d['check_relerr_max']:.1e}")
            if "attr_pos_abs_share_median" in d:
                top = sorted(d["attr_pos_abs_share_median"].items(), key=lambda kv: -kv[1])[:6]
                lines.append(f"  attribution[{k}]: sum err {d['attr_sum_relerr_median']:.1e}; top sites {top}")
        for k, t in s["tests_log10_rank"].items():
            lines.append(f"  test {k}: n={t['n']} median dlog10rank={t['median_diff']:+.2f} p={t['p']:.2g} "
                         f"holm={t['p_holm']:.2g}")
        if "binding_contrast" in s:
            lines.append(f"  binding contrast bound-unbound: {s['binding_contrast']}")
    lines.append(f"== head enrichment (top attributed vs OV broadcast heads): {summ.get('head_enrichment')}")
    lines.append(f"== decision: {summ.get('decision')}")
    return "\n".join(lines)


def analyze(out_dir, all_items=False):
    summ = {}
    for fam in ("F1", "F2", "F3"):
        rows = load(out_dir, fam)
        if rows:
            summ[fam] = summarize_family(rows, fam, all_items)
    summ["decision"] = decision(summ)
    summ["head_enrichment"] = head_enrichment(out_dir, {f: load(out_dir, f) for f in ("F1", "F2", "F3")})
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summ, f, indent=1)
    txt = fmt(summ)
    with open(os.path.join(out_dir, "SUMMARY.txt"), "w") as f:
        f.write(txt + "\n")
    print(txt)
    return summ


if __name__ == "__main__":
    analyze(sys.argv[1], all_items="--all-items" in sys.argv)
