"""Offline analysis (CPU, no model): H1 sharp-energy ranking, H2 regression onto the Phase 1c
radii (with the gain / curvature decomposition), H3 swap table.

usage: python projects/q05_sharp_directions/src/q05/analysis.py --local <dir> [--local <dir> ...]
           [--global <dir> ...] --out <analysis.json>
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from q05.metrics import EPS_GRID  # noqa: E402

I03, I1 = EPS_GRID.index(0.3), EPS_GRID.index(1.0)
I01 = EPS_GRID.index(0.1)
BAND = (0.38, 0.92)


def family(name: str) -> str:
    if re.search(r"_(rm|only)_k\d+$", name):
        return name
    for pat, fam in [(r"^jlens_active_r\d+$", "jlens_active_rest"), (r"^random_iso_\d+$", "random_iso"),
                     (r"^random_sigma_\d+$", "random_sigma"), (r"^sae_active_\d+$", "sae_active"),
                     (r"^sae_random_\d+$", "sae_random")]:
        if re.match(pat, name):
            return fam
    return name


def load_rows(dirs: list[str]) -> list[dict]:
    rows = []
    for d in dirs:
        for path in sorted(glob.glob(os.path.join(d, "ctx_*.json"))):
            with open(path) as f:
                ctx = json.load(f)
            for name, r in ctx["rows"].items():
                rec = {"model": ctx["model"], "prompt": ctx["prompt_idx"], "pos": ctx["pos"], "last": ctx["last"],
                       "layer": ctx["layer"], "depth": ctx["depth"], "ctx": (ctx["model"], ctx["prompt_idx"], ctx["pos"], ctx["layer"]),
                       "name": name, "family": family(name), "gain": r["gain"], "kappa": r["kappa"],
                       "g1_norm": r["g1_norm"], "g2_norm": r["g2_norm"], "r1_03": r["r1"][I03], "r1_1": r["r1"][I1],
                       "r1_01": r["r1"][I01], "q1_01": r["q1"][I01], "q1_03": r["q1"][I03],
                       "eps": r.get("eps", {}), "rayleigh": r.get("rayleigh", {}),
                       "rayleigh_over_chance": r.get("rayleigh_over_chance", {}), "p1c": r.get("p1c"),
                       "freeze": r.get("freeze")}
                rows.append(rec)
    return rows


def boot_median_ci(x, groups, n_boot=1000, seed=0):
    """Median with a cluster-bootstrap (over ``groups``) 95% CI."""
    x, groups = np.asarray(x, float), np.asarray(groups)
    if len(x) == 0:
        return [math.nan] * 3
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    rng = np.random.default_rng(seed)
    meds = []
    for _ in range(n_boot):
        pick = rng.choice(ug, len(ug))
        meds.append(np.median(np.concatenate([x[idx[g]] for g in pick])))
    return [float(np.median(x)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))]


def h1_table(rows, ops=("F", "G", "H", "R"), ks=(1, 5, 15, 50)):
    out = {}
    for last in (True, False):
        for op in ops:
            for k in ks:
                fam_vals = defaultdict(lambda: ([], []))
                for r in rows:
                    if r["last"] != last or not (BAND[0] <= r["depth"] <= BAND[1]):
                        continue
                    e = r["eps"].get(op, {}).get(str(k), r["eps"].get(op, {}).get(k))
                    if e is None:
                        continue
                    fam_vals[r["family"]][0].append(e)
                    fam_vals[r["family"]][1].append(r["prompt"])
                if fam_vals:
                    out[f"{'last' if last else 'middle'}/{op}/k{k}"] = {
                        f: boot_median_ci(v, g) for f, (v, g) in sorted(fam_vals.items())}
    return out


def paired_vs_active(rows, op="F", k=15, last=True):
    """Within-context paired comparison of eps_k: jlens_active minus each family (Wilcoxon)."""
    from scipy.stats import wilcoxon
    by_ctx = defaultdict(dict)
    for r in rows:
        if r["last"] != last or not (BAND[0] <= r["depth"] <= BAND[1]):
            continue
        e = r["eps"].get(op, {}).get(str(k), r["eps"].get(op, {}).get(k))
        if e is not None:
            by_ctx[r["ctx"]].setdefault(r["family"], []).append(e)
    fams = sorted({f for c in by_ctx.values() for f in c} - {"jlens_active"})
    out = {}
    for f in fams:
        diffs = [c["jlens_active"][0] - np.mean(c[f]) for c in by_ctx.values() if f in c and "jlens_active" in c]
        if len(diffs) >= 5:
            out[f] = {"n": len(diffs), "median_diff": float(np.median(diffs)),
                      "p_wilcoxon": float(wilcoxon(diffs).pvalue) if np.any(np.asarray(diffs) != 0) else 1.0}
    return out


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def _design(rows, cols, fe=True):
    """Within-context demeaned design (context fixed effects)."""
    X = np.array([[c(r) for c in cols] for r in rows], float)
    if fe:
        ctx = [r["ctx"] for r in rows]
        for g in set(ctx):
            ix = [i for i, c in enumerate(ctx) if c == g]
            X[ix] -= X[ix].mean(0)
    return X


def ols_r2(y, X):
    Xc = np.column_stack([np.ones(len(y)), X]) if X.size else np.ones((len(y), 1))
    beta, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    resid = y - Xc @ beta
    return 1 - resid.var() / y.var() if y.var() > 0 else math.nan, beta


def logit(p):
    p = min(max(p, 1e-9), 1 - 1e-9)
    return math.log(p / (1 - p))


def h2_regression(rows, target="p1c_r1_03", op="F", k=15, n_boot=500, seed=0):
    """Nested OLS with context fixed effects:
       M0 type dummies (J vs random vs logit ...), M1 + log gain, M2 + logit(eps_k),
       M3 + log kappa (only for logit-relative targets). Reports R^2, the J-vs-random
       coefficient in each model (mediation), and cluster-bootstrap CIs over prompts."""
    def y_of(r):
        if target == "p1c_r1_03":
            return math.log(max(r["p1c"]["r1"][I03], 1e-12)) if r.get("p1c") else None
        if target == "p1c_r1_1":
            return math.log(max(r["p1c"]["r1"][I1], 1e-12)) if r.get("p1c") else None
        return math.log(max(r[target], 1e-12))

    def e_of(r):
        e = r["eps"].get(op, {})
        return e.get(str(k), e.get(k))

    use = [r for r in rows if BAND[0] <= r["depth"] <= BAND[1] and r["last"] and y_of(r) is not None and e_of(r) is not None]
    if len(use) < 20:
        return {"n": len(use)}
    fams = sorted({r["family"] for r in use} - {"random"})
    dummies = [lambda r, f=f: float(r["family"] == f) for f in fams]
    lg = [lambda r: math.log(max(r["gain"], 1e-12))]
    le = [lambda r: logit(e_of(r))]
    lk = [lambda r: math.log(max(r["kappa"], 1e-12))]
    models = {"M0_type": dummies, "M1_type_gain": dummies + lg, "M2_type_gain_eps": dummies + lg + le,
              "M2b_type_eps": dummies + le}
    if target.startswith("p1c") or target.startswith("r1"):
        models["M3_type_gain_eps_kappa"] = dummies + lg + le + lk
    y_all = np.array([y_of(r) for r in use])
    ctx = [r["ctx"] for r in use]
    for g in set(ctx):
        ix = [i for i, c in enumerate(ctx) if c == g]
        y_all[ix] -= y_all[ix].mean()

    def fit_all(idx):
        res = {}
        sub = [use[i] for i in idx]
        y = y_all[idx]
        for name, cols in models.items():
            X = _design(sub, cols)
            r2, beta = ols_r2(y, X)
            res[name] = {"r2": r2, "beta": beta[1:].tolist()}
            if "jlens_active" in fams:
                res[name]["b_active"] = float(beta[1 + fams.index("jlens_active")])
        return res

    point = fit_all(np.arange(len(use)))
    prompts = np.array([r["prompt"] for r in use])
    up = np.unique(prompts)
    rng = np.random.default_rng(seed)
    boots = defaultdict(list)
    for _ in range(n_boot):
        pick = rng.choice(up, len(up))
        idx = np.concatenate([np.where(prompts == p)[0] for p in pick])
        b = fit_all(idx)
        for m in models:
            boots[m + ":r2"].append(b[m]["r2"])
            if "b_active" in b[m]:
                boots[m + ":b_active"].append(b[m]["b_active"])
    ci = {k_: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k_, v in boots.items()}
    med = {}
    if "jlens_active" in fams:
        b0, b2 = point["M0_type"]["b_active"], point["M2_type_gain_eps"]["b_active"]
        med = {"b_active_M0": b0, "b_active_M2": b2, "share_of_gap_explained": 1 - b2 / b0 if b0 else math.nan}
    return {"n": len(use), "families": fams, "target": target, "op": op, "k": k, "point": point, "ci": ci,
            "mediation": med}


def spearman_table(rows, op="F", k=15):
    from scipy.stats import spearmanr
    use = [r for r in rows if BAND[0] <= r["depth"] <= BAND[1] and r["last"]]
    e = np.array([r["eps"].get(op, {}).get(str(k), np.nan) for r in use], float)
    out = {}
    for t in ["kappa", "gain", "r1_03", "r1_1", "q1_03"]:
        y = np.array([r[t] for r in use], float)
        ok = np.isfinite(e) & np.isfinite(y)
        if ok.sum() > 10:
            out[t] = float(spearmanr(e[ok], y[ok])[0])
    return out


def family_medians(rows, keys=("gain", "kappa", "r1_03", "q1_03", "r1_01", "q1_01")):
    out = defaultdict(dict)
    for last in (True, False):
        sub = [r for r in rows if r["last"] == last and BAND[0] <= r["depth"] <= BAND[1]]
        for f in sorted({r["family"] for r in sub}):
            fr = [r for r in sub if r["family"] == f]
            out["last" if last else "middle"][f] = {k: float(np.median([r[k] for r in fr])) for k in keys} | {"n": len(fr)}
    return out


def join_checks(rows):
    m = [r["p1c"]["g1_match"] for r in rows if r.get("p1c")]
    t = [r["p1c"]["token_match"] for r in rows if r.get("p1c") and r["p1c"]["token_match"] is not None]
    if not m:
        return {"n": 0}
    m = np.abs(np.array(m))
    return {"n": len(m), "g1_match_median_abs": float(np.median(m)), "g1_match_p90": float(np.percentile(m, 90)),
            "frac_within_1pct": float((m < 0.01).mean()), "token_match_rate": float(np.mean(t)) if t else None}


def freeze_table(rows):
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("freeze"):
            for combo, v in r["freeze"].items():
                out[r["family"]][combo].append(v["g2_norm"] / max(r["g2_norm"], 1e-12))
    return {f: {c: float(np.median(v)) for c, v in d.items()} for f, d in out.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="append", default=[])
    ap.add_argument("--global", dest="glob", action="append", default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    res = {}
    by_model = defaultdict(list)
    for r in load_rows(args.local):
        by_model[r["model"]].append(r)
    for model, rows in by_model.items():
        pv = paired_vs_active(rows)
        res[model] = {
            "n_rows": len(rows), "join": join_checks(rows), "h1": h1_table(rows), "paired_vs_active_F15": pv,
            "paired_holm": holm({k: v["p_wilcoxon"] for k, v in pv.items()}),
            "family_medians": family_medians(rows), "spearman_eps15F": spearman_table(rows),
            "h2": {t: h2_regression(rows, target=t) for t in ["p1c_r1_03", "p1c_r1_1", "r1_03", "kappa", "q1_03"]},
            "h2_G": h2_regression(rows, target="r1_03", op="G"), "freeze": freeze_table(rows),
        }
    for gdir in args.glob:
        for name in ["swaps.json", "replicate.json"]:
            p = os.path.join(gdir, name)
            if os.path.exists(p):
                with open(p) as f:
                    obj = json.load(f)
                if name == "swaps.json":
                    obj = {k: (v["summary"] if isinstance(v, dict) and "summary" in v else v) for k, v in obj.items()
                           if k not in ("removed_energy",)}
                res.setdefault("global", {})[f"{gdir}:{name}"] = obj
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps({m: {"join": v["join"], "spearman": v["spearman_eps15F"]} for m, v in res.items() if m != "global"},
                     indent=1))
    return res


if __name__ == "__main__":
    main()
