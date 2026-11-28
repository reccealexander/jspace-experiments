"""Aggregate Q07 results into results/<tag>/SUMMARY.md + summary.json.

Statistics
- graph metrics (replacement, completeness, node-ablation Spearman, sufficiency): mean over
  prompts with a 95% percentile bootstrap CI (10k resamples); paired difference vs ``trained_s0``
  over the same prompts, with a bootstrap CI and a two-sided sign-flip permutation p-value.
- per-layer fidelity (FVU, splice KL, CE recovered): mean over layers; paired Wilcoxon signed-rank
  across layers vs trained.
- seeds (probe layers): mean +- sd over seeds per arm and layer; one-sided Welch t-test
  trained < arm on FVU (as in 2602.14111).
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np

RNG = np.random.default_rng(0)


def boot_ci(x, n=10000):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    idx = RNG.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def signflip_p(d, n=10000):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return float("nan")
    obs = abs(d.mean())
    s = RNG.choice([-1.0, 1.0], (n, len(d)))
    return float(((np.abs((s * d).mean(1)) >= obs).sum() + 1) / (n + 1))


def graph_metric_vectors(res):
    gs = res.get("graphs") or []
    return {
        "replacement_score": [g["replacement_score"] for g in gs],
        "completeness": [g["completeness"] for g in gs],
        "completeness_ct": [g["completeness_ct"] for g in gs],
        "spearman_live": [g["ablation"].get("spearman_live", np.nan) for g in gs],
        "spearman_frozen": [g["ablation"].get("spearman_frozen", np.nan) for g in gs],
        "nmse_live": [g["ablation"].get("nmse_live", np.nan) for g in gs],
        "suff32_live": [g["sufficiency"]["live"].get("32", {}).get("recovery", np.nan) for g in gs],
        "suff128_live": [g["sufficiency"]["live"].get("128", {}).get("recovery", np.nan) for g in gs],
        "coverage": [g["visited_influence_coverage"] for g in gs],
    }


def summarize_section(sec_dir, ref="trained_s0"):
    from scipy.stats import wilcoxon
    arms = {}
    for p in sorted(glob.glob(os.path.join(sec_dir, "*.json"))):
        r = json.load(open(p))
        if "fidelity" in r:
            arms[r["name"]] = r
    out = {}
    refv = graph_metric_vectors(arms[ref]) if ref in arms else None
    ref_pl = arms[ref]["fidelity"]["per_layer"] if ref in arms else None
    for name, r in arms.items():
        f = r["fidelity"]
        row = {"mean_fvu": f["mean_fvu"], "full_kl": f["full_kl"], "mean_splice_kl": f.get("mean_splice_kl"),
               "mean_l0": float(np.mean([v["l0"] for v in f["per_layer"].values()]))}
        cer = [v.get("ce_recovered", np.nan) for v in f["per_layer"].values()]
        row["mean_ce_recovered"] = float(np.nanmean(cer)) if cer else float("nan")
        if ref_pl is not None and name != ref:
            common = [l for l in f["per_layer"] if l in ref_pl]
            for key in ("fvu", "splice_kl"):
                a = [f["per_layer"][l].get(key, np.nan) for l in common]
                b = [ref_pl[l].get(key, np.nan) for l in common]
                try:
                    row[f"wilcoxon_p_{key}"] = float(wilcoxon(a, b).pvalue)
                except Exception:
                    row[f"wilcoxon_p_{key}"] = float("nan")
        v = graph_metric_vectors(r)
        for k, xs in v.items():
            row[k] = boot_ci(xs)
            if refv is not None and name != ref and len(refv[k]) == len(xs) and xs:
                d = np.asarray(xs, float) - np.asarray(refv[k], float)
                row[f"diff_{k}"] = boot_ci(d)
                row[f"p_{k}"] = signflip_p(d)
        out[name] = row
    return out


def summarize_seeds(sec_dir):
    from scipy.stats import ttest_ind
    per = {}
    for p in glob.glob(os.path.join(sec_dir, "*.json")):
        r = json.load(open(p))
        if "fidelity" not in r:
            continue
        arm, seed = r["name"].rsplit("_s", 1)
        for l, v in r["fidelity"]["per_layer"].items():
            per.setdefault(arm, {}).setdefault(l, []).append(v["fvu"])
    out = {}
    for arm, layers in per.items():
        out[arm] = {l: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"),
                        "n": len(v)} for l, v in layers.items()}
        if arm != "trained" and "trained" in per:
            for l, v in layers.items():
                t = per["trained"].get(l)
                if t and len(t) > 1 and len(v) > 1:
                    out[arm][l]["welch_p_trained_lower"] = float(ttest_ind(t, v, equal_var=False, alternative="less").pvalue)
    return out


def _fmt(x):
    if isinstance(x, (list, tuple)) and len(x) == 3:
        return f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"
    if isinstance(x, float):
        return f"{x:.4g}"
    return str(x)


def summarize(results_dir):
    summary = {}
    lines = [f"# Q07 summary ({results_dir})", ""]
    for sec in ("eval_plt", "eval_clt"):
        d = os.path.join(results_dir, sec)
        if not os.path.isdir(d):
            continue
        s = summarize_section(d)
        summary[sec] = s
        cols = ["mean_fvu", "mean_splice_kl", "full_kl", "mean_ce_recovered", "mean_l0", "replacement_score",
                "completeness", "spearman_live", "suff32_live"]
        lines += [f"## {sec}", "", "| arm | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for name, row in s.items():
            lines.append(f"| {name} | " + " | ".join(_fmt(row.get(c, "")) for c in cols) + " |")
        lines.append("")
    d = os.path.join(results_dir, "eval_seeds")
    if os.path.isdir(d):
        summary["eval_seeds"] = summarize_seeds(d)
        lines += ["## seeds (probe layers, FVU mean +- sd)", "", "```", json.dumps(summary["eval_seeds"], indent=1), "```", ""]
    p = os.path.join(results_dir, "eval_lens", "trained_model.json")
    if os.path.exists(p):
        r = json.load(open(p))
        summary["eval_lens"] = r
        lines += ["## lens controls (trained model)", "", "| lens | mean KL | mean top1 | perturb cos_sum | " +
                  " | ".join(f"{e} p@10" for e in r["evals"]) + " |", "|---" * (4 + len(r["evals"])) + "|"]
        for n in r["readout"]:
            if n in ("layers", "n_positions"):
                continue
            ro = r["readout"][n]
            pc = r["perturb"].get(n, {}).get("cos_sum", [float("nan")])
            ev = " | ".join(f"{r['evals'][e]['pass_at_k_band'][n]['10']:.3f}" for e in r["evals"])
            lines.append(f"| {n} | {np.mean(ro['kl']):.3f} | {np.mean(ro['top1']):.3f} | {np.mean(pc):.3f} | {ev} |")
        lines.append("")
    for p in sorted(glob.glob(os.path.join(results_dir, "eval_lens", "own_*.json"))):
        r = json.load(open(p))["readout"]
        lines.append(f"- {os.path.basename(p)}: " + ", ".join(
            f"{n} KL {np.mean(v['kl']):.3f}" for n, v in r.items() if n not in ("layers", "n_positions")))
    with open(os.path.join(results_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=str)
    with open(os.path.join(results_dir, "SUMMARY.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return summary


if __name__ == "__main__":
    import sys
    summarize(sys.argv[1])
