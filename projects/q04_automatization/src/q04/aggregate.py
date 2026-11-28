"""Dose-response curves and the pre-registered contrasts (PLAN.md, "Decision rules").

Reference checkpoint (per run): the earliest checkpoint whose ``cap_practiced``
accuracy is at least ``acc_ref`` (default 0.9); if none reaches it, the checkpoint
with the highest practiced accuracy. Final checkpoint: the last one (rigid 4096
steps and flexible 16384 steps have the same capital-item dose); the flexible arm
is also read at the step-matched checkpoint.

Paired contrasts use only trials (item, swap target) that are base-correct at both
checkpoints. CIs: two-level bootstrap (seeds, then items).
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np

SWAP_CONDS = ["j_a1", "j_a2", "jrefit_a2", "logit_a2", "ctrl_a2", "j_final_a2", "ortho_a2"]
ABL = ["abl_j10_win", "abl_j10_band", "abl_rand10_win", "abl_country_win"]


def lens_tag(cfg):
    spec = str(cfg["lens"])
    return f"fit{spec.split(':')[1]}" if spec.startswith("fit:") else os.path.basename(spec).replace(".pt", "")


def load_run(rd, tag, sub="analysis"):
    out = {}
    for p in sorted(glob.glob(os.path.join(rd, sub, tag, "step_*.json"))):
        with open(p) as f:
            res = json.load(f)
        vp = p.replace(".json", "_vectors.pt")
        res["_vectors_path"] = vp if os.path.exists(vp) else None
        out[int(os.path.basename(p)[5:-5])] = res
    return out


def vec_cos_to_base(res, base_res):
    """Mean cosine between this checkpoint's refitted bridge vectors and the base
    model's (same prompts), over the swap window."""
    import torch

    if not res.get("_vectors_path") or not base_res.get("_vectors_path"):
        return None
    a = torch.load(res["_vectors_path"], weights_only=True)
    b = torch.load(base_res["_vectors_path"], weights_only=True)
    cs = [torch.nn.functional.cosine_similarity(a[l], b[l], dim=-1).mean().item() for l in a if l in b]
    return float(np.mean(cs)) if cs else None


def curve_row(step, res):
    s = res["summary"]
    meta = res.get("meta", {})
    row = {"step": step, "capital_dose": meta.get("capital_dose", 0.0), "lora_delta_fro": meta.get("lora_delta_fro"),
           "acc": {k: v[0] for k, v in s["acc"].items()},
           "margin": s.get("margin_median", {}), "bridge_rr_final": s["bridge_rr_final_max"],
           "bridge_rr_desc": s.get("bridge_rr_desc_max", {}), "swap": {}, "ablation": {}, "wiki": s["wiki"]}
    for name, d in s["swap"].items():
        row["swap"][name] = {c: {"success": v["success"][0], "ld_shift": v["ld_shift_median"], "parrot": v["parrot"][0],
                                 "d_target": v.get("d_target_median"), "d_answer": v.get("d_answer_median")}
                             for c, v in d.items() if isinstance(v, dict)}
        if "j_a2" in d and "ctrl_a2" in d:  # target-specific part of the logit effect
            row["swap"][name]["specific_ld_shift"] = d["j_a2"]["ld_shift_median"] - d["ctrl_a2"]["ld_shift_median"]
        row["swap"][name]["n"] = d["n"]
    for name, d in s["ablation"].items():
        row["ablation"][name] = {a: {"acc": v["acc"][0], "dlogp": v["dlogp_mean"]} for a, v in d.items()
                                 if isinstance(v, dict)}
    pr = s["probes"]
    for pos in ("final", "desc"):
        for v in ("full", "inside_j", "outside_j", "outside_rand"):
            vals = [x for k, x in pr.items() if k.startswith(f"{pos}/") and k.endswith(f"/{v}")]
            row.setdefault("probe", {})[f"{pos}/{v}"] = float(np.mean(vals)) if vals else None
    row["probe"]["chance"] = pr.get("chance")
    return row


def ref_step(rows, acc_ref):
    for r in rows:
        if r["acc"].get("cap_practiced", 0) >= acc_ref and r["step"] > 0:
            return r["step"]
    return max(rows, key=lambda r: r["acc"].get("cap_practiced", 0))["step"]


def paired(res_a, res_b, set_name, kind, cond):
    """{trial_key: (value_at_a, value_at_b)} over trials/items present at both."""
    def index(res):
        d = res["interventions"].get(set_name, {})
        if kind == "swap":
            return {f"{t['key']}>{t['tgt']}": t[cond]["success"] for t in d.get("trials", []) if cond in t}
        return {a["key"]: a[cond]["correct"] for a in d.get("ablations", []) if cond in a}

    A, B = index(res_a), index(res_b)
    return {k: (A[k], B[k]) for k in A if k in B}


def boot_samples(values_by_seed, stat, n_boot, rng):
    seeds = sorted(values_by_seed)
    out = []
    for _ in range(n_boot):
        sample = []
        for s in rng.choice(seeds, size=len(seeds), replace=True):
            vals = list(values_by_seed[s].values())
            if not vals:
                continue
            idx = rng.integers(0, len(vals), size=len(vals))
            sample += [vals[i] for i in idx]
        out.append(stat(sample) if sample else np.nan)
    return np.array(out)


def mean_diff(pairs):
    return float(np.mean([b - a for a, b in pairs])) if pairs else float("nan")


def contrast(runs_by_arm, set_name, kind, cond, n_boot=2000, seed=0):
    """Per arm: change from reference to final; and rigid - flexible."""
    rng = np.random.default_rng(seed)
    out, samples = {}, {}
    for arm, runs in runs_by_arm.items():
        vbs = {s: paired(r["res"][r["ref"]], r["res"][r["final"]], set_name, kind, cond)
               for s, r in runs.items() if r["ref"] in r["res"] and r["final"] in r["res"]}
        if not vbs:
            continue
        pooled = [v for d in vbs.values() for v in d.values()]
        b = boot_samples(vbs, mean_diff, n_boot, rng)
        samples[arm] = b
        out[arm] = {"change": mean_diff(pooled), "ci": [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))],
                    "n_pairs": len(pooled),
                    "ref_rate": float(np.mean([a for a, _ in pooled])) if pooled else None,
                    "final_rate": float(np.mean([b_ for _, b_ in pooled])) if pooled else None}
    if "rigid" in samples and "flexible" in samples:
        d = samples["rigid"] - samples["flexible"]
        out["rigid_minus_flexible"] = {"diff": out["rigid"]["change"] - out["flexible"]["change"],
                                       "ci": [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))]}
    return out


def aggregate(cfg, rdir, runs, out_name="aggregate"):
    tag = lens_tag(cfg)
    ag = cfg.get("aggregate", {})
    acc_ref = ag.get("acc_ref", 0.9)
    curves, by_arm = {}, {}
    for arm, seed in runs:
        res = load_run(os.path.join(rdir, f"{arm}_s{seed}"), tag)
        if not res:
            continue
        rows = [curve_row(s, res[s]) for s in sorted(res)]
        for r in rows:
            r["refit_vec_cos_base"] = vec_cos_to_base(res[r["step"]], res[0]) if 0 in res else None
            r["refit_vec_cos_frozen"] = res[r["step"]]["summary"].get("refit_vec_cos_frozen_mean")
        curves[f"{arm}_s{seed}"] = rows
        by_arm.setdefault(arm, {})[seed] = {"res": res, "ref": ref_step(rows, acc_ref), "final": max(res)}
    report = {"lens_tag": tag, "acc_ref": acc_ref, "curves": curves,
              "ref_final": {f"{a}_s{s}": {"ref": r["ref"], "final": r["final"]} for a, d in by_arm.items()
                            for s, r in d.items()},
              "contrasts": {}}
    for set_name in cfg["analysis"].get("swap_sets", ["cap_practiced", "cap_template", "cap_heldout"]):
        c = {}
        for cond in SWAP_CONDS:
            c[f"swap/{cond}"] = contrast(by_arm, set_name, "swap", cond, n_boot=ag.get("n_boot", 2000))
        for a in ABL:
            c[f"ablation/{a}"] = contrast(by_arm, set_name, "ablation", a, n_boot=ag.get("n_boot", 2000))
        report["contrasts"][set_name] = c
    report["decisions"] = decide(report, ag)
    os.makedirs(rdir, exist_ok=True)
    with open(os.path.join(rdir, f"{out_name}.json"), "w") as f:
        json.dump(report, f, indent=1)
    with open(os.path.join(rdir, f"{out_name}.md"), "w") as f:
        f.write(markdown(report))
    print(markdown(report), flush=True)
    return report


def decide(report, ag):
    """Pre-registered rules (PLAN.md). Changes are final - reference."""
    drop_min, eq_band, h3_min = ag.get("drop_min", 0.20), ag.get("equiv_band", 0.10), ag.get("h3_min", 0.15)
    out = {}
    c = report["contrasts"].get("cap_practiced", {})
    for arm in ("rigid", "flexible"):
        sw = c.get("swap/j_a2", {}).get(arm)
        ab = c.get("ablation/abl_j10_win", {}).get(arm)
        if not sw:
            continue
        lo, hi = sw["ci"]
        if sw["change"] <= -drop_min and hi < 0:
            v = "H1 supported (swap dependence falls)"
        elif lo > -eq_band and hi < eq_band:
            v = "H1 rejected (equivalence: change within +-%.2f)" % eq_band
        else:
            v = "inconclusive"
        out[arm] = {"swap_j_a2_change": sw["change"], "ci": sw["ci"], "verdict": v,
                    "ablation_j10_win_acc_change": ab["change"] if ab else None}
        rf = c.get("swap/jrefit_a2", {}).get(arm)
        if rf:
            out[arm]["jrefit_a2_change"] = rf["change"]
            out[arm]["frozen_lens_artifact"] = bool(abs(rf["change"] - sw["change"]) > ag.get("refit_tol", 0.05))
    h3 = c.get("swap/j_a2", {}).get("rigid_minus_flexible")
    if h3:
        lo, hi = h3["ci"]
        out["H3"] = {"rigid_minus_flexible": h3["diff"], "ci": h3["ci"],
                     "verdict": "H3 supported (rigid automatizes more)" if h3["diff"] <= -h3_min and hi < 0
                     else ("H3 rejected" if lo > -eq_band and hi < eq_band else "inconclusive")}
    return out


def markdown(report):
    lines = [f"# Q04 aggregate (lens {report['lens_tag']})", ""]
    for run, rows in report["curves"].items():
        lines += [f"## {run}", "",
                  "| step | cap dose | acc prac | acc held | J swap a2 prac | refit-vec swap | J swap a2 held | logit a2 | ctrl | J-abl win acc | rand-abl acc | probe out-J | probe in-J | bridge RR | vec cos base | wiki NLL |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            sp = r["swap"].get("cap_practiced", {})
            sh = r["swap"].get("cap_heldout", {})
            ab = r["ablation"].get("cap_practiced", {})
            g = lambda d, k, f="success": (f"{d[k][f]:.2f}" if k in d else "-")  # noqa: E731
            lines.append(
                f"| {r['step']} | {r['capital_dose']:.0f} | {r['acc'].get('cap_practiced', float('nan')):.2f} | "
                f"{r['acc'].get('cap_heldout', float('nan')):.2f} | {g(sp, 'j_a2')} | {g(sp, 'jrefit_a2')} | {g(sh, 'j_a2')} | "
                f"{g(sp, 'logit_a2')} | {g(sp, 'ctrl_a2')} | {g(ab, 'abl_j10_win', 'acc')} | "
                f"{g(ab, 'abl_rand10_win', 'acc')} | {r['probe'].get('final/outside_j') or float('nan'):.2f} | "
                f"{r['probe'].get('final/inside_j') or float('nan'):.2f} | "
                f"{r['bridge_rr_final'].get('cap_practiced', float('nan')):.2f} | "
                f"{r['refit_vec_cos_base'] if r['refit_vec_cos_base'] is None else round(r['refit_vec_cos_base'], 4)} | "
                f"{r['wiki']['nll']:.3f} |")
        lines.append("")
    lines += ["## Decisions", "", "```", json.dumps(report["decisions"], indent=1), "```", ""]
    return "\n".join(lines)
