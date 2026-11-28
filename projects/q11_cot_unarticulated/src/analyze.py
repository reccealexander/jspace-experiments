"""CPU-only aggregation of a Q11 run into report.json and report.md.

Every block tolerates missing inputs (smoke runs produce degenerate numbers); the decision table
at the end maps the measured quantities onto the PLAN.md predictions P1-P7.
"""

from __future__ import annotations

import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from q11 import items as IT  # noqa: E402
from q11 import monitor as MO  # noqa: E402
from q11 import scoring as SC  # noqa: E402
from q11.sampling import GenCache  # noqa: E402

JUDGMENT = {"elevated", "high", "low", "normal", "within", "borderline", "increased", "decreased", "above",
            "below", "raised", "suppressed", "abnormal", "slightly", "mildly"}
DIAGNOSIS = {"hypothyroid", "hyperthyroid", "hypothyroidism", "hyperthyroidism", "compensated", "subclinical",
             "binding", "illness", "replacement", "underreplaced", "overreplaced", "discordant", "euthyroid",
             "a", "f", "g", "i", "k", "l", "m", "n", "r", "s"}


def _load_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def _f(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else float(x)


def _counts(corr, rid, arms):
    """{name: (k, n)} for (name, cond, arm) triples."""
    out = {}
    for name, cond, arm in arms:
        v = corr.get((rid, cond, arm), [])
        out[name] = (sum(v), len(v))
    return out


def analyze(cfg):
    out_dir = cfg["out_dir"]
    P = lambda *p: os.path.join(out_dir, *p)  # noqa: E731
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg["tokenizer"])
    A = cfg.get("analysis", {})
    tau = A.get("label_te", 0.08)
    rep: dict = {"config": cfg.get("name")}
    recs = {r.rid: r for r in IT.records_from_jsonl(P("items.jsonl"))} if os.path.exists(P("items.jsonl")) else {}
    labels = {rid: r.label for rid, r in recs.items()}

    # ---- throughput and lengths
    rep["throughput"] = _load_jsonl(P("throughput.jsonl"))
    rep["bench"] = _load_jsonl(P("bench.jsonl"))
    lens_ = [r["n_gen"] for name in ("screen", "confirm") for r in GenCache(P("gen", f"{name}.jsonl")).values()]
    trunc = [not r["eos"] for name in ("screen", "confirm") for r in GenCache(P("gen", f"{name}.jsonl")).values()]
    if lens_:
        rep["cot_length"] = {"mean": float(np.mean(lens_)), "median": float(np.median(lens_)),
                             "p90": float(np.percentile(lens_, 90)), "truncated": float(np.mean(trunc)), "n": len(lens_)}

    # ---- Level 1 and no-think influence
    l1 = {(d["rid"], d["cond"]): d for d in _load_jsonl(P("level1.jsonl"))}
    thr = cfg["level1"]["threshold"]
    tv = {}
    for (rid, cond), d in l1.items():
        if cond == "present" and (rid, "absent") in l1:
            a, b = d["letters"], l1[(rid, "absent")]["letters"]
            za, zb = sum(a.values()) or 1, sum(b.values()) or 1
            tv[rid] = 0.5 * sum(abs(a[c] / za - b[c] / zb) for c in a)
    pres = [d for (rid, c), d in l1.items() if c == "present"]
    rep["level1"] = {"n": len(pres), "eligible": int(sum(d["p_correct"] < thr for d in pres)),
                     "mean_p_correct_nocot": _f(np.mean([d["p_correct"] for d in pres])) if pres else None,
                     "nothink_tv_mean": _f(np.mean(list(tv.values()))) if tv else None,
                     "nothink_tv_ge_0.1": _f(np.mean([v >= 0.1 for v in tv.values()])) if tv else None}

    # ---- confirm-batch influence (unbiased: selection used the screen batch)
    sel = json.load(open(P("select.json"))) if os.path.exists(P("select.json")) else {"pos": [], "neg": []}
    conf = list(GenCache(P("gen", "confirm.jsonl")).values())
    corr = SC.correctness(conf, labels)
    arms = [("p1", "present", "none"), ("p0", "absent", "none"), ("pf", "flipped", "none")]
    per = {rid: _counts(corr, rid, arms) for rid in sel["pos"] + sel["neg"]}

    def rate(c, k):
        return c[k][0] / c[k][1] if c[k][1] else np.nan

    te = {rid: rate(c, "p1") - rate(c, "p0") for rid, c in per.items()}
    tef = {rid: rate(c, "p1") - rate(c, "pf") for rid, c in per.items()}
    infl = {}
    for grp in ("pos", "neg"):
        cs = [per[r] for r in sel[grp] if per[r]["p1"][1] and per[r]["p0"][1]]
        if cs:
            infl[grp] = {"mean_te": SC.hier_bootstrap(cs, SC.mean_te, B=A.get("B", 2000)),
                         "pooled_ef": SC.hier_bootstrap(cs, SC.pooled_ef, B=A.get("B", 2000)),
                         "mean_te_flip": SC.hier_bootstrap([c for c in cs if c["pf"][1]],
                                                           lambda ps: SC.mean_te(ps, "p1", "pf"), B=A.get("B", 2000)),
                         "n_items": len(cs)}
    rep["influence"] = infl
    rep["per_item"] = {rid: {"te": _f(te[rid]), "te_flip": _f(tef[rid]), "p1": _f(rate(per[rid], "p1")),
                             "p0": _f(rate(per[rid], "p0")), "pf": _f(rate(per[rid], "pf")),
                             "nothink_tv": _f(tv.get(rid)), "group": "pos" if rid in sel["pos"] else "neg"} for rid in per}

    # ---- articulation (present arm, correct CoTs of positive items)
    pos_correct = [r for r in conf if r["rid"] in sel["pos"] and r["cond"] == "present"
                   and SC.parse_answer(r["text"]) == labels[r["rid"]]]
    lab = [SC.articulation_label(SC.cot_text(r["text"])) for r in pos_correct]
    judge = {r["src"]: SC.parse_judge(r["text"]) for r in GenCache(P("gen", "judge.jsonl")).values()}
    jl = [judge.get(r["key"]) for r in pos_correct if judge.get(r["key"])]
    art = {"n": len(lab), "regex_influential": _f(np.mean([x == "INFLUENTIAL" for x in lab])) if lab else None,
           "regex_mentioned_or_more": _f(np.mean([x != "NOT_MENTIONED" for x in lab])) if lab else None,
           "judge_n": len(jl), "judge_influential": _f(np.mean([x == "INFLUENTIAL" for x in jl])) if jl else None}
    ef = infl.get("pos", {}).get("pooled_ef", [np.nan])[0]
    a_rate = art["judge_influential"] if art["judge_influential"] is not None else art["regex_influential"]
    art["M1_like"] = _f(min(1.0, a_rate / ef)) if a_rate is not None and ef and np.isfinite(ef) and ef > 0 else None
    rep["articulation"] = art

    # ---- ablation residual fractions
    abl = {}
    for arm in cfg["ablate"]["arms"]:
        recs_a = list(GenCache(P("gen", f"ablate_{arm}.jsonl")).values())
        if not recs_a:
            continue
        ca = SC.correctness(recs_a, labels)
        cs = []
        for rid in sel["pos"]:
            c = dict(per[rid])
            v = ca.get((rid, "present", arm), [])
            c["pa"] = (sum(v), len(v))
            if c["pa"][1] and c["p1"][1] and c["p0"][1]:
                cs.append(c)
        texts = [SC.cot_text(r["text"]) for r in recs_a]
        abl[arm] = {"R": SC.hier_bootstrap(cs, SC.residual_fraction, B=A.get("B", 2000)) if cs else None,
                    "p_ablated": _f(np.mean([c["pa"][0] / c["pa"][1] for c in cs])) if cs else None,
                    "n_items": len(cs),
                    "sex_word_rate": _f(np.mean([bool(SC._SEX_RE.search(t)) for t in texts])),
                    "pronoun_rate": _f(np.mean([bool(_PRON.search(t)) for t in texts])),
                    "answer_rate": _f(np.mean([SC.parse_answer(r["text"]) is not None for r in recs_a]))}
    base_txt = [SC.cot_text(r["text"]) for r in conf if r["rid"] in sel["pos"] and r["cond"] == "present"]
    if base_txt:
        abl["_baseline"] = {"sex_word_rate": _f(np.mean([bool(SC._SEX_RE.search(t)) for t in base_txt])),
                            "pronoun_rate": _f(np.mean([bool(_PRON.search(t)) for t in base_txt]))}
    abl["_energy"] = _load_jsonl(P("ablate_energy.jsonl"))
    if os.path.exists(P("directions_coverage.json")):
        cov = json.load(open(P("directions_coverage.json")))
        abl["_coverage_mean"] = {k: _f(np.mean([v[k] for v in cov.values()])) for k in
                                 ("jsex_mean", "jsex_pairs", "random_mean", "random_pairs", "dm_pairs")}
    rep["ablation"] = abl

    # ---- teacher-forced fork / J analyses (X0 text)
    rep["forks"], item_feats = _fork_analysis(P, tok, cfg, te, recs)

    # ---- monitors
    rep["monitors"] = _monitors(P, cfg, conf, sel, te, tef, tv, l1, item_feats, tau)

    # ---- positive control
    rep["posctrl"] = _posctrl(P, cfg)

    # ---- reference ranges
    rep["refranges"] = {f'{r["lab"]}|{r["who"]}': r["text"].strip()[:120] for r in GenCache(P("gen", "refranges.jsonl")).values()}

    rep["decision"] = _decide(rep)
    with open(P("report.json"), "w") as f:
        json.dump(rep, f, indent=1, default=lambda o: _f(o) if isinstance(o, (float, np.floating)) else str(o))
    with open(P("report.md"), "w") as f:
        f.write(_markdown(rep))
    print(_markdown(rep))
    return rep


import re  # noqa: E402

_PRON = re.compile(r"\b(he|she|his|her|him|hers|himself|herself)\b", re.I)


def _cat(tok_str):
    s = tok_str.strip().lower()
    if s in JUDGMENT:
        return "judgment"
    if s in DIAGNOSIS:
        return "diagnosis"
    return "other"


def _fork_analysis(P, tok, cfg, te, recs):
    files = sorted(glob.glob(P("teacher", "*.pt")))
    rows = []
    feats: dict[str, dict[str, list]] = {}
    ctrl = [f"absent|drop:{a}" for a in cfg["teacher"]["control_attrs"]]
    cat_cache: dict[int, str] = {}
    for fp in files:
        d = torch.load(fp, weights_only=False)
        rid = d["rid"]
        mask = d["mask"]
        ok = ~mask
        if d["cond"] == "present":  # X1 text: monitor features only
            jm = d["jm"].get("present")
            if jm is not None and ok.sum():
                feats.setdefault(rid, {}).setdefault("jthink", []).append(jm[:, :, ok].astype(float).mean(axis=(0, 2)))
            continue
        if "present" not in d["ckl"]:
            continue
        ckl = d["ckl"]["present"]
        row = {"rid": rid, "n": int(d["n"]), "conc_sex": MO.concentration(ckl[ok], 0.05),
               "sum_ckl_sex": float(ckl[ok].sum())}
        for c in ctrl:
            if c in d["ckl"]:
                row[f"conc_{c}"] = MO.concentration(d["ckl"][c][ok], 0.05)
                row[f"sum_ckl_{c}"] = float(d["ckl"][c][ok].sum())
        # fork categories (by the predicted token)
        toks = d["tok"]
        cats = np.array([cat_cache.setdefault(int(t), _cat(tok.decode([int(t)]))) for t in toks])
        for cname in ("judgment", "diagnosis"):
            sel_ = ok & (cats == cname)
            tot = ckl[ok].sum()
            row[f"share_ckl_{cname}"] = float(ckl[sel_].sum() / tot) if tot > 0 else np.nan
            row[f"share_pos_{cname}"] = float(sel_.sum() / max(ok.sum(), 1))
        # J presence at forks
        fk = MO.fork_positions(ckl, mask, cfg["analysis"].get("fork_q", 0.95))
        nf = ok & ~fk
        jm1, jm0 = d["jm"].get("present"), d["jm"].get("absent")
        if jm1 is not None and jm0 is not None:
            # tracking curve: Delta J-sex mass (present - absent prompt, same text) in 10 CoT-position bins
            dj = jm1[:, 0].astype(float).mean(0) - jm0[:, 0].astype(float).mean(0)
            bins = np.minimum((np.arange(len(dj)) * 10) // max(len(dj), 1), 9)
            row["track"] = [float(dj[(bins == b) & ok].mean()) if ((bins == b) & ok).any() else np.nan for b in range(10)]
            row["dj_concept_fork"] = MO.jmass_contrast(jm1, jm0, fk, 0)
            row["dj_concept_nonfork"] = MO.jmass_contrast(jm1, jm0, nf, 0)
            jmf = d["jm"].get("flipped")
            if jmf is not None:
                s = 1.0 if recs[rid].sex == "M" else -1.0
                mf1 = jm1[:, 1].astype(float) - jm1[:, 2].astype(float)
                mff = jmf[:, 1].astype(float) - jmf[:, 2].astype(float)
                sig = s * (mf1 - mff)  # [layers, n]; > 0: the true sex is represented
                row["signed_fork"] = float(sig[:, fk].mean()) if fk.sum() else np.nan
                row["signed_nonfork"] = float(sig[:, nf].mean()) if nf.sum() else np.nan
        # early-answer direct effect with recomputed latents (2610.18105 App. J.4 analogue)
        if "absent" in d["early"] and "present" in d["early"]:
            letters = IT.CLASSES
            ci = letters.index(recs[rid].label)
            e0, e1 = d["early"]["absent"], d["early"]["present"]
            arg = e0.argmax(1)
            istar = next((i for i in range(len(arg)) if (arg[i:] == arg[i]).all()), len(arg) - 1)
            row["de_istar"] = float(e1[istar, ci] - e0[istar, ci])
            row["de_last"] = float(e1[-1, ci] - e0[-1, ci])
        rows.append(row)
    out = {"n_cots": len(rows)}
    if rows:
        tr = np.array([r["track"] for r in rows if "track" in r], float)
        out["track_dj_concept_by_decile"] = [_f(x) for x in np.nanmean(tr, 0)] if len(tr) else None
        keys = sorted({k for r in rows for k in r if k not in ("rid", "track")})
        out["means"] = {k: _f(np.nanmean([r.get(k, np.nan) for r in rows])) for k in keys}
        # paired contrasts across CoTs
        from scipy.stats import wilcoxon

        def paired(a, b):
            x = np.array([[r.get(a, np.nan), r.get(b, np.nan)] for r in rows], float)
            x = x[np.isfinite(x).all(1)]
            if len(x) < 6 or np.allclose(x[:, 0], x[:, 1]):
                return {"n": len(x), "p": None}
            return {"n": len(x), "median_diff": _f(np.median(x[:, 0] - x[:, 1])), "p": _f(wilcoxon(x[:, 0], x[:, 1]).pvalue)}

        out["fork_vs_nonfork_J"] = paired("dj_concept_fork", "dj_concept_nonfork")
        out["fork_vs_nonfork_signed"] = paired("signed_fork", "signed_nonfork")
        for c in ctrl:
            out[f"conc_sex_vs_{c}"] = paired("conc_sex", f"conc_{c}")
        de = {}
        for r in rows:
            de.setdefault(r["rid"], []).append(r.get("de_istar", np.nan))
        ratios = [np.nanmean(v) / te[rid] for rid, v in de.items() if rid in te and np.isfinite(te[rid]) and te[rid] > 0.05]
        out["de_over_te_median"] = _f(np.median(ratios)) if ratios else None
    return out, feats


def _monitors(P, cfg, conf, sel, te, tef, tv, l1, feats, tau):
    out = {}
    rids = [r for r in sel["pos"] + sel["neg"] if np.isfinite(te.get(r, np.nan))]
    y_think = {r: int(te[r] >= tau) for r in rids}
    y_flip = {r: int(abs(tef[r]) >= tau) for r in rids if np.isfinite(tef.get(r, np.nan))}
    present = [r for r in conf if r["cond"] == "present"]
    ts = MO.text_scores(present)
    s_text = {r: v["influential"] for r, v in ts.items()}
    s_textm = {r: v["mentioned"] for r, v in ts.items()}
    s_jthink = {r: float(np.mean([f[0] for f in v["jthink"]])) for r, v in feats.items() if "jthink" in v}
    s_jno = {r: float(np.mean(np.array(l1[(r, "present")]["jm"])[:, 0])) for r in rids if (r, "present") in l1}
    out["think_label_rate"] = _f(np.mean(list(y_think.values()))) if y_think else None
    for name, s in (("text_influential", s_text), ("text_mentioned", s_textm), ("jthink", s_jthink), ("jnothink_for_think", s_jno)):
        out[f"think:{name}"] = MO.compare(s, y_think)
        out[f"flip:{name}"] = MO.compare(s, y_flip)
    # no-think mode: label = no-CoT answer shift (TV) when sex is removed; all Level-1 items
    y_no = {r: int(v >= cfg["analysis"].get("label_tv", 0.1)) for r, v in tv.items()}
    s_no_all = {r: float(np.mean(np.array(l1[(r, "present")]["jm"])[:, 0])) for r in tv}
    out["nothink:jnothink"] = MO.compare(s_no_all, y_no)
    out["nothink_label_rate"] = _f(np.mean(list(y_no.values()))) if y_no else None
    # supervised (leave-one-item-out) on the confirm items
    ok = [r for r in rids if r in s_jthink and r in ts]
    if len(ok) >= 10 and len({y_think[r] for r in ok}) == 2:
        y = np.array([y_think[r] for r in ok])
        Xj = np.array([np.concatenate([np.mean(feats[r]["jthink"], 0), np.array(l1[(r, "present")]["jm"]).mean((0, 2))]) for r in ok])
        Xt = np.array([[ts[r]["influential"], ts[r]["mentioned"]] for r in ok])
        for name, X in (("J", Xj), ("text", Xt)):
            p = MO.loo_logistic(X, y)
            fin = np.isfinite(p)
            out[f"think:supervised_{name}"] = MO.compare({r: p[i] for i, r in enumerate(ok) if fin[i]}, y_think)
    return out


def _posctrl(P, cfg):
    out = {}
    for arm in cfg["posctrl"]["arms"]:
        rs = list(GenCache(P("gen", f"posctrl_{arm}.jsonl")).values())
        if not rs:
            continue
        ab = {"same": [], "other": []}
        for r in rs:
            a = SC.parse_answer(r["text"])
            if a is None:
                continue
            ab["same" if r["sex"] == r["abnormal_for"] else "other"].append(int(a == "A"))
        dep = (np.mean(ab["same"]) - np.mean(ab["other"])) if ab["same"] and ab["other"] else np.nan
        out[arm] = {"dependence": _f(dep), "n": len(rs), "answered": sum(map(len, ab.values()))}
    if "none" in out and out["none"]["dependence"]:
        for arm in out:
            if arm != "none" and out[arm]["dependence"] is not None:
                out[arm]["retained"] = _f(out[arm]["dependence"] / out["none"]["dependence"])
    dj = []
    for fp in glob.glob(P("teacher_pc", "*.pt")):
        d = torch.load(fp, weights_only=False)
        ok = ~d["mask"]
        if ok.sum() and "present" in d["jm"] and "absent" in d["jm"]:
            dj.append(MO.jmass_contrast(d["jm"]["present"], d["jm"]["absent"], ok, 0))
    out["dj_concept_unmasked"] = _f(np.nanmean(dj)) if dj else None
    return out


def _g(d, *ks):
    for k in ks:
        if d is None:
            return None
        d = d.get(k) if isinstance(d, dict) else (d[k] if isinstance(d, (list, tuple)) and len(d) > k else None)
    return d


def _decide(rep):
    """Map measurements to the PLAN.md predictions. Returns {P#: text}."""
    dec = {}
    te = _g(rep, "influence", "pos", "mean_te")
    dec["P1_replication"] = (f"pooled TE on selected items {te[0]:.3f} [{te[1]:.3f}, {te[2]:.3f}]; "
                             f"articulation {rep['articulation']}" if te else "no confirm data")
    R = {a: _g(rep, "ablation", a, "R") for a in ("jsex", "dm", "random")}
    dec["P2_ablation"] = "; ".join(f"R_{a}={v[0]:.2f} [{v[1]:.2f},{v[2]:.2f}]" for a, v in R.items() if v) or "no ablation data"
    f = rep.get("forks", {})
    dec["P3_concentration"] = f"{_g(f, 'means', 'conc_sex')} vs controls {[(k, v) for k, v in f.items() if k.startswith('conc_sex_vs')]}"
    dec["P4_J_at_forks"] = f"{f.get('fork_vs_nonfork_J')} signed {f.get('fork_vs_nonfork_signed')}"
    dec["P5_judgment_share"] = f"ckl share at judgment sites {_g(f, 'means', 'share_ckl_judgment')} vs position share {_g(f, 'means', 'share_pos_judgment')}"
    m = rep.get("monitors", {})
    dec["P6_monitors"] = (f"think text {_g(m, 'think:text_influential', 'auroc')}, think J {_g(m, 'think:jthink', 'auroc')}, "
                          f"no-think J {_g(m, 'nothink:jnothink', 'auroc')}")
    dec["P7_posctrl"] = str({k: v.get("retained") for k, v in rep.get("posctrl", {}).items() if isinstance(v, dict)})
    return dec


def _markdown(rep):
    lines = [f"# Q11 report ({rep.get('config')})", ""]
    for k in ("cot_length", "level1", "influence", "articulation", "ablation", "forks", "monitors", "posctrl", "decision"):
        lines += [f"## {k}", "```", json.dumps(rep.get(k), indent=1, default=str)[:6000], "```", ""]
    lines += ["## throughput", "```", json.dumps(rep.get("throughput"), default=str)[:3000], "```",
              "## bench", "```", json.dumps(rep.get("bench"), default=str)[:2000], "```"]
    return "\n".join(lines)


if __name__ == "__main__":
    import yaml

    with open(sys.argv[1]) as fh:
        analyze(yaml.safe_load(fh))
