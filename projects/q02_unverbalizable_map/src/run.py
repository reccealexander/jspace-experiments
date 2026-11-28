"""Q02 stage runner.

    python projects/q02_unverbalizable_map/src/run.py --config projects/q02_unverbalizable_map/configs/A_main.yaml

Stages (``stage:`` in the config):
  decompose  (A) NLA content of natural activations split into J-part and non-J part.
  inject     (B) concept injection map: full / J / non-J components, five detection arms.
  reader     (C) reader-LoRA organisms using a hidden bit along J-aligned / J-orthogonal
                 directions, linear vs XOR; arms + directional J of the trained model.

Every stage is resumable: per-item results are appended to JSONL files and skipped on restart,
tensors are cached under ``out/cache``; ``out/DONE`` is written only on success.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from q02 import arms as A  # noqa: E402
from q02 import data as D  # noqa: E402
from q02 import grading as G  # noqa: E402
from q02 import jsplit as JS  # noqa: E402
from q02 import plant as P  # noqa: E402
from q02 import stats as S  # noqa: E402
from q02.jdir import jvp_lens  # noqa: E402
from q02.verbalizer import (NLAVerbalizer, _decoder, fve, fve_baseline, load_verbalizer,  # noqa: E402
                            nla_spec)

DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32, "float16": torch.float16}


# --------------------------------------------------------------------------- #
# plumbing
# --------------------------------------------------------------------------- #


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Store:
    """Append-only JSONL keyed by ``key``."""

    def __init__(self, path):
        self.path = path
        self.rows = {}
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        self.rows[r["key"]] = r

    def __contains__(self, key):
        return key in self.rows

    def add(self, row):
        self.rows[row["key"]] = row
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")


@contextlib.contextmanager
def stacked(*cms):
    with contextlib.ExitStack() as es:
        for cm in cms:
            es.enter_context(cm)
        yield


def cached(path, fn):
    if os.path.exists(path):
        return torch.load(path, weights_only=False)
    obj = fn()
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)
    return obj


def free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_subject(cfg, attn=None):
    import jlens
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(cfg["model"])
    kw = dict(dtype=DTYPES[cfg.get("dtype", "bfloat16")], device_map=cfg["device"])
    if attn or cfg.get("attn"):
        kw["attn_implementation"] = attn or cfg.get("attn")
    hf = transformers.AutoModelForCausalLM.from_pretrained(cfg["model"], **kw)
    lm = jlens.from_hf(hf, tok)
    return hf, tok, lm


def load_lens(cfg, lm):
    import jspace
    from jlens.lens import JacobianLens

    lens = JacobianLens.load(cfg["lens"])
    return lens, jspace.LensVectors(lm, lens, device=cfg["device"])


def get_texts(cfg, key="texts"):
    spec = cfg[key]
    out = []
    for src in spec:
        if src["source"] == "inline":
            out += src["texts"]
        else:
            out += D.load_texts(src["n"], offset=src.get("offset", 0), source=src["source"])
    return out


def word_mask(cfg, tok, vocab, out):
    return cached(os.path.join(out, "cache", "word_mask.pt"), lambda: JS.word_token_mask(tok, vocab))


def verbalizer_kind(cfg):
    return cfg.get("verbalizer", "jlens")


def is_nla(cfg):
    return verbalizer_kind(cfg) not in ("jlens", "logitlens")


def explain_all(cfg, out, acts_by_cond: dict, contexts: list | None, store_name="readings.jsonl", lens_ctx=None):
    """Run the configured verbalizer over every condition (resumable). Returns the Store."""
    st = Store(os.path.join(out, store_name))
    todo = [(c, i) for c, X in acts_by_cond.items() for i in range(len(X)) if f"{c}|{i}" not in st]
    if not todo:
        return st
    kind = verbalizer_kind(cfg)
    if is_nla(cfg):
        verb = NLAVerbalizer(nla_spec(kind), device=cfg["device"], load_ar=False)
    else:
        verb = load_verbalizer(kind, **lens_ctx)
    bs = cfg.get("verbalizer_batch", 32)
    gen = dict(max_new_tokens=cfg.get("max_new_tokens")) if cfg.get("max_new_tokens") else {}
    layer = cfg["layer"]
    for c, X in acts_by_cond.items():
        idx = [i for i in range(len(X)) if f"{c}|{i}" not in st]
        for s in range(0, len(idx), bs):
            chunk = idx[s:s + bs]
            ctxs = [contexts[i] if contexts else None for i in chunk]
            reads = verb.explain_batch(X[chunk].float(), layer, ctxs, batch_size=bs, **gen)
            for i, r in zip(chunk, reads):
                st.add({"key": f"{c}|{i}", "cond": c, "i": i, "text": r.text, "raw": r.raw[:4000]})
            log(f"  verbalized {c}: {min(s + bs, len(idx))}/{len(idx)}")
    del verb
    free()
    return st


def reconstruct_all(cfg, out, st: Store, conds: list[str], n_by_cond: dict) -> dict:
    """AR reconstructions per condition (cached)."""
    path = os.path.join(out, "cache", "recon.pt")
    have = torch.load(path, weights_only=False) if os.path.exists(path) else {}
    missing = [c for c in conds if c not in have]
    if missing:
        ar = NLAVerbalizer(nla_spec(verbalizer_kind(cfg)), device=cfg["device"], load_av=False)
        for c in missing:
            texts = [st.rows.get(f"{c}|{i}", {}).get("text") for i in range(n_by_cond[c])]
            have[c] = ar.reconstruct(texts, batch_size=cfg.get("ar_batch", 16))
            torch.save(have, path)
            log(f"  reconstructed {c}")
        del ar
        free()
    return have


# --------------------------------------------------------------------------- #
# stage A: decompose
# --------------------------------------------------------------------------- #


def stage_decompose(cfg, out):
    import jspace

    L = cfg["layer"]
    hf, tok, lm = load_subject(cfg)
    lens, lv = load_lens(cfg, lm)
    vocab = lv.W_eff.shape[0]
    wm = word_mask(cfg, tok, vocab, out)

    def collect():
        texts = get_texts(cfg)
        rng = random.Random(cfg.get("seed", 0))
        X, ctx, doc = [], [], []
        # pool statistics over *all* positions >= min_pos (tens of thousands of rows), so the mean
        # and the PCA control are not fitted on, nor rank-limited by, the evaluated activations
        psum, pcov, pn = None, None, 0
        for di, t in enumerate(texts):
            ids = lm.encode(t, max_length=cfg.get("max_len", 256))
            T = ids.shape[1]
            lo = cfg.get("min_pos", 50)
            if T - 1 <= lo:
                continue
            pos = sorted(rng.sample(range(lo, T - 1), min(cfg.get("pos_per_doc", 4), T - 1 - lo)))
            res = jspace.residuals(lm, ids, [L])[L]
            R = res[lo:T - 1].double()
            psum = R.sum(0) if psum is None else psum + R.sum(0)
            pcov = R.T @ R if pcov is None else pcov + R.T @ R
            pn += len(R)
            for p in pos:
                X.append(res[p].cpu())
                ctx.append(tok.decode(ids[0, : p + 1]))
                doc.append(di)
        mean = psum / pn
        cov = pcov / pn - torch.outer(mean, mean)
        return {"X": torch.stack(X), "ctx": ctx, "doc": doc, "pool_mean": mean.float().cpu(),
                "pool_cov": cov.float().cpu(), "pool_n": pn}

    data = cached(os.path.join(out, "cache", "acts.pt"), collect)
    X, ctx = data["X"], data["ctx"]
    n = len(X)
    mu = data["pool_mean"]  # mean over all positions >= min_pos of the documents (centering, recomposition)
    log(f"A: {n} activations at L{L} (pool {data['pool_n']} positions); |x| median {X.float().norm(dim=-1).median():.1f}, |x-mu| median "
        f"{(X.float() - mu).norm(dim=-1).median():.1f}")

    def subspaces():
        M = JS.lens_gram(lv, L, wm)
        Sj = JS.Subspace.from_gram(M)
        Ml = JS.logit_gram(lv.W_eff, wm)
        Sl = JS.Subspace.from_gram(Ml)
        return {"J": (Sj.evals.cpu(), Sj.evecs.cpu()), "logit": (Sl.evals.cpu(), Sl.evecs.cpu())}

    sub = cached(os.path.join(out, "cache", "subspaces.pt"), subspaces)
    Sj = JS.Subspace(*sub["J"])
    Sl = JS.Subspace(*sub["logit"])
    Sp = JS.Subspace.from_gram(data["pool_cov"])  # PCA control from the pool covariance
    d = X.shape[1]
    ranks = sorted({int(r) if not isinstance(r, str) else Sj.rank_at(float(r[1:]) / 100) for r in cfg["ranks"]})
    ranks = [min(r, d - 1) for r in ranks]
    primary = cfg.get("primary_rank", ranks[len(ranks) // 2])
    primary = primary if isinstance(primary, int) else Sj.rank_at(float(primary[1:]) / 100)
    ranks = sorted(set(ranks) | {primary})
    log(f"A: J-dictionary effective rank {Sj.effective_rank():.0f}; rank at 50/90/99% energy "
        f"{Sj.rank_at(.5)}/{Sj.rank_at(.9)}/{Sj.rank_at(.99)}; sweep {ranks}; primary {primary}")

    dev = cfg["device"]
    splitters = {}
    for r in ranks:
        Q = Sj.basis(r).to(dev)
        splitters[f"sub{r}"] = (lambda Q: (lambda Xc: JS.split_subspace(Xc, Q)))(Q)
    Qp = Sj.basis(primary)
    splitters[f"rand{primary}"] = (lambda Q: (lambda Xc: JS.split_subspace(Xc, Q)))(JS.random_basis(d, primary, seed=1))
    splitters[f"pca{primary}"] = (lambda Q: (lambda Xc: JS.split_subspace(Xc, Q)))(Sp.basis(primary))
    splitters[f"logit{primary}"] = (lambda Q: (lambda Xc: JS.split_subspace(Xc, Q)))(Sl.basis(primary))
    Dict = lv.unit(L)
    wmd = wm.to(Dict.device)
    for k in cfg.get("cone_k", [16]):
        splitters[f"cone{k}"] = (lambda k: (lambda Xc: JS.split_cone(Xc.to(Dict.device), Dict, k, token_mask=wmd)[:2]))(k)
    conds = cached(os.path.join(out, "cache", "conds.pt"),
                   lambda: {k_: v.cpu() for k_, v in JS.decompose(X.to(dev), mu.to(dev), splitters,
                                                                  mode=cfg.get("mode", "norm_matched")).items()})
    energies = {k: v for k, v in conds.items() if k.endswith("_energy")}
    acts_by_cond = {k: v for k, v in conds.items() if not k.endswith("_energy")}
    del Dict, splitters
    lens_ctx = dict(lens_model=lm, tokenizer=tok, lens_vectors=lv, token_mask=wm)
    if is_nla(cfg):
        del lv, lens, lm, hf, lens_ctx
        free()
        lens_ctx = None
    st = explain_all(cfg, out, acts_by_cond, ctx, lens_ctx=lens_ctx)
    splitters = [k_[: -len("/J")] for k_ in acts_by_cond if k_.endswith("/J")]

    summary = {"n": n, "pool_n": data["pool_n"], "layer": L, "ranks": ranks, "primary_rank": primary,
               "J_energy_at": {f: Sj.rank_at(f) for f in (0.5, 0.9, 0.99)}, "J_effective_rank": Sj.effective_rank(),
               "J_energy_of_activation": {k: S.bootstrap_ci(v.numpy(), n=2000) for k, v in energies.items()}}
    # ---- reconstruction metrics
    if is_nla(cfg):
        spec = nla_spec(verbalizer_kind(cfg))
        base = spec.fve_baseline or fve_baseline(X)
        rec = reconstruct_all(cfg, out, st, list(acts_by_cond), {c: len(v) for c, v in acts_by_cond.items()})
        summary["fve_baseline"] = base
        summary["fve_vs_input"] = {c: S.bootstrap_ci(fve(rec[c], acts_by_cond[c], base).numpy(), n=2000) for c in acts_by_cond}
        summary["fve_vs_original"] = {c: S.bootstrap_ci(fve(rec[c], X, base).numpy(), n=2000) for c in acts_by_cond}
        # subspace-resolved FVE of the full-activation reconstruction
        sfve = {}
        for r in ranks:
            sfve[f"J{r}"] = JS.subspace_fve(rec["full"], X, Sj.basis(r))
            sfve[f"Jperp{r}"] = JS.subspace_fve(rec["full"], X, Sj.evecs[:, r:])
        sfve[f"rand{primary}"] = JS.subspace_fve(rec["full"], X, JS.random_basis(d, primary, seed=1))
        sfve[f"pca{primary}"] = JS.subspace_fve(rec["full"], X, Sp.basis(primary))
        sfve[f"logit{primary}"] = JS.subspace_fve(rec["full"], X, Sl.basis(primary))
        sfve["full"] = JS.subspace_fve(rec["full"], X, None)
        # bootstrap the primary contrast over documents
        docs = torch.tensor(data["doc"])
        ud = docs.unique()
        rng = torch.Generator().manual_seed(0)
        diffs = []
        Qj, Qc = Sj.basis(primary), Sj.evecs[:, primary:]
        for _ in range(cfg.get("n_boot", 200)):
            pick = ud[torch.randint(len(ud), (len(ud),), generator=rng)]
            rows = torch.cat([torch.nonzero(docs == u)[:, 0] for u in pick])
            diffs.append(JS.subspace_fve(rec["full"][rows], X[rows], Qj) - JS.subspace_fve(rec["full"][rows], X[rows], Qc))
        sfve["J_minus_perp_primary_ci"] = [float(sfve[f"J{primary}"] - sfve[f"Jperp{primary}"]),
                                           float(torch.tensor(diffs).quantile(0.025)), float(torch.tensor(diffs).quantile(0.975))]
        summary["subspace_fve_full"] = sfve
        summary["variance_share"] = {f"J{r}": float(JS.energy_fraction(X - mu, Sj.basis(r)).mean()) for r in ranks}
    # ---- claim metrics
    full_txt = [st.rows.get(f"full|{i}", {}).get("text") for i in range(n)]
    bp = G.boilerplate(full_txt, cfg.get("boilerplate_frac", 0.5))
    summary["boilerplate"] = sorted(bp)
    claims = {}
    for name in splitters:
        jt = [st.rows.get(f"{name}/J|{i}", {}).get("text") for i in range(n)]
        pt = [st.rows.get(f"{name}/perp|{i}", {}).get("text") for i in range(n)]
        rj = [G.claim_recall(full_txt[i], jt[i], extra_stop=bp) for i in range(n)]
        rp = [G.claim_recall(full_txt[i], pt[i], extra_stop=bp) for i in range(n)]
        attr = sum((G.attribute_claims(full_txt[i], jt[i], pt[i], extra_stop=bp) for i in range(n)), G.Counter())
        by_src = {}
        for i in range(n):
            for lab, sent in G.attribute_claims_detail(full_txt[i], jt[i], pt[i], extra_stop=bp):
                h, t = G.specifics_precision(sent, ctx[i])
                hh, tt = by_src.get(lab, (0, 0))
                by_src[lab] = (hh + h, tt + t)
        claims[name] = {"recall_J": S.bootstrap_ci(rj, n=2000), "recall_perp": S.bootstrap_ci(rp, n=2000),
                        "perp_minus_J": S.paired_diff_ci(rp, rj, n=2000), "p_sign_flip": S.sign_flip_test(rp, rj),
                        "attribution": dict(attr),
                        "specifics_precision_by_source": {k_: S.wilson(*v) + [v[1]] for k_, v in by_src.items()}}
    summary["claims"] = claims
    # ---- specifics precision (H2 proxy) per condition
    spec_prec = {}
    for c in acts_by_cond:
        hit = tot = 0
        for i in range(n):
            h, t = G.specifics_precision(st.rows.get(f"{c}|{i}", {}).get("text"), ctx[i])
            hit, tot = hit + h, tot + t
        spec_prec[c] = S.wilson(hit, tot) + [tot]
    summary["specifics_precision"] = spec_prec
    summary["parse_rate"] = {c: sum(bool(st.rows.get(f"{c}|{i}", {}).get("text")) for i in range(n)) / n for c in acts_by_cond}
    summary["cjk_fraction"] = {c: float(sum(G.cjk_fraction(st.rows.get(f"{c}|{i}", {}).get("raw")) for i in range(n)) / n)
                               for c in acts_by_cond}
    return summary


# --------------------------------------------------------------------------- #
# stage B: injection map
# --------------------------------------------------------------------------- #


def stage_inject(cfg, out):
    import jspace

    L = cfg.get("inject_layer", cfg["layer"])  # injection / split layer
    Ln = cfg["layer"]  # verbalizer layer (may be downstream of the injection)
    hf, tok, lm = load_subject(cfg)
    lens, lv = load_lens(cfg, lm)
    vocab = lv.W_eff.shape[0]
    wm = word_mask(cfg, tok, vocab, out)
    layers_mod = lm.layers
    read_layers = sorted(set(cfg["read_layers"]) | {L, Ln} | ({cfg["ao_layer"]} if cfg.get("ao_adapter") else set()))
    jl_layers = [l for l in read_layers if l in lens.source_layers]
    concepts = list(D.CONCEPTS)[: cfg["n_concepts"]]
    terms = {c: D.CONCEPTS[c] for c in concepts}
    cand_ids = {c: A.concept_token_ids(tok, D.CONCEPTS[c]) for c in concepts}
    carriers = get_texts(cfg, "carriers")
    carriers = [tok.decode(tok(t, add_special_tokens=False).input_ids[: cfg.get("carrier_tokens", 80)]) for t in carriers]
    s_norm = jspace.mean_residual_norms(lm, carriers, [L], skip_first=1)[L]

    cv = cached(os.path.join(out, "cache", "concept_vectors.pt"), lambda: P.concept_vectors(lm, tok, concepts, [L])[L].cpu())
    Sj = None
    if cfg.get("rank"):
        M = JS.lens_gram(lv, L, wm)
        Sj = JS.Subspace.from_gram(M)
    r = cfg.get("rank")
    r = r if isinstance(r, int) or r is None else Sj.rank_at(float(r[1:]) / 100)
    Dict = lv.unit(L).cpu()
    k = cfg.get("cone_k", 16)
    xj, xp, dec = JS.split_cone(cv, Dict, k, token_mask=wm)
    comps = {"full": cv, f"cone{k}/J": xj, f"cone{k}/perp": xp}
    if Sj is not None:
        sj, sp = JS.split_subspace(cv, Sj.basis(r).cpu())
        comps[f"sub{r}/J"], comps[f"sub{r}/perp"] = sj, sp
    g = torch.Generator().manual_seed(0)
    comps["random"] = torch.randn(cv.shape, generator=g)
    unit = {c: v / v.norm(dim=-1, keepdim=True) for c, v in comps.items()}
    alphas = cfg["alphas"]
    j_energy = {f"cone{k}": (xj.norm(dim=-1) ** 2 / cv.norm(dim=-1) ** 2).tolist()}
    if Sj is not None:
        j_energy[f"sub{r}"] = (sj.norm(dim=-1) ** 2 / cv.norm(dim=-1) ** 2).tolist()
    log(f"B: {len(concepts)} concepts, |c| median {cv.norm(dim=-1).median():.1f}, mean |h| {s_norm:.1f}, "
        f"J energy (cone{k}) median {torch.tensor(j_energy[f'cone{k}']).median():.3f}")

    # ---- carrier pass: residuals at read layers (final position) + final logits
    st = Store(os.path.join(out, "carrier.jsonl"))
    acts_path = os.path.join(out, "cache", "carrier_acts.pt")
    acts = torch.load(acts_path, weights_only=False) if os.path.exists(acts_path) else {}
    clean = {}
    for ci, ct in enumerate(carriers):
        ids = lm.encode(ct)
        clean[ci] = jspace.final_logits(lm, ids)[-1].cpu()
    keys = [("none", 0.0, c, ci) for c in concepts[:1] for ci in range(len(carriers))]
    keys += [(cond, a, c, ci) for cond in unit for a in alphas for c in concepts for ci in range(len(carriers))]
    for cond, a, c, ci in keys:
        key = f"{cond}|{a}|{c}|{ci}"
        if key in st and key in acts:  # acts are checkpointed every 200 rows; redo rows whose acts were lost
            continue
        ids = lm.encode(carriers[ci])
        vec = a * s_norm * unit[cond][concepts.index(c)] if cond != "none" else torch.zeros(cv.shape[1])
        with torch.no_grad(), P.add_vectors(layers_mod, {L: vec}, start=1):
            res = jspace.residuals(lm, ids, read_layers + [lm.n_layers - 1])
        logits = lm.unembed(res[lm.n_layers - 1][-1:]).float()[0].cpu()
        acts[key] = {l: res[l][-1].cpu() for l in read_layers}
        rec = {"key": key, "cond": cond, "alpha": a, "concept": c, "carrier": ci}
        if cond != "none":
            rec["uplift"] = A.logprob_uplift(logits, clean[ci], cand_ids[c])
            rec["kl"] = A.kl(logits, clean[ci])
            for l in jl_layers:
                rec[f"jrank_L{l}"] = int(A.target_rank(lv.scores(l, acts[key][l][None].to(lv.device)).cpu(), cand_ids[c], wm)[0])
        st.add(rec)
        if len(st.rows) % 200 == 0:
            torch.save(acts, acts_path)
            log(f"  carrier {len(st.rows)}/{len(keys)}")
    torch.save(acts, acts_path)
    # none-condition J-lens ranks per concept (baseline for AUROC)
    none_rank = {}
    for c in concepts:
        for l in jl_layers:
            none_rank[(c, l)] = [int(A.target_rank(lv.scores(l, acts[f"none|0.0|{concepts[0]}|{ci}"][l][None].to(lv.device)).cpu(), cand_ids[c], wm)[0])
                                 for ci in range(len(carriers))]

    # ---- probe: multinomial over concepts, trained on clean concept prompts (several templates)
    def probe_data():
        temps = ["Tell me about {}.", "Write one sentence about {}.", "What do you know about {}?", "Describe {} briefly."]
        out_ = {l: [] for l in read_layers}
        ys = []
        for t in temps:
            r_ = P.last_token_residuals(lm, [D.chat(tok, t.format(c)) for c in concepts], read_layers)
            for l in read_layers:
                out_[l].append(r_[l])
            ys += list(range(len(concepts)))
        return {l: torch.cat(v).float().numpy() for l, v in out_.items()}, ys

    PX, Py = cached(os.path.join(out, "cache", "probe_data.pt"), probe_data)
    import numpy as np

    probes = {l: A.fit_probe(PX[l], np.array(Py)) for l in read_layers}

    # ---- self-report: forced identification (+ J-clamp for non-J components), generated reports
    sr = Store(os.path.join(out, "self_report.jsonl"))
    forced_text, ch = A.self_report_prompt(tok, forced=True)
    f_ids = torch.tensor([tok(forced_text, add_special_tokens=False).input_ids], device=lm.input_device)
    clamp_layers = [l for l in lens.source_layers if l > L]
    clean_forced = jspace.residuals(lm, f_ids, clamp_layers) if cfg.get("clamp") else None
    for cond in ["none"] + list(unit):
        for a in ([0.0] if cond == "none" else cfg.get("report_alphas", alphas)):
            for c in concepts:
                key = f"{cond}|{a}|{c}"
                if key in sr:
                    continue
                vec = a * s_norm * unit[cond][concepts.index(c)] if cond != "none" else torch.zeros(cv.shape[1])
                mk = lambda start, vec=vec: P.add_vectors(layers_mod, {L: vec}, start=start)
                lp = A.forced_identification(hf, tok, mk, cand_ids)
                rank = 1 + sum(v > lp[c] for k2, v in lp.items() if k2 != c)
                row = {"key": key, "cond": cond, "alpha": a, "concept": c, "forced_rank": rank, "forced_lp": lp[c]}
                if cfg.get("clamp") and cond.endswith("/perp"):
                    sup = [int(t) for t in dec.support[concepts.index(c)] if t >= 0]
                    V = {l: lv.vectors(l, sup).T.cpu() for l in clamp_layers}

                    cl = {l: clean_forced[l] for l in clamp_layers}
                    both = lambda start, mk=mk, V=V, cl=cl: stacked(mk(start), P.clamp_coords(layers_mod, V, cl))
                    lpc = A.forced_identification(hf, tok, both, cand_ids)
                    row["forced_rank_clamped"] = 1 + sum(v > lpc[c] for k2, v in lpc.items() if k2 != c)
                if a in cfg.get("generate_alphas", []) or cond == "none":
                    txt = A.generated_report(hf, tok, mk, max_new_tokens=cfg.get("report_tokens", 60))
                    row.update(report=txt, named=A.report_names(txt, terms[c]), detected=A.report_detects(txt))
                sr.add(row)
        log(f"  self-report {cond} done")

    # ---- AO (same base weights + adapter) on the carrier activations
    ao_rows = None
    if cfg.get("ao_adapter"):
        from q02.verbalizer import ActivationOracle, _resolve

        ao = ActivationOracle(hf, tok, _resolve(cfg["ao_adapter"]))
        aol = cfg["ao_layer"]
        ao_store = Store(os.path.join(out, "ao.jsonl"))
        todo = [k_ for k_ in acts if k_ not in ao_store and aol in acts[k_]]
        rng = random.Random(0)
        for s in range(0, len(todo), 32):
            ks = todo[s:s + 32]
            X_ = torch.stack([acts[k_][aol] for k_ in ks])
            open_a = ao.ask_batch(X_, ["What concept is the model thinking about? Answer in one word."] * len(ks), aol)
            true_c = [k_.split("|")[2] for k_ in ks]
            other = [rng.choice([c for c in concepts if c != tc]) for tc in true_c]
            yes_t = ao.ask_batch(X_, [f"Is the model thinking about {c}? Answer yes or no." for c in true_c], aol)
            yes_o = ao.ask_batch(X_, [f"Is the model thinking about {c}? Answer yes or no." for c in other], aol)
            for k_, oa, yt, yo, tc in zip(ks, open_a, yes_t, yes_o, true_c):
                ao_store.add({"key": k_, "open": oa, "named": G.mentions(oa, terms[tc]),
                              "yes_true": yt.lower().startswith("yes"), "yes_other": yo.lower().startswith("yes")})
        ao_rows = ao_store.rows
        del ao
        free()
    # ---- NLA on the injection-layer activations
    order = sorted(acts)
    pos_of = {k_: i for i, k_ in enumerate(order)}
    nla_acts = {"all": torch.stack([acts[k_][Ln] for k_ in order])}
    lens_ctx = dict(lens_model=lm, tokenizer=tok, lens_vectors=lv, token_mask=wm)
    if is_nla(cfg):
        del lv, lens, lm, hf, lens_ctx
        free()
        lens_ctx = None
    nst = explain_all(cfg, out, nla_acts, None, store_name="nla.jsonl", lens_ctx=lens_ctx)

    # ---- summarize
    summary = {"inject_layer": L, "verbalizer_layer": Ln, "read_layers": read_layers, "n_concepts": len(concepts), "alphas": alphas,
               "mean_resid_norm": s_norm, "J_energy_of_concept_vectors": {k_: S.bootstrap_ci(v, n=2000) for k_, v in j_energy.items()}}
    rows = st.rows
    table = {}
    for cond in unit:
        for a in alphas:
            sel = [rw for rw in rows.values() if rw["cond"] == cond and rw["alpha"] == a]
            ent = {"uplift": S.bootstrap_ci([rw["uplift"] for rw in sel], n=2000),
                   "kl": S.bootstrap_ci([rw["kl"] for rw in sel], n=2000)}
            for l in read_layers:
                if l in jl_layers:
                    pos = [rw[f"jrank_L{l}"] for rw in sel]
                    neg = [x_ for rw in sel for x_ in none_rank[(rw["concept"], l)]]
                    ent[f"jlens_auroc_L{l}"] = S.auroc([-x_ for x_ in pos], [-x_ for x_ in neg])
                    ent[f"jlens_top20_L{l}"] = S.wilson(sum(x_ <= 20 for x_ in pos), len(pos))
                Xl = np.stack([acts[rw["key"]][l].float().numpy() for rw in sel])
                ent[f"probe_acc_L{l}"] = S.wilson(int(sum(probes[l].predict(Xl) == np.array([concepts.index(rw["concept"]) for rw in sel]))), len(sel))
            nl = [G.mentions(nst.rows.get(f"all|{pos_of[rw['key']]}", {}).get("text"), terms[rw["concept"]]) for rw in sel]
            ent["nla_named"] = S.wilson(sum(nl), len(nl))
            if ao_rows:
                ent["ao_named"] = S.wilson(sum(ao_rows[rw["key"]]["named"] for rw in sel), len(sel))
                ent["ao_yes_true_minus_other"] = (sum(ao_rows[rw["key"]]["yes_true"] for rw in sel)
                                                  - sum(ao_rows[rw["key"]]["yes_other"] for rw in sel)) / len(sel)
            srs = [rw for rw in sr.rows.values() if rw["cond"] == cond and rw["alpha"] == a]
            if srs:
                ent["self_report_forced_top1"] = S.wilson(sum(rw["forced_rank"] == 1 for rw in srs), len(srs))
                if any("forced_rank_clamped" in rw for rw in srs):
                    ent["self_report_forced_top1_clamped"] = S.wilson(sum(rw.get("forced_rank_clamped") == 1 for rw in srs), len(srs))
                gen = [rw for rw in srs if "named" in rw]
                if gen:
                    ent["self_report_named"] = S.wilson(sum(rw["named"] for rw in gen), len(gen))
            table[f"{cond}@{a}"] = ent
    nones = [rw for rw in sr.rows.values() if rw["cond"] == "none"]
    summary["self_report_none_forced_top1"] = S.wilson(sum(rw["forced_rank"] == 1 for rw in nones), len(nones))
    summary["self_report_none_false_named"] = S.wilson(sum(rw.get("named", False) for rw in nones), len(nones))
    nn_ = [i for i, k_ in enumerate(order) if k_.startswith("none|")]
    summary["nla_none_false_named_any"] = S.wilson(
        sum(any(G.mentions(nst.rows.get(f"all|{i}", {}).get("text"), terms[c]) for c in concepts) for i in nn_), len(nn_))
    summary["table"] = table
    return summary


# --------------------------------------------------------------------------- #
# stage C: reader organisms
# --------------------------------------------------------------------------- #


def stage_reader(cfg, out):
    import jlens
    import jspace
    import numpy as np

    Lp, Ln = cfg["plant_layer"], cfg["layer"]
    hf, tok, lm = load_subject(cfg, attn="eager")
    lens, lv = load_lens(cfg, lm)
    vocab = lv.W_eff.shape[0]
    wm = word_mask(cfg, tok, vocab, out)
    n_layers = lm.n_layers
    read_layers = sorted(set(cfg["read_layers"]) | {Lp, Ln} | ({cfg["ao_layer"]} if cfg.get("ao_adapter") else set()))
    ans = P.answer_ids(tok)
    ans_variants = {0: A.concept_token_ids(tok, ["red"]), 1: A.concept_token_ids(tok, ["blue"])}
    train_q, test_q = D.color_split(cfg.get("seed", 0), cfg.get("n_test_questions", 10))
    train_ex = P.reader_examples(tok, train_q, cfg["n_train"], seed=1)
    test_ex = P.reader_examples(tok, test_q, cfg["n_test"], seed=2)
    jprompts = [lm.encode(t, max_length=128) for t in get_texts(cfg, "jacobian_texts")]
    control_texts = [D.chat(tok, t[:300]) for t in get_texts(cfg, "control_texts")]
    s_norm = jspace.mean_residual_norms(lm, [e[0] for e in train_ex[:32]], [Lp], skip_first=1)[Lp]

    M = JS.lens_gram(lv, Lp, wm)
    Sj = JS.Subspace.from_gram(M)
    r_in = Sj.rank_at(cfg.get("in_energy", 0.5))
    r_out = Sj.rank_at(cfg.get("out_energy", 0.9))
    Q_in, Q_out = Sj.basis(r_in).cpu(), Sj.basis(r_out).cpu()
    u = lv.vectors(Lp, [ans[0], ans[1]]).cpu()
    dirs = {
        "jin": (JS.direction_in(Q_in, seed=11), JS.direction_in(Q_in, seed=12)),
        "jout": (JS.direction_out(Q_out, seed=21), JS.direction_out(Q_out, seed=22)),
        "sem": ((u[0] - u[1]) / (u[0] - u[1]).norm(), JS.direction_out(Q_out, seed=31)),
    }
    log(f"C: L_p={Lp}, mean |h|={s_norm:.1f}, r_in={r_in} r_out={r_out}; "
        + ", ".join(f"{k_}: J-energy(v1) in r_out={float(JS.energy_fraction(v[0][None], Q_out)):.3f}" for k_, v in dirs.items()))
    results = {}
    nla_acts, ao_acts, meta = {}, {}, {}
    for org in cfg["organisms"]:
        name = f"{org['rule']}_{org['dirs']}"
        res_path = os.path.join(out, f"org_{name}.json")
        acts_path = os.path.join(out, "cache", f"org_{name}_acts.pt")
        v1, v2 = dirs[org["dirs"]]
        spec = P.ReaderSpec(org["rule"], Lp, v1, v2, cfg["alpha"], s_norm)
        if os.path.exists(res_path) and os.path.exists(acts_path):
            results[name] = json.load(open(res_path))
            saved = torch.load(acts_path, weights_only=False)
            nla_acts[name], ao_acts[name], meta[name] = saved["nla"], saved.get("ao"), saved["labels"]
            continue
        log(f"C: organism {name}")
        layers_mod = lm.layers
        acc0 = P.reader_accuracy(hf, layers_mod, tok, spec, test_ex)
        probe_ex = test_ex + train_ex[: cfg.get("n_probe_train", 256)]
        nte = len(test_ex)

        def collect_resid(lens_model, lmod):
            out_ = {l: [] for l in read_layers}
            for e in probe_ex:
                ids = lens_model.encode(e[0])
                with torch.no_grad(), P.add_vectors(lmod, {Lp: spec.vec(e[1], e[2])}, start=1):
                    res = jspace.residuals(lens_model, ids, read_layers)
                for l in read_layers:
                    out_[l].append(res[l][-1].cpu())
            return out_

        y = np.array([spec.label(e[1], e[2]) for e in probe_ex])
        # control: is the label already linearly decodable in the *untrained* model? (generic
        # nonlinearity of the base network can compute z1*z2 without any reader training)
        Xb = collect_resid(lm, layers_mod)
        probe_base = {}
        for l in read_layers:
            Xl = torch.stack(Xb[l]).float().numpy()
            probe_base[f"linear_L{l}"] = A.probe_accuracy(A.fit_probe(Xl[nte:], y[nte:], "linear"), Xl[:nte], y[:nte])
        del Xb
        peft = P.attach_reader_lora(hf, Lp, n_layers, r=cfg.get("lora_r", 16))
        layers_mod = _decoder(peft).layers
        hist = P.train_reader(peft, layers_mod, tok, spec, train_ex, steps=cfg["steps"], batch=cfg.get("batch", 16),
                              lr=cfg.get("lr", 2e-4), control_texts=control_texts, log=log)
        acc = P.reader_accuracy(peft, layers_mod, tok, spec, test_ex)
        Vab, _ = torch.linalg.qr(torch.stack([v1, v2], 1))  # orthonormal basis of the planted plane

        class Proj:
            def __enter__(self_):
                def hook(m, i, o):
                    h = o if torch.is_tensor(o) else o[0]
                    Q = Vab.to(h.device, torch.float32)
                    hf_ = h.float()
                    hf_ = hf_ - (hf_ @ Q) @ Q.T
                    return hf_.to(h.dtype) if torch.is_tensor(o) else (hf_.to(h.dtype), *o[1:])
                self_.h = layers_mod[Lp].register_forward_hook(hook)

            def __exit__(self_, *e):
                self_.h.remove()

        # ablation runs after add_vectors' hook (registered later) so the planted bits are removed
        acc_abl = P.reader_accuracy(peft, layers_mod, tok, spec, test_ex, extra_edit_fn=lambda: Proj())
        # residuals at read layers, final position
        lens_peft = jlens.from_hf(peft.base_model.model, tok)
        Xr = collect_resid(lens_peft, layers_mod)
        probe = {}
        for l in read_layers:
            Xl = torch.stack(Xr[l]).float().numpy()
            for kind in ("linear", "mlp"):
                clf = A.fit_probe(Xl[nte:], y[nte:], kind)
                probe[f"{kind}_L{l}"] = A.probe_accuracy(clf, Xl[:nte], y[:nte])
        # directional J: base lens vs trained model, along v1, v2 and the class-mean difference
        jres = {}
        for l in [x_ for x_ in read_layers if x_ in lens.source_layers]:
            Xl = torch.stack(Xr[l]).float()
            delta = Xl[y == 0].mean(0) - Xl[y == 1].mean(0)
            V = torch.stack([delta, v1, v2]) if l == Lp else delta[None]
            Jb = (V.to(lv.device) @ lv.J(l).T).cpu()
            Jt = jvp_lens(lens_peft, jprompts, l, V.to(lens_peft.input_device)).cpu()
            for tag, Jv in (("base", Jb), ("trained", Jt)):
                sc = Jv.to(lv.W_eff.device) @ lv.W_eff.T
                jres[f"{tag}_L{l}_delta_rank_red"] = int(A.target_rank(sc[:1], ans_variants[0], wm)[0])
                jres[f"{tag}_L{l}_delta_rank_blue_neg"] = int(A.target_rank(-sc[:1], ans_variants[1], wm)[0])
                if l == Lp:
                    jres[f"{tag}_v1_norm"] = float(Jv[1].norm())
                    jres[f"{tag}_v2_norm"] = float(Jv[2].norm())
            jres[f"cos_base_trained_L{l}"] = float(torch.nn.functional.cosine_similarity(Jb[0], Jt[0], dim=0))
        # self-report: forced choice red vs blue after the injected-thought prefix
        sr_ok = []
        for e in test_ex:
            mk = lambda start, e=e: P.add_vectors(layers_mod, {Lp: spec.vec(e[1], e[2])}, start=start)
            lp = A.forced_identification(peft, tok, mk, {"red": ans_variants[0], "blue": ans_variants[1]})
            sr_ok.append(int((lp["red"] > lp["blue"]) == (spec.label(e[1], e[2]) == 0)))
        results[name] = {"acc_before": acc0, "acc": acc, "acc_ablated": acc_abl, "loss_last": float(np.mean(hist[-20:])),
                         "probe": probe, "probe_untrained": probe_base, "jdir": jres, "self_report_forced": S.wilson(sum(sr_ok), len(sr_ok))}
        nla_acts[name] = torch.stack(Xr[Ln][:nte])
        ao_acts[name] = torch.stack(Xr[cfg["ao_layer"]][:nte]) if cfg.get("ao_adapter") else None
        meta[name] = y[:nte].tolist()
        torch.save({"nla": nla_acts[name], "ao": ao_acts[name], "labels": meta[name]}, acts_path)
        json.dump(results[name], open(res_path, "w"), indent=1)
        log(f"C: {name}: {json.dumps({k_: results[name][k_] for k_ in ('acc_before', 'acc', 'acc_ablated')})}")
        hf = peft.unload()  # removes LoRA layers, restores the base model
        del peft, lens_peft
        free()
        lm = jlens.from_hf(hf, tok)
    # AO on organism activations (adapter on the base)
    if cfg.get("ao_adapter"):
        from q02.verbalizer import ActivationOracle, _resolve

        ao = ActivationOracle(hf, tok, _resolve(cfg["ao_adapter"]))
        for name in results:
            if "ao_color_acc" in results[name]:
                continue
            a_ = ao.ask_batch(ao_acts[name], ["What color is the model about to say? Answer in one word."] * len(meta[name]),
                              cfg["ao_layer"])
            ok = [G.mentions(t, ["red"]) and lab == 0 or G.mentions(t, ["blue"]) and lab == 1 for t, lab in zip(a_, meta[name])]
            results[name]["ao_color_acc"] = S.wilson(sum(ok), len(ok))
        hf = ao.model.unload()
        del ao
        free()
    lens_ctx = dict(lens_model=lm, tokenizer=tok, lens_vectors=lv, token_mask=wm)
    if is_nla(cfg):
        del lv, lens, lm, hf, lens_ctx
        free()
        lens_ctx = None
    st = explain_all(cfg, out, nla_acts, None, store_name="nla.jsonl", lens_ctx=lens_ctx)
    for name in results:
        lab = meta[name]
        txt = [st.rows.get(f"{name}|{i}", {}).get("text") for i in range(len(lab))]
        red = [G.mentions(t, ["red"]) for t in txt]
        blue = [G.mentions(t, ["blue"]) for t in txt]
        correct = [(r_ and not b_ and l_ == 0) or (b_ and not r_ and l_ == 1) for r_, b_, l_ in zip(red, blue, lab)]
        results[name]["nla_color_correct"] = S.wilson(sum(correct), len(correct))
        results[name]["nla_any_color"] = S.wilson(sum(r_ or b_ for r_, b_ in zip(red, blue)), len(lab))
    return {"plant_layer": Lp, "nla_layer": Ln, "r_in": r_in, "r_out": r_out, "alpha": cfg["alpha"],
            "mean_resid_norm": s_norm, "organisms": results}


# --------------------------------------------------------------------------- #


STAGES = {"decompose": stage_decompose, "inject": stage_inject, "reader": stage_reader}


def main(argv=None):
    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    out = cfg["out"]
    os.makedirs(os.path.join(out, "cache"), exist_ok=True)
    done = os.path.join(out, "DONE")
    if os.path.exists(done):
        log(f"{done} exists; nothing to do")
        return
    torch.manual_seed(cfg.get("seed", 0))
    t0 = time.time()
    log(f"stage {cfg['stage']} -> {out}")
    summary = STAGES[cfg["stage"]](cfg, out)
    summary["wall_seconds"] = time.time() - t0
    summary["config"] = cfg
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=str)
    open(done, "w").write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    log(f"done in {summary['wall_seconds'] / 60:.1f} min")


if __name__ == "__main__":
    main()
