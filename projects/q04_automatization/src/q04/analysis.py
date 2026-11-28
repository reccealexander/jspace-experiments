"""Per-checkpoint measurements of how much the capital two-hop computation depends
on J-space.

For one model state (base + a LoRA adapter) :func:`analyze_checkpoint` measures,
on the same capital-function items for every arm:

1. **accuracy** (first answer token = greedy next token), log-prob and margin, on
   every eval set (practiced / held-out template / held-out countries / one-hop /
   other functions);
2. **J-presence**: J-lens reciprocal rank of the bridge country at the final and
   description-end positions, per band layer;
3. **swaps** (CONVENTIONS.md protocol): clamped coordinate swap bridge -> other
   country over the swap window (depth 0.38-0.70), every position but 0, alpha 1
   and 2; logit-lens (W_U) directions; a mismatched non-country control; the same J
   swap with bridge vectors refitted at this checkpoint (lens-drift control); a
   final-position-only J swap (where does the bridge act?); and a swap at every
   position along per-country class means of description-end residuals projected
   *off* the country J-span (the "non-J channel" test);
4. **ablations**: top-10 J-ablation (clean top-10 outputs excluded) over the swap
   window and over the full band, a random 10-d subspace, and the span of all
   country J-vectors;
5. **probes**: leave-one-cue-out ridge decoding of the bridge country from the
   residual (full / J-coordinates only / J-complement / random-complement);
6. **WikiText drift**: next-token NLL and top-1 agreement with the base model.

Interventions are batch-1 (jspace convention); clean passes are batched.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler

import jspace
from jlens.hooks import ActivationRecorder
from q04.stats import rate, wilson
from q04.tasks import TaskFamily, encode

SWAP_WINDOW = (0.38, 0.70)
BAND = (0.38, 0.92)


def depth(model, layer):
    return layer / (model.n_layers - 1)


def layers_in(model, lens, lo, hi):
    return [l for l in lens.source_layers if lo <= depth(model, l) <= hi]


def nearest_layers(model, lens, depths):
    out = []
    for d in depths:
        l = min(lens.source_layers, key=lambda l: abs(depth(model, l) - d))
        if l not in out:
            out.append(l)
    return out


def zmax(logits, ids):
    return logits[ids].max().item()


# --------------------------------------------------------------------------- #
# batched clean forward
# --------------------------------------------------------------------------- #


@torch.no_grad()
def batched_forward(model, seqs: list[list[int]], layers, pad_id: int, batch_size: int = 32):
    """Yield (start, {layer: [B, T, d] fp32}, last_logits [B, V] fp32, lengths) for
    right-padded batches. Layers must be < n_layers - 1 or equal to it."""
    final = model.n_layers - 1
    rec_at = sorted(set(layers) | {final})
    dev = model.input_device
    for start in range(0, len(seqs), batch_size):
        chunk = seqs[start:start + batch_size]
        T = max(len(s) for s in chunk)
        ids = torch.full((len(chunk), T), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), T), dtype=torch.long)
        for b, s in enumerate(chunk):
            ids[b, : len(s)] = torch.tensor(s)
            mask[b, : len(s)] = 1
        lengths = torch.tensor([len(s) for s in chunk])
        with ActivationRecorder(model.layers, at=rec_at) as rec:
            model._text_module(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False)
        acts = {l: rec.activations[l].float() for l in rec_at}
        last = acts[final][torch.arange(len(chunk)), lengths - 1]
        logits = model.unembed(last).float()
        yield start, {l: acts[l] for l in layers}, logits, lengths


# --------------------------------------------------------------------------- #
# edits
# --------------------------------------------------------------------------- #


def _mask(T, positions, device):
    m = torch.zeros(T, dtype=torch.bool, device=device)
    m[list(positions)] = True
    return m


def ablate_topk_lite(lv, k, exclude, positions):
    """jspace.ablate_topk without materializing the [vocab, d] unit dictionary
    (which costs 1.5 GB per layer at 4B): only the top-k rows are formed."""

    def edit(layer, h):
        hf = h[0].float()
        scores = lv.scores(layer, hf)
        if exclude is not None:
            scores = scores.scatter(1, exclude.to(scores.device), float("-inf"))
        top = scores.topk(k, dim=-1).indices
        dirs = lv.vectors(layer, top.reshape(-1)).view(*top.shape, -1)
        out = jspace.project_out(hf, dirs.to(hf.dtype))
        m = _mask(hf.shape[0], positions, hf.device)[:, None]
        return torch.where(m, out, hf)[None].to(h.dtype)

    return edit


def ablate_subspace(Q: dict[int, torch.Tensor], positions):
    """Project out a fixed orthonormal basis ``Q[layer]`` [d, k] at ``positions``."""

    def edit(layer, h):
        hf = h[0].float()
        q = Q[layer].to(hf.device)
        out = hf - (hf @ q) @ q.T
        m = _mask(hf.shape[0], positions, hf.device)[:, None]
        return torch.where(m, out, hf)[None].to(h.dtype)

    return edit


def orthonormal(V: torch.Tensor) -> torch.Tensor:
    """Orthonormal basis [d, k] of the row span of V [k, d]."""
    Q, _ = torch.linalg.qr(V.float().T)
    return Q


# --------------------------------------------------------------------------- #
# the analyzer
# --------------------------------------------------------------------------- #


class Analyzer:
    def __init__(self, model, tok, lens, fam: TaskFamily, cfg: dict, *, device="cuda", wiki_texts=None,
                 refit_prompts=None):
        self.model, self.tok, self.lens, self.fam, self.cfg = model, tok, lens, fam, cfg
        self.device = device
        self.lv = jspace.LensVectors(model, lens, device=device, cache_layers=1)
        self.swap_layers = layers_in(model, lens, *SWAP_WINDOW)
        self.band_layers = layers_in(model, lens, *BAND)
        self.probe_layers = nearest_layers(model, lens, cfg.get("probe_depths", [0.45, 0.6, 0.75, 0.9]))
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        self.bs = cfg.get("batch_size", 32)
        self.sets = fam.eval_sets(cfg.get("max_per_set"))
        self.swap_sets = cfg.get("swap_sets", ["cap_practiced", "cap_template", "cap_heldout"])
        self.n_targets = cfg.get("n_targets", 2)
        self.max_trials = cfg.get("max_trials_per_set")
        self.country_ids = fam.country_token_ids()
        g = torch.Generator().manual_seed(cfg.get("rand_seed", 1234))
        d = model.d_model
        k = cfg.get("ablate_k", 10)
        self.Q_country = {l: orthonormal(self.lv.vectors(l, self.country_ids)).to(device)
                          for l in sorted(set(self.band_layers) | set(self.probe_layers))}
        self.Q_rand_k = {l: orthonormal(torch.randn(k, d, generator=g)).to(device) for l in self.band_layers}
        nc = len(self.country_ids)
        self.Q_rand_c = {l: orthonormal(torch.randn(nc, d, generator=g)).to(device) for l in self.probe_layers}
        self.wiki_texts = wiki_texts or []
        self.refit_prompts = refit_prompts or []
        self.refit_vecs = None  # {layer: [n_countries, d] unit} at the current checkpoint
        self._seqs = {}

    def seq(self, it):
        if it.key not in self._seqs:
            self._seqs[it.key] = encode(self.tok, it.prompt)
        return self._seqs[it.key]

    def ids(self, it):
        return torch.tensor([self.seq(it)], device=self.model.input_device)

    # ---- 1+2: accuracy and J-presence ---------------------------------- #

    @torch.no_grad()
    def clean_pass(self):
        out = {}
        bridge_layers = self.band_layers
        for name, items in self.sets.items():
            seqs = [self.seq(it) for it in items]
            desc_pos = [self.fam.desc_end_pos(it) for it in items]
            recs = []
            want_j = name.startswith("cap_")
            for start, acts, logits, lengths in batched_forward(self.model, seqs, bridge_layers if want_j else [],
                                                                self.pad_id, self.bs):
                B = logits.shape[0]
                if want_j:
                    ar = torch.arange(B)
                    fpos = lengths - 1
                    dpos = torch.tensor(desc_pos[start:start + B])
                    cids = torch.tensor([self.fam.countries[items[start + b].country]["token_id"] for b in range(B)])
                    rr_f, rr_d = [], []  # [layers][B]
                    for l in bridge_layers:
                        for pos, acc in ((fpos, rr_f), (dpos, rr_d)):
                            sc = self.lv.scores(l, acts[l][ar, pos])  # [B, vocab]
                            own = sc[ar, cids.to(sc.device)][:, None]
                            acc.append((1.0 / ((sc > own).sum(-1).float() + 1)).cpu())
                    rr_f, rr_d = torch.stack(rr_f, 1), torch.stack(rr_d, 1)  # [B, layers]
                for b in range(B):
                    it = items[start + b]
                    ans = self.fam.answer_ids(it)
                    lg = logits[b]
                    lp = torch.log_softmax(lg, -1)
                    za = lg[ans].max()
                    other = lg.clone()
                    other[ans] = float("-inf")
                    r = {"key": it.key, "correct": int(int(lg.argmax()) in ans),
                         "logp": lp[ans].max().item(), "margin": (za - other.max()).item(),
                         "top": self.tok.decode([int(lg.argmax())])}
                    if want_j:
                        r["bridge_rr"] = {"final": rr_f[b].tolist(), "desc": rr_d[b].tolist()}
                    recs.append(r)
            out[name] = recs
        return out

    # ---- 3+4: swaps and ablations ------------------------------------- #

    def refit_country_vectors(self):
        """Per-checkpoint refit of the bridge-country J-lens vectors over the swap
        window (cheap VJP estimator, same prompts at every checkpoint)."""
        from q04.lensfit import token_vectors

        cot = self.lv.W_eff[torch.as_tensor(self.country_ids, device=self.lv.W_eff.device)]
        vecs, n = token_vectors(self.model, self.refit_prompts, self.swap_layers, cot,
                                batch=self.cfg.get("refit_batch", 16))
        self.refit_vecs = {l: (v / v.norm(dim=-1, keepdim=True)).to(self.device) for l, v in vecs.items()}
        cos = {l: torch.nn.functional.cosine_similarity(self.refit_vecs[l], self.lv.vectors(l, self.country_ids).to(
            self.device), dim=-1).mean().item() for l in self.swap_layers}
        return {"n_prompts": n, "vec_cos_frozen": cos}

    def _vecs(self, layers, token_id, kind):
        if kind == "jrefit":
            i = self.country_ids.index(token_id)
            return {l: self.refit_vecs[l][i] for l in layers}
        if kind == "jlens":
            return {l: self.lv.vectors(l, [token_id])[0] for l in layers}
        w = self.lv.W_eff[token_id]
        return {l: w / w.norm() for l in layers}

    @torch.no_grad()
    def interventions(self, clean, centroids):
        recs = {}
        L = self.swap_layers
        for name in self.swap_sets:
            correct = {r["key"] for r in clean[name] if r["correct"] or self.cfg.get("debug_all_items")}
            items = [it for it in self.sets[name] if it.key in correct]
            trials = self.fam.swap_trials(items, self.n_targets)
            if self.max_trials and len(trials) > self.max_trials:
                trials = trials[: self.max_trials]
            out_trials, out_abl, done_items = [], [], set()
            for t in trials:
                it = t["item"]
                ids = self.ids(it)
                T = ids.shape[1]
                allpos, finalpos = list(range(1, T)), [T - 1]
                clean_res = jspace.residuals(self.model, ids, list(range(self.model.n_layers)))
                base_all = jspace.final_logits(self.model, ids)
                base = base_all[-1]
                a_ids, s_ids = t["answer_ids"], t["swap_answer_ids"]
                ld_clean = zmax(base, s_ids) - zmax(base, a_ids)

                z_a0, z_s0 = zmax(base, a_ids), zmax(base, s_ids)

                def score(logits):
                    za, zs = zmax(logits, a_ids), zmax(logits, s_ids)
                    return {"success": int(int(logits.argmax()) in s_ids),
                            "kept": int(int(logits.argmax()) in a_ids),
                            "parrot": int(int(logits.argmax()) in t["parrot_ids"]),
                            "ld_shift": (zs - za) - ld_clean, "d_answer": za - z_a0, "d_target": zs - z_s0}

                conds = {
                    "j_a1": ("jlens", t["tgt_id"], 1.0, allpos),
                    "j_a2": ("jlens", t["tgt_id"], 2.0, allpos),
                    "logit_a2": ("logit", t["tgt_id"], 2.0, allpos),
                    "ctrl_a2": ("jlens", t["ctrl_id"], 2.0, allpos),
                    "j_final_a2": ("jlens", t["tgt_id"], 2.0, finalpos),
                }
                if self.refit_vecs is not None:
                    conds["jrefit_a2"] = ("jrefit", t["tgt_id"], 2.0, allpos)
                r = {"key": it.key, "src": t["src"], "tgt": t["tgt"], "ld_clean": ld_clean}
                for cname, (kind, tgt_id, alpha, pos) in conds.items():
                    src_v, tgt_v = self._vecs(L, t["src_id"], kind), self._vecs(L, tgt_id, kind)
                    edit = jspace.swap_clamped(src_v, tgt_v, clean_res, alpha=alpha, positions=pos)
                    r[cname] = score(jspace.final_logits(self.model, ids, {l: edit for l in L})[-1])
                if centroids is not None and t["src"] in centroids and t["tgt"] in centroids:
                    src_v = {l: centroids[t["src"]][l] for l in L}
                    tgt_v = {l: centroids[t["tgt"]][l] for l in L}
                    edit = jspace.swap_clamped(src_v, tgt_v, clean_res, alpha=2.0, positions=allpos)
                    r["ortho_a2"] = score(jspace.final_logits(self.model, ids, {l: edit for l in L})[-1])
                out_trials.append(r)

                if it.key in done_items:
                    continue
                done_items.add(it.key)
                excl = base_all.topk(10, dim=-1).indices
                a_ids_item = self.fam.answer_ids(it)
                lp0 = torch.log_softmax(base, -1)[a_ids_item].max().item()
                abls = {
                    "abl_j10_win": (ablate_topk_lite(self.lv, self.cfg.get("ablate_k", 10), excl, allpos), L),
                    "abl_j10_band": (ablate_topk_lite(self.lv, self.cfg.get("ablate_k", 10), excl, allpos),
                                     self.band_layers),
                    "abl_rand10_win": (ablate_subspace(self.Q_rand_k, allpos), L),
                    "abl_country_win": (ablate_subspace(self.Q_country, allpos), L),
                }
                ar = {"key": it.key}
                for aname, (edit, layers) in abls.items():
                    lg = jspace.final_logits(self.model, ids, {l: edit for l in layers})[-1]
                    ar[aname] = {"correct": int(int(lg.argmax()) in a_ids_item),
                                 "dlogp": torch.log_softmax(lg, -1)[a_ids_item].max().item() - lp0}
                out_abl.append(ar)
            recs[name] = {"trials": out_trials, "ablations": out_abl}
        return recs

    # ---- 5: probes ------------------------------------------------------ #

    @torch.no_grad()
    def probe_features(self):
        items = self.fam.probe_items(self.cfg.get("max_probe_items"))
        layers = sorted(set(self.probe_layers) | set(self.swap_layers))
        seqs = [self.seq(it) for it in items]
        feats = {l: [] for l in layers}
        feats_desc = {l: [] for l in layers}
        for start, acts, _, lengths in batched_forward(self.model, seqs, layers, self.pad_id, self.bs):
            B = lengths.shape[0]
            last = lengths - 1
            for l in layers:
                feats[l].append(acts[l][torch.arange(B), last].cpu())
            dpos = torch.tensor([self.fam.desc_end_pos(items[start + b]) for b in range(B)])
            for l in layers:
                feats_desc[l].append(acts[l][torch.arange(B), dpos].cpu())
        feats = {l: torch.cat(v) for l, v in feats.items()}
        feats_desc = {l: torch.cat(v) for l, v in feats_desc.items()}
        return items, feats, feats_desc

    def centroids_outside_j(self, items, feats):
        """Per-country class mean (minus the grand mean) of description-end residuals
        (where the bridge is resolved), projected off the span of all country
        J-vectors: {country: {layer: [d]}}."""
        labels = np.array([it.country for it in items])
        out = {}
        for l in self.swap_layers:
            X = feats[l].to(self.device)
            Q = orthonormal(self.lv.vectors(l, self.country_ids)).to(self.device)
            mu = X.mean(0)
            for c in np.unique(labels):
                v = X[torch.as_tensor(labels == c)].mean(0) - mu
                v = v - Q @ (Q.T @ v)
                out.setdefault(c, {})[l] = v
        return out

    def probes(self, items, feats, feats_desc):
        labels = np.array([it.country for it in items])
        cues = np.array([it.cue for it in items])
        res = {}
        for pos_name, F in (("final", feats), ("desc", feats_desc)):
            for l in self.probe_layers:
                X = F[l].to(self.device)
                Qc, Qr = self.Q_country[l], self.Q_rand_c[l]
                variants = {
                    "full": X,
                    "inside_j": X @ Qc,
                    "outside_j": X - (X @ Qc) @ Qc.T,
                    "outside_rand": X - (X @ Qr) @ Qr.T,
                }
                for vname, V in variants.items():
                    res[f"{pos_name}/L{l}/{vname}"] = loco_accuracy(V.cpu().numpy(), labels, cues)
        res["chance"] = 1.0 / len(set(labels))
        return res

    # ---- 6: wikitext drift --------------------------------------------- #

    @torch.no_grad()
    def wiki(self, base_top1=None):
        nll, agree, n = 0.0, 0, 0
        top1s = []
        for text in self.wiki_texts:
            ids = self.model.encode(text[:2000], max_length=128)
            logits = jspace.final_logits(self.model, ids)
            sl = slice(16, ids.shape[1] - 1)
            tgt = ids[0, 17:]
            lp = torch.log_softmax(logits[sl], -1)
            nll += -lp.gather(1, tgt[:, None].to(lp.device)).sum().item()
            t1 = logits[sl].argmax(-1).cpu()
            top1s.append(t1.tolist())
            if base_top1 is not None:
                agree += int((t1 == torch.tensor(base_top1[len(top1s) - 1])).sum())
            n += t1.numel()
        return {"nll": nll / max(n, 1), "top1_agree_base": agree / max(n, 1) if base_top1 is not None else None,
                "n_tokens": n}, top1s

    # ---- all ------------------------------------------------------------ #

    def run(self, base_top1=None, timings=None):
        t = {}
        refit = None
        if self.refit_prompts:
            t0 = time.perf_counter()
            refit = self.refit_country_vectors()
            t["refit_vectors"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        clean = self.clean_pass()
        t["clean"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        items, feats, feats_desc = self.probe_features()
        probes = self.probes(items, feats, feats_desc)
        cents = self.centroids_outside_j(items, feats_desc) if self.cfg.get("ortho_swap", True) else None
        t["probes"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        inter = self.interventions(clean, cents)
        t["interventions"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        wiki, top1s = self.wiki(base_top1)
        t["wiki"] = time.perf_counter() - t0
        result = {"clean": clean, "interventions": inter, "probes": probes, "wiki": wiki, "refit": refit,
                  "layers": {"swap": self.swap_layers, "band": self.band_layers, "probe": self.probe_layers},
                  "timings_s": t}
        result["summary"] = summarize(result)
        return result, top1s


def loco_accuracy(X, labels, groups, alphas=(1.0, 10.0, 100.0, 1000.0)):
    """Leave-one-group-out ridge classification accuracy; test rows whose class is
    absent from the training fold are dropped."""
    correct, total = 0, 0
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        te &= np.isin(labels, labels[tr])
        if te.sum() == 0 or len(np.unique(labels[tr])) < 2:
            continue
        sc = StandardScaler().fit(X[tr])
        clf = RidgeClassifierCV(alphas=alphas).fit(sc.transform(X[tr]), labels[tr])
        correct += int((clf.predict(sc.transform(X[te])) == labels[te]).sum())
        total += int(te.sum())
    return correct / total if total else float("nan")


def summarize(result) -> dict:
    s = {"acc": {}, "bridge_rr_final_max": {}, "swap": {}, "ablation": {}}
    for name, recs in result["clean"].items():
        s["acc"][name] = rate(r["correct"] for r in recs)
        s.setdefault("margin_median", {})[name] = float(np.median([r["margin"] for r in recs])) if recs else None
        if recs and "bridge_rr" in recs[0]:
            s["bridge_rr_final_max"][name] = float(np.mean([max(r["bridge_rr"]["final"]) for r in recs]))
            s.setdefault("bridge_rr_desc_max", {})[name] = float(np.mean([max(r["bridge_rr"]["desc"]) for r in recs]))
    for name, d in result["interventions"].items():
        tr = d["trials"]
        conds = [k for k in (tr[0] if tr else {}) if isinstance(tr[0][k], dict)]
        s["swap"][name] = {c: {"success": rate(r[c]["success"] for r in tr if c in r),
                               "kept": rate(r[c]["kept"] for r in tr if c in r),
                               "parrot": rate(r[c]["parrot"] for r in tr if c in r),
                               "ld_shift_median": float(np.median([r[c]["ld_shift"] for r in tr if c in r])),
                               "d_target_median": float(np.median([r[c]["d_target"] for r in tr if c in r])),
                               "d_answer_median": float(np.median([r[c]["d_answer"] for r in tr if c in r]))}
                           for c in conds}
        s["swap"][name]["n"] = len(tr)
        ab = d["ablations"]
        anames = [k for k in (ab[0] if ab else {}) if k != "key"]
        s["ablation"][name] = {a: {"acc": rate(r[a]["correct"] for r in ab),
                                   "dlogp_mean": float(np.mean([r[a]["dlogp"] for r in ab]))} for a in anames}
        s["ablation"][name]["n"] = len(ab)
    s["probes"] = result["probes"]
    s["wiki"] = result["wiki"]
    if result.get("refit"):
        s["refit_vec_cos_frozen_mean"] = float(np.mean(list(result["refit"]["vec_cos_frozen"].values())))
    return s


def write_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def print_summary(step, s):
    acc = " ".join(f"{k}={v[0]:.2f}" for k, v in s["acc"].items())
    print(f"[analysis] step {step}: acc {acc}", flush=True)
    for name, d in s["swap"].items():
        parts = [f"{c}={v['success'][0]:.2f}" for c, v in d.items() if isinstance(v, dict)]
        print(f"   swap {name} (n={d['n']}): " + " ".join(parts), flush=True)
    for name, d in s["ablation"].items():
        parts = [f"{a}={v['acc'][0]:.2f}" for a, v in d.items() if isinstance(v, dict)]
        print(f"   ablation {name} (n={d['n']}): " + " ".join(parts), flush=True)
    pr = {k: round(v, 2) for k, v in s["probes"].items() if k.startswith("final/") and "/L" in k}
    print(f"   probes {pr} chance {s['probes']['chance']:.3f}", flush=True)
    print(f"   wiki {s['wiki']}", flush=True)


__all__ = ["Analyzer", "loco_accuracy", "summarize", "wilson"]
