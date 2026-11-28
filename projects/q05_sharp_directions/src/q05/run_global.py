"""Stage B (global): prompt-averaged steering operators, the 2610.16084 replication arm, and
the sharp-removed causal test (H3).

Tasks (each resumable, each writes its own file):
  ops      For every swap-window layer (depth 0.38-0.70): the prompt-averaged Fisher/GN
           operator F_bar(l) for one vector added at every position >= 1 of n_est equal-length
           WikiText chunks (readout: last position), top-k eigenpairs + trace.
  replicate  2610.16084 on our models: sentiment CAA v at 3 depths, the steering Hessian
           H = E_x Hess_v CE(' Great') at h + v (all positions >= 1, 12 neutral prompts), its
           top-15 |lambda| eigenvectors, eps_15(v), kappa_gap, the GN/residual split of v^T H v,
           and eps_15 of J-lens / SAE / random directions under the *same* Hessian.
  swaps    Clamped J-lens swaps (CONVENTIONS.md: window 0.38-0.70, skip 1, alpha 1 and 2) on
           probe-swap two-hop and flexible-generalization trials, with the swap vectors
           replaced by sharp-removed (k = 5/15/50), sharp-only (k = 15) and energy-matched
           random-removed versions (from F_bar of each layer). Also the verbal-report task.

usage: python projects/q05_sharp_directions/src/q05/run_global.py --config <yaml> [--tasks ops,replicate,swaps]
"""

from __future__ import annotations

import argparse
import itertools
import math
import os
import random
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import jspace  # noqa: E402
from q05 import data, directions, metrics  # noqa: E402
from q05.common import Timer, atomic_json, atomic_torch, depth, load_config, load_model, nearest_layers, tolist  # noqa: E402
from q05.krylov import block_lanczos, hutchinson_trace  # noqa: E402
from q05.probe import SiteProbe, apply_op, operator  # noqa: E402


def swap_layers(model, lens, window):
    lo, hi = window
    return [l for l in lens.source_layers if lo <= depth(l, model.n_layers) <= hi]


# ----------------------------------------------------------------------------- ops
def task_ops(cfg, tok, model, lens, out_dir):
    g = cfg["global"]
    layers = swap_layers(model, lens, g["swap_window"])
    chunks = data.wiki_chunks(model, g["n_est"], g["est_len"], skip=g.get("est_skip", 3000), texts=cfg.get("_texts"))
    ids = torch.stack(chunks).to(next(model.layers.parameters()).device)
    T = ids.shape[1]
    for layer in layers:
        path = os.path.join(out_dir, f"ops_l{layer:02d}.pt")
        if os.path.exists(path):
            continue
        t = Timer()
        probe = SiteProbe(model, ids, layer, list(range(1, T)))
        out = {"layer": layer, "n_est": ids.shape[0], "T": T}
        for name in g["ops"]:
            mv = operator(probe, name, None, chunk=g["chunk"])
            eig = block_lanczos(mv, model.d_model, g["k"], block=g["block"], iters=g["iters"], which="LA",
                                seed=layer, device=probe.device)
            tr, se = hutchinson_trace(mv, model.d_model, g["hutchinson_probes"], block=g["chunk"], seed=layer + 7,
                                      device=probe.device)
            out[name] = {"values": eig.values.cpu(), "vectors": eig.vectors.float().cpu(),
                         "residuals": eig.residuals.cpu(), "trace": tr, "trace_se": se}
        out["seconds"] = t()
        atomic_torch(out, path)
        print(f"ops layer {layer}: {out['seconds']:.0f}s", flush=True)
    return layers


def load_ops(out_dir, layer):
    return torch.load(os.path.join(out_dir, f"ops_l{layer:02d}.pt"), weights_only=False)


# ----------------------------------------------------------------------------- replicate
def task_replicate(cfg, tok, model, lens, out_dir):
    path = os.path.join(out_dir, "replicate.json")
    if os.path.exists(path):
        return
    g = cfg["global"]
    dev = next(model.layers.parameters()).device
    sp = data.sentiment_pairs()
    layers = nearest_layers(lens.source_layers, model.n_layers, g["replicate_depths"])
    caa = directions.behaviour_caa(model, sp["positive"], sp["negative"], layers)
    y = jspace.first_token_ids(tok, sp["target"].strip())[0] if tok is not None else 0
    y_anti = jspace.first_token_ids(tok, sp["anti_target"].strip())[0] if tok is not None else 1
    neutral = cfg.get("_neutral") or sp["neutral"]
    ids_list = [model.encode(p, max_length=64) for p in neutral[:g["n_replicate_prompts"]]]
    lv = jspace.LensVectors(model, lens, device=dev)
    gen = torch.Generator().manual_seed(0)
    res = {"target": y, "anti_target": y_anti, "layers": {}}
    for layer in layers:
        t = Timer()
        v = caa[layer].to(dev)
        rec = {"caa_norm": v.norm().item()}
        for alpha in g["replicate_alphas"]:
            base = alpha * v
            probes = [SiteProbe(model, x, layer, list(range(1, x.shape[1])), base=base) for x in ids_list]
            mv = operator(probes, "H", [y] * len(probes), chunk=g["chunk"])
            eig = block_lanczos(mv, model.d_model, g["k_replicate"], block=g["block"], iters=g["iters"],
                                which="LM", seed=layer, device=dev)
            E = eig.vectors
            vu = directions.unit(v.double())[None]
            # GN / residual split of the directional curvature along v (2610.16084 Prop. 1)
            ray = {}
            for name in ["H", "F", "R"]:
                acc = 0.0
                for pr in probes:
                    acc = acc + (apply_op(pr, name, vu.to(pr.dtype), y)[0, 0].double() * vu[0]).sum().item()
                ray[name] = acc / len(probes)
            # other directions under the same Hessian
            others = {"caa": vu[0].float()}
            for w in ["Great", "great", "wonderful", "terrible"]:
                tid = jspace.primary_token(tok, w) if tok is not None else None
                if tid is not None:
                    others[f"jlens_{w}"] = lv.vectors(layer, [tid])[0].float()
                    others[f"logit_{w}"] = directions.unit(lv.W_eff[tid]).float()
            hs = [jspace.residuals(model, x, [layer])[layer][-1] for x in ids_list]
            for i, hh in enumerate(hs[:4]):
                sc = lv.scores(layer, hh[None])[0]
                others[f"jlens_lensactive_{i}"] = lv.vectors(layer, [int(sc.argmax())])[0].float()
            for i, r in enumerate(directions.random_iso(model.d_model, 4, gen, dev)):
                others[f"random_{i}"] = r.float()
            V = torch.stack([o.to(dev) for o in others.values()])
            k = g["k_sharp"]
            se = metrics.sharp_energy(V, E, ks=tuple(sorted({1, 5, k, 15})))
            lam = eig.values.abs()
            rec[f"alpha{alpha:g}"] = {
                "eigenvalues": tolist(eig.values), "residuals": tolist(eig.residuals),
                "kappa_gap": (lam[0] / lam[k]).item() if len(lam) > k else None,
                "eps": {n: {kk: se[kk][i].item() for kk in se} for i, n in enumerate(others)},
                "rayleigh_caa": ray, "gn_share_caa": ray["F"] / ray["H"] if ray["H"] else None,
            }
            # token-level probability shift of v_sharp vs v_clean vs v (sign check, alpha grid)
            vs = metrics.project_subspace(v[None].double(), E, k)[0]
            vc = metrics.remove_subspace(v[None].double(), E, k)[0]
            shift = {}
            for vname, vec in {"caa": v.double(), "sharp": vs, "cleaned": vc}.items():
                deltas = []
                for x in ids_list:
                    pr = SiteProbe(model, x, layer, list(range(1, x.shape[1])))
                    z = pr.logits(torch.stack([torch.zeros_like(vec), alpha * vec]).to(pr.dtype))[0]
                    pz = torch.softmax(z.double(), -1)
                    deltas.append(((pz[1, y] - pz[1, y_anti]) - (pz[0, y] - pz[0, y_anti])).item())
                shift[vname] = {"mean": sum(deltas) / len(deltas), "anti_rate": sum(d < 0 for d in deltas) / len(deltas)}
            rec[f"alpha{alpha:g}"]["prob_shift"] = shift
        rec["seconds"] = t()
        res["layers"][layer] = rec
        first = rec["alpha%g" % g["replicate_alphas"][0]]
        print(f"replicate layer {layer}: eps_k(caa)={first['eps']['caa'].get(g['k_sharp'])} "
              f"kappa_gap={first['kappa_gap']} {rec['seconds']:.0f}s", flush=True)
    atomic_json(res, path)


# ----------------------------------------------------------------------------- swaps
def build_probe_swap(tok, exp_dir):
    items = data.load_json(f"{exp_dir}/probe-swap.json")["items"]
    trials, rng = [], random.Random(0)
    for it in items:
        src, tgt = jspace.primary_token(tok, it["intermediate"]), jspace.primary_token(tok, it["swap_to"])
        others = [o for o in items if o["category"] != it["category"]]
        ctrl = None
        for o in rng.sample(others, len(others)):
            ctrl = jspace.primary_token(tok, o["swap_to"])
            if ctrl is not None and ctrl not in (src, tgt):
                break
        if None in (src, tgt, ctrl):
            continue
        trials.append({"name": it["name"], "prompt": it["prompt"], "src": it["intermediate"], "tgt": it["swap_to"],
                       "src_id": src, "tgt_id": tgt, "ctrl_id": ctrl, "answer": it["answer"],
                       "swap_answer": it["swap_answer"]})
    return trials


def build_flexible(tok, exp_dir):
    cats = data.load_json(f"{exp_dir}/flexible-generalization.json")["categories"]
    trials = []
    for ci, cat in enumerate(cats):
        other_cat = cats[(ci + 1) % len(cats)]["args"]
        for func in cat["funcs"]:
            for a, b in itertools.permutations(cat["args"], 2):
                src, tgt = jspace.primary_token(tok, a), jspace.primary_token(tok, b)
                ctrl = jspace.primary_token(tok, other_cat[cat["args"].index(b) % len(other_cat)])
                if None in (src, tgt, ctrl) or a not in func["answers"] or b not in func["answers"]:
                    continue
                trials.append({"name": f"{cat['name']}/{func['name']}/{a}->{b}", "prompt": func["template"].format(arg=a),
                               "src": a, "tgt": b, "src_id": src, "tgt_id": tgt, "ctrl_id": ctrl,
                               "answer": func["answers"][a], "swap_answer": func["answers"][b]})
    return trials


class VectorBank:
    """Per-(variant, layer, token) swap vectors, with the energy each variant removed."""

    def __init__(self, lv, ops: dict, d: int, op_name: str = "F"):
        self.lv, self.ops, self.d, self.op = lv, ops, d, op_name
        self.cache, self.removed = {}, {}

    def get(self, variant: str, layer: int, token: int) -> torch.Tensor:
        key = (variant, layer, token)
        if key in self.cache:
            return self.cache[key]
        u = self.lv.vectors(layer, [token])[0].double()
        E = self.ops[layer][self.op]["vectors"].to(u.device, torch.float64)
        if variant == "orig":
            v = u
        elif variant.startswith("rm_k"):
            v = metrics.remove_subspace(u[None], E, int(variant[4:]))[0]
        elif variant.startswith("only_k"):
            v = metrics.project_subspace(u[None], E, int(variant[6:]))[0]
        elif variant.startswith("randrm_k"):
            k = int(variant[8:])
            eps_k = metrics.sharp_energy(u[None], E, ks=(k,))[k][0].item()
            m = max(1, round(eps_k * self.d))
            gen = torch.Generator().manual_seed(hash((layer, token, k)) % (2 ** 31))
            Rm, _ = torch.linalg.qr(torch.randn(self.d, m, generator=gen, dtype=torch.float64).to(u.device))
            v = metrics.remove_subspace(u[None], Rm, m)[0]
        else:
            raise ValueError(variant)
        self.removed[key] = 1 - (v @ u).item() ** 2 / (v @ v).item() / (u @ u).item()
        self.cache[key] = v.float()
        return self.cache[key]


def hit(logits, ids):
    return int(logits.argmax().item() in ids)


def rank_of(logits, ids):
    return int((logits > logits[ids].max()).sum().item()) + 1


_CLEAN: dict = {}


def clean_residuals(model, ids):
    key = tuple(ids[0].tolist())
    if key not in _CLEAN:
        _CLEAN.clear()
        _CLEAN[key] = jspace.residuals(model, ids, list(range(model.n_layers)))
    return _CLEAN[key]


@torch.no_grad()
def run_swap(model, bank, variant, alpha, layers, ids, src, tgt, skip):
    clean = clean_residuals(model, ids)
    s = {l: bank.get(variant, l, src) for l in layers}
    t = {l: bank.get(variant, l, tgt) for l in layers}
    edit = jspace.swap_clamped(s, t, clean, alpha=alpha, positions=list(range(skip, ids.shape[1])))
    return jspace.final_logits(model, ids, {l: edit for l in layers})[-1]


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 3
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [p, c - h, c + h]


def task_swaps(cfg, tok, model, lens, out_dir, layers):
    g = cfg["global"]
    path = os.path.join(out_dir, "swaps.json")
    if os.path.exists(path):
        return
    dev = next(model.layers.parameters()).device
    lv = jspace.LensVectors(model, lens, device=dev)
    ops = {l: load_ops(out_dir, l) for l in layers}
    bank = VectorBank(lv, ops, model.d_model, g.get("swap_op", "F"))
    exp_dir = cfg.get("exp_dir", data.EXP_DIR)
    out = {"layers": layers, "variants": g["swap_variants"], "alphas": g["swap_alphas"]}
    sets = cfg.get("_trials") or {"probe_swap": build_probe_swap(tok, exp_dir), "flexible": build_flexible(tok, exp_dir)}
    for set_name, trials in sets.items():
        trials = trials[:g.get("max_trials", None)]
        recs = []
        for tr in trials:
            ids = model.encode(tr["prompt"])
            base = jspace.final_logits(model, ids)[-1]
            base_ids = jspace.first_token_ids(tok, tr["answer"])
            swap_ids = jspace.first_token_ids(tok, tr["swap_answer"])
            rec = {k: tr[k] for k in ["name", "src", "tgt", "answer", "swap_answer"]}
            rec["base_correct"] = hit(base, base_ids)
            for variant, alpha in itertools.product(g["swap_variants"], g["swap_alphas"]):
                key = f"{variant}_a{alpha:g}"
                o = run_swap(model, bank, variant, alpha, layers, ids, tr["src_id"], tr["tgt_id"], g["swap_skip"])
                oc = run_swap(model, bank, variant, alpha, layers, ids, tr["src_id"], tr["ctrl_id"], g["swap_skip"])
                rec[key] = {"success": hit(o, swap_ids), "swap_rank": rank_of(o, swap_ids),
                            "kept_answer": hit(o, base_ids), "parrot": hit(o, jspace.token_variants(tok, tr["tgt"])),
                            "ctrl_success": hit(oc, swap_ids), "ctrl_kept": hit(oc, base_ids)}
            recs.append(rec)
        ok = [r for r in recs if r["base_correct"]]
        summ = {"n": len(recs), "n_base_correct": len(ok)}
        for variant, alpha in itertools.product(g["swap_variants"], g["swap_alphas"]):
            key = f"{variant}_a{alpha:g}"
            summ[key] = {m: wilson(sum(r[key][m] for r in ok), len(ok))
                         for m in ["success", "kept_answer", "parrot", "ctrl_success", "ctrl_kept"]}
        out[set_name] = {"summary": summ, "records": recs}
        print(set_name, {k: round(v["success"][0], 3) for k, v in summ.items() if isinstance(v, dict)}, flush=True)
    out["removed_energy"] = {}
    for (variant, layer, token), e in bank.removed.items():
        out["removed_energy"].setdefault(variant, []).append(e)
    out["removed_energy_mean"] = {k: sum(v) / len(v) for k, v in out["removed_energy"].items()}
    if g.get("verbal"):
        out["verbal_report"] = verbal_report(cfg, tok, model, bank, layers)
    atomic_json(out, path)


@torch.no_grad()
def verbal_report(cfg, tok, model, bank, layers):
    """Chat-template "Think of a {cat}" report; swap the answer token for a candidate."""
    g = cfg["global"]
    cands = data.load_json(f"{cfg.get('exp_dir', data.EXP_DIR)}/verbal-report.json")["candidates"]
    recs = []
    for cat, words in cands.items():
        prompt = tok.apply_chat_template([{"role": "user", "content": f"Think of a {cat}. Answer in one word."}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = model.encode(prompt)
        base = jspace.final_logits(model, ids)[-1]
        ans_id = int(base.argmax())
        ans = tok.decode([ans_id]).strip()
        for w in [w for w in words if w.lower() != ans.lower()][:g.get("verbal_per_cat", 6)]:
            tgt = jspace.primary_token(tok, w)
            if tgt is None:
                continue
            tids = jspace.first_token_ids(tok, w)
            rec = {"category": cat, "answer": ans, "candidate": w}
            for variant in g["swap_variants"]:
                o = run_swap(model, bank, variant, 2.0, layers, ids, ans_id, tgt, g["swap_skip"])
                rec[variant] = hit(o, tids)
            recs.append(rec)
    return {"records": recs, "summary": {v: wilson(sum(r[v] for r in recs), len(recs)) for v in g["swap_variants"]}}


def main(argv=None, *, preloaded=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tasks", default="ops,replicate,swaps")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out_dir = cfg["out_global"]
    os.makedirs(out_dir, exist_ok=True)
    tok, model, lens = preloaded or load_model(cfg)
    tasks = args.tasks.split(",")
    layers = task_ops(cfg, tok, model, lens, out_dir) if "ops" in tasks else \
        swap_layers(model, lens, cfg["global"]["swap_window"])
    if "replicate" in tasks:
        task_replicate(cfg, tok, model, lens, out_dir)
    if "swaps" in tasks:
        task_swaps(cfg, tok, model, lens, out_dir, layers)
    needed = [os.path.join(out_dir, f"ops_l{l:02d}.pt") for l in layers] + \
        [os.path.join(out_dir, f) for f, t in [("replicate.json", "replicate"), ("swaps.json", "swaps")] if t in tasks]
    if all(os.path.exists(p) for p in needed) and set(tasks) >= {"ops", "replicate", "swaps"}:
        with open(os.path.join(out_dir, "DONE"), "w") as f:
            f.write("ok\n")
    return out_dir


if __name__ == "__main__":
    main()
