"""Stage A (local): per-context curvature operators, sharp subspaces and direction metrics,
on the Phase 1c contexts (same prompts, positions, layers, directions), so every 1c row can be
joined to its sharp-energy fractions.

For each context (prompt p, position t, layer l), with s = ||h_l[t]|| and perturbation x at
(l, t), readout = last-position logits:
  1. top-k eigenpairs of the local operators F, G (Gauss-Newton; PSD) and H, R (CE Hessian of
     the clean top-1 token and its residual term; indefinite, ranked by |lambda|) by block
     Lanczos, plus Hutchinson traces;
  2. for every direction v (unit): Rayleigh quotients under each operator, sharp-energy
     fractions eps_k, curvature shares, g1 = s J v, g2 = s^2 Hess z[v, v] (exact), the Phase 1c
     Taylor-error curves on the 1c eps grid (logit- and response-relative), radii, kappa;
  3. the matching Phase 1c row (if any), with a g1-norm consistency check.

One JSON (+ one .pt with eigenvectors) per context; finished contexts are skipped, so the
job is resumable. DONE is written only when every context is present.

usage: python projects/q05_sharp_directions/src/q05/run_local.py --config <yaml>
"""

from __future__ import annotations

import argparse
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

P1C_NAME = {"jlens_active": "active", "jlens_inactive": "inactive", "random": "random", "logit": "logit"}


def ctx_name(pi, pos, layer):
    return f"ctx_p{pi:02d}_t{pos:03d}_l{layer:02d}"


def first_token(tok, word):
    if tok is None or word is None:
        return None
    ids = jspace.first_token_ids(tok, word)
    return ids[0] if ids else None


def compute_operators(probe, names, ys, cfg, d, seed):
    spectra, eigvecs = {}, {}
    for name in names:
        base, y = name.split("_")[0], ys.get(name)
        if base in ("H", "R") and y is None:
            continue
        # indefinite operators (flatter |lambda| spectra) may use a larger Krylov space
        kcfg = cfg.get("krylov_indefinite", cfg["krylov"]) if base in ("H", "R") else cfg["krylov"]
        mv = operator(probe, base, y, chunk=cfg["batch"])
        t = Timer()
        eig = block_lanczos(mv, d, kcfg["k"], block=kcfg["block"], iters=kcfg["iters"],
                            which="LA" if base in ("F", "G") else "LM", seed=seed, device=probe.device)
        tr, tr_se = hutchinson_trace(mv, d, cfg["hutchinson_probes"], block=cfg["batch"], seed=seed + 1,
                                     device=probe.device)
        spectra[name] = {"values": tolist(eig.values), "residuals": tolist(eig.residuals),
                         "trace": tr, "trace_se": tr_se, "n_matvec": eig.n_matvec + cfg["hutchinson_probes"],
                         "krylov_dim": eig.krylov_dim, "seconds": t(),
                         "top_k_trace_share": {k: eig.values[:k].sum().item() / tr if tr else None
                                               for k in metrics.KS if k <= len(eig.values)}}
        eigvecs[name] = eig.vectors
    return spectra, eigvecs


def evaluate_directions(probe, dirs: dict, eigvecs: dict, spectra: dict, ys: dict, s: float, cfg) -> dict:
    names = list(dirs)
    V = torch.stack([directions.unit(dirs[n][0].to(probe.device, torch.float64)) for n in names])
    d = V.shape[1]
    eps = torch.tensor(metrics.EPS_GRID, dtype=torch.float64)
    rows = {n: {"meta": dirs[n][1]} for n in names}
    B = cfg["batch"]
    for i in range(0, len(names), B):
        chunk = names[i:i + B]
        Vc = V[i:i + B].to(probe.dtype)
        gm = probe.gn_matvec(Vc, ("fisher", "uniform"))
        jv = gm["jv"][0].double()
        ray = {"F": (gm["fisher"][0].double() * Vc.double()).sum(-1),
               "G": (gm["uniform"][0].double() * Vc.double()).sum(-1)}
        for name in spectra:
            if name.split("_")[0] in ("H", "R"):
                Hv = apply_op(probe, name.split("_")[0], Vc, ys[name])[0].double()
                ray[name] = (Hv * Vc.double()).sum(-1)
        g1 = s * jv
        Bg = cfg.get("batch_g2", B)
        g2 = torch.cat([probe.g2_exact(Vc[j:j + Bg])[0].double() for j in range(0, len(chunk), Bg)]) * s ** 2
        z0 = probe.logits()[0, 0].double()
        Z = probe.logits_along((s * Vc).to(probe.dtype), eps.to(probe.device, probe.dtype))[0].double()
        for j, n in enumerate(chunk):
            r = rows[n]
            te = metrics.taylor_errors(z0, Z[j], g1[j], g2[j], eps.to(Z.device))
            r.update({k: tolist(v) for k, v in te.items()})
            r["radius1"] = metrics.radius(r["r1"], 0.1)
            r["radius1_01"] = metrics.radius(r["r1"], 0.01)
            r["radius2"] = metrics.radius(r["r2"], 0.1)
            r["qradius1_10"] = metrics.radius(r["q1"], 0.1)
            r["qradius1_30"] = metrics.radius(r["q1"], 0.3)
            r["g1_norm"] = metrics.centered(g1[j]).norm().item()
            r["g2_norm"] = metrics.centered(g2[j]).norm().item()
            r["gain"] = r["g1_norm"] / s
            r["kappa"] = metrics.kappa(g1[j], g2[j]).item()
            r["top1_changed"] = tolist((Z[j].argmax(-1) != z0.argmax()).int())
            r["rayleigh"] = {k: v[j].item() for k, v in ray.items()}
            r["rayleigh_over_chance"] = {k: ray[k][j].item() / (spectra[k]["trace"] / d)
                                         for k in ray if spectra.get(k, {}).get("trace")}
    for name, E in eigvecs.items():
        se = metrics.sharp_energy(V, E)
        cs = metrics.curvature_share(V, E, torch.tensor(spectra[name]["values"]),
                                     torch.tensor([rows[n]["rayleigh"][name] for n in names]))
        for j, n in enumerate(names):
            rows[n].setdefault("eps", {})[name] = {k: se[k][j].item() for k in se}
            rows[n].setdefault("curv_share", {})[name] = {k: cs[k][j].item() for k in cs}
    act = V[names.index("jlens_active")] if "jlens_active" in names else None
    if act is not None:
        for j, n in enumerate(names):
            rows[n]["cos_active"] = (V[j] @ act).item()
    return rows


def build_context_dirs(cfg, lv, layer, h, word_mask, p1c_row_inactive, iso_vec, sig, sae, prompt_resid,
                       concept, caa, sent_caa, rng, gen):
    d = h.shape[-1]
    dc = cfg["directions"]
    dirs = directions.jlens_directions(lv, layer, h, word_mask, dc["n_jlens_active"], p1c_row_inactive, rng)
    dirs["random"] = (iso_vec if iso_vec is not None else directions.random_iso(d, 1, gen, h.device)[0], None)
    for i, v in enumerate(directions.random_iso(d, dc["n_random_iso"], gen, h.device)):
        dirs[f"random_iso_{i}"] = (v, None)
    if sig is not None:
        for i, v in enumerate(directions.random_sigma(sig, dc["n_random_sigma"], gen)):
            dirs[f"random_sigma_{i}"] = (v.to(h.device), None)
    if sae is not None:
        dirs.update(directions.sae_directions(sae, h, prompt_resid, dc["n_sae_active"], dc["n_sae_random"], gen))
    if concept is not None and caa is not None and concept in caa:
        rec = caa[concept][layer]
        dirs["caa_concept"] = (rec["caa"].to(h.device), concept)
        if rec.get("token") is not None:
            dirs["jlens_concept"] = (lv.vectors(layer, [rec["token"]])[0], rec["token"])
        if sae is not None and rec.get("sae_feature") is not None:
            dirs["sae_concept"] = (sae.directions([rec["sae_feature"]])[0], rec["sae_feature"])
    if sent_caa is not None:
        dirs["caa_sentiment"] = (sent_caa[layer].to(h.device), None)
    return {k: (v.float(), m) for k, (v, m) in dirs.items()}


def add_sharp_variants(dirs, eigvecs, cfg):
    sv = cfg["directions"].get("sharp_variants") or {}
    E = eigvecs.get(sv.get("op", "F"))
    if E is None:
        return {}
    out = {}
    for fam in sv.get("families", []):
        if fam not in dirs:
            continue
        v = dirs[fam][0].double().to(E.device)
        for k in sv.get("ks", [15]):
            out[f"{fam}_rm_k{k}"] = (metrics.remove_subspace(v[None], E, k, renorm=True)[0].float(), dirs[fam][1])
            out[f"{fam}_only_k{k}"] = (metrics.project_subspace(v[None], E, k)[0].float(), dirs[fam][1])
    return out


def prepare_shared(cfg, tok, model, lens, layers, out_dir):
    """Cached per-model objects: residual covariance, CAA vectors, SAE handles."""
    path = os.path.join(out_dir, "shared.pt")
    if os.path.exists(path):
        shared = torch.load(path, weights_only=False)
    else:
        shared = {}
        if cfg["directions"]["n_random_sigma"]:
            chunks = data.wiki_chunks(model, cfg["n_cov_prompts"], 128, texts=cfg.get("_texts"))
            shared["cov"] = {l: (m.cpu(), s.cpu()) for l, (m, s) in
                             directions.residual_covariance(model, [c[None] for c in chunks], layers).items()}
        if cfg["directions"].get("caa_concept"):
            items = data.probe_items(cfg.get("exp_dir", data.EXP_DIR))
            concepts = sorted({it["intermediate"] for it in items})
            caa = directions.concept_caa(model, concepts, data.concept_templates(), layers)
            for c in concepts:
                t = jspace.primary_token(tok, c) if tok is not None else None
                for l in layers:
                    caa[c][l]["token"] = t
                    caa[c][l]["caa"] = caa[c][l]["caa"].cpu()
            shared["caa"] = caa
        if cfg["directions"].get("caa_sentiment"):
            sp = data.sentiment_pairs()
            shared["sent"] = {l: v.cpu() for l, v in
                              directions.behaviour_caa(model, sp["positive"], sp["negative"], layers).items()}
        atomic_torch(shared, path)
    return shared


def main(argv=None, *, preloaded=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out_dir = cfg["out"]
    os.makedirs(out_dir, exist_ok=True)
    tok, model, lens = preloaded or load_model(cfg)
    dev = next(model.layers.parameters()).device
    n_layers, d = model.n_layers, model.d_model
    lv = jspace.LensVectors(model, lens, device=dev)
    word_mask = None
    if cfg.get("word_mask", True) and tok is not None:
        from jlens.vis import _meaningful_token_mask
        word_mask = _meaningful_token_mask(tok, lv.W_eff.shape[0], dev)
    layers_1c = data.phase1c_layers(lens.source_layers, n_layers)
    layers = nearest_layers(layers_1c, n_layers, cfg["depths"])
    prompts = cfg.get("_prompts") or data.phase1c_prompts(cfg["n_probe"], cfg["n_wiki"], cfg.get("exp_dir", data.EXP_DIR))
    items = data.probe_items(cfg.get("exp_dir", data.EXP_DIR))
    ids_list = [model.encode(p, max_length=64) for p in prompts]
    p1c = data.load_phase1c(cfg["phase1c"]) if cfg.get("phase1c") else {}
    iso = data.replay_random_iso([x.shape[1] for x in ids_list], layers_1c, d, dev)
    shared = prepare_shared(cfg, tok, model, lens, layers, out_dir)

    sae_cfg = cfg["directions"].get("sae")
    subset = cfg.get("prompt_subset")
    pos_kinds = cfg["positions"]
    todo, done = 0, 0
    timer = Timer()
    for layer in layers:
        sae = None
        if sae_cfg:
            from q05.sae import TopKSAE
            if sae_cfg.get("path_template"):
                sae = TopKSAE.load(sae_cfg["path_template"].format(layer=layer), sae_cfg["k"], device=dev)
            else:
                sae = TopKSAE.from_hub(sae_cfg["repo"], layer, sae_cfg["k"], device=dev,
                                       local_files_only=sae_cfg.get("local_files_only", True))
            fve_path = os.path.join(out_dir, f"sae_fve_l{layer:02d}.json")
            if not os.path.exists(fve_path):
                Hs = torch.cat([jspace.residuals(model, x, [layer])[layer][1:] for x in ids_list])
                atomic_json({"layer": layer, "fve": sae.fve(Hs), "n": Hs.shape[0],
                             "mean_l0": (sae.encode(Hs) > 0).sum(-1).float().mean().item()}, fve_path)
        for pi, ids in enumerate(ids_list):
            if subset is not None and pi not in subset:
                continue
            T = ids.shape[1]
            positions = data.phase1c_positions(T)
            for pos in positions:
                kind = "last" if pos == T - 1 else "middle"
                if kind not in pos_kinds:
                    continue
                todo += 1
                name = ctx_name(pi, pos, layer)
                jpath = os.path.join(out_dir, name + ".json")
                if os.path.exists(jpath):
                    done += 1
                    continue
                t_ctx = Timer()
                res = jspace.residuals(model, ids, [layer])[layer]
                h = res[pos]
                s = h.norm().item()
                probe = SiteProbe(model, ids, layer, [pos])
                z0 = probe.logits()[0, 0]
                concept = items[pi]["intermediate"] if pi < cfg["n_probe"] and items else None
                answer = items[pi]["answer"] if pi < cfg["n_probe"] and items else None
                ys = {"H": int(z0.argmax()), "R": int(z0.argmax())}
                y_ans = first_token(tok, answer)
                if y_ans is not None:
                    ys.update({"H_ans": y_ans, "R_ans": y_ans})
                seed = 100000 * pi + 100 * layer + pos
                spectra, eigvecs = compute_operators(probe, cfg["operators"][kind], ys, cfg, d, seed)
                rng = random.Random(seed)
                gen = torch.Generator().manual_seed(seed)
                r1c = p1c.get((pi, pos, layer, "inactive"))
                sig = shared["cov"][layer][1].to(dev) if "cov" in shared else None
                if sae is not None and "caa" in shared and concept is not None:
                    rec = shared["caa"][concept][layer]
                    if rec.get("sae_feature") is None:
                        # SAE concept feature: largest mean-activation contrast on the concept templates
                        rec["sae_feature"] = concept_sae_feature(model, sae, concept, shared, layer)
                dirs = build_context_dirs(cfg, lv, layer, h, word_mask, r1c["token"] if r1c else None,
                                          iso.get((pi, pos, layer)), sig, sae, res, concept,
                                          shared.get("caa"), shared.get("sent"), rng, gen)
                dirs.update(add_sharp_variants(dirs, eigvecs, cfg))
                rows = evaluate_directions(probe, dirs, eigvecs, spectra, ys, s, cfg)
                if cfg.get("freeze") and kind in cfg["freeze"].get("positions", ["last"]):
                    freeze_attribution(model, probe, dirs, rows, s, cfg)
                for n, r in rows.items():
                    key = (pi, pos, layer, P1C_NAME.get(n, "-"))
                    if key in p1c:
                        o = p1c[key]
                        r["p1c"] = {k: o[k] for k in ["r1", "r2", "radius1", "radius2", "radius1_01", "g1_norm",
                                                       "g2_norm", "dz_norm", "token", "lens_cos_sum", "massive_share"]}
                        r["p1c"]["g1_match"] = r["g1_norm"] / o["g1_norm"] - 1
                        r["p1c"]["token_match"] = (o["token"] == r["meta"]) if o["token"] is not None else None
                top3 = h.abs().topk(3).values
                out = {"prompt_idx": pi, "pos": pos, "last": kind == "last", "layer": layer,
                       "depth": depth(layer, n_layers), "resid_norm": s, "T": T,
                       "massive_share": (top3.norm() / h.norm()).item(), "concept": concept,
                       "y_top": ys["H"], "y_ans": y_ans, "p_top": torch.softmax(z0.double(), -1).max().item(),
                       "spectra": spectra, "rows": rows, "seconds": t_ctx(), "model": cfg["model"]}
                atomic_torch({k: v.half().cpu() for k, v in eigvecs.items()}, os.path.join(out_dir, name + ".pt"))
                atomic_json(out, jpath)
                done += 1
                print(f"{name}: {len(rows)} dirs, ops {list(spectra)}, {t_ctx():.0f}s "
                      f"(total {timer():.0f}s, {done}/{todo})", flush=True)
        del sae
    if done == todo:
        with open(os.path.join(out_dir, "DONE"), "w") as f:
            f.write(f"{done} contexts\n")
    return out_dir


def freeze_attribution(model, probe, dirs, rows, s, cfg):
    """g1/g2 norms with classes of nonlinearities frozen (q05.freeze), for selected families."""
    from q05.freeze import frozen
    names = [n for n in cfg["freeze"]["families"] if n in dirs]
    if not names:
        return
    V = torch.stack([directions.unit(dirs[n][0].to(probe.device, probe.dtype)) for n in names])
    for combo in cfg["freeze"]["combos"]:
        label = "+".join(combo)
        with frozen(model._hf_model, tuple(combo)):
            g1 = probe.jvp(V)[0].double() * s
            g2 = probe.g2_exact(V)[0].double() * s ** 2
        for j, n in enumerate(names):
            rows[n].setdefault("freeze", {})[label] = {
                "g1_norm": metrics.centered(g1[j]).norm().item(), "g2_norm": metrics.centered(g2[j]).norm().item(),
                "kappa": metrics.kappa(g1[j], g2[j]).item()}


@torch.no_grad()
def concept_sae_feature(model, sae, concept, shared, layer):
    """Feature with the largest mean activation on the concept's templates minus the mean
    over the other concepts (computed lazily per layer, cached in ``shared``)."""
    key = ("sae_means", layer)
    if key not in shared:
        concepts = sorted(shared["caa"])
        tpl = data.concept_templates()
        means = {}
        for c in concepts:
            R = directions.last_token_residuals(model, [t.format(X=c) for t in tpl], [layer])[layer]
            means[c] = sae.encode(R).mean(0)
        shared[key] = means
    means = shared[key]
    others = torch.stack([m for c, m in means.items() if c != concept]).mean(0)
    return int((means[concept] - others).argmax())


if __name__ == "__main__":
    main()
