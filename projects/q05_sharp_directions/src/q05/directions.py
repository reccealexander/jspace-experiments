"""Direction families evaluated at a context (prompt, position, layer).

  jlens_active      unit J-lens vector of the top word-like lens token at (l, t)    [= Phase 1c]
  jlens_active_r{2..k}  ranks 2..k
  jlens_inactive    J-lens vector of a token ranked 5k-50k                           [= Phase 1c]
  logit             unit logit-lens direction g * W_U[active]                        [= Phase 1c]
  random            isotropic random (Phase 1c replay when available)                [= Phase 1c]
  random_iso_{i}    fresh isotropic random
  random_sigma_{i}  Sigma^(1/2) g / ||.||, Sigma = residual covariance at layer l
  sae_active_{i}    unit decoder directions of the most active Qwen-Scope features
  sae_random_{i}    decoder directions of random features active somewhere in the prompt
  caa_concept       diff-of-means concept vector for the prompt's intermediate concept
  jlens_concept     J-lens vector of the same concept token  (concept-matched pair)
  sae_concept       SAE feature with the largest mean activation contrast for the concept
  caa_sentiment     behavioural CAA (positive minus negative), as in 2610.16084
  *_sharpX_k{k}     derived: sharp-removed (X = 'rm') or sharp-only ('only') versions,
                    computed after the operators are known (see run_local.py)
"""

from __future__ import annotations

import torch

import jspace


def unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-30)


def jlens_directions(lv, layer: int, h: torch.Tensor, word_mask: torch.Tensor | None, n_active: int,
                     inactive_token: int | None, rng) -> dict:
    scores = lv.scores(layer, h[None])[0]
    if word_mask is not None:
        scores = scores.masked_fill(~word_mask, float("-inf"))
    order = scores.argsort(descending=True)
    active = [int(t) for t in order[:n_active]]
    if inactive_token is None:
        lo, hi = min(5000, len(order) // 4), min(50000, len(order) // 2)
        inactive_token = int(order[rng.randrange(lo, max(lo + 1, hi))])
    out = {"jlens_active": (lv.vectors(layer, [active[0]])[0], active[0])}
    for r, t in enumerate(active[1:], start=2):
        out[f"jlens_active_r{r}"] = (lv.vectors(layer, [t])[0], t)
    out["jlens_inactive"] = (lv.vectors(layer, [inactive_token])[0], inactive_token)
    w = lv.W_eff[active[0]]
    out["logit"] = (unit(w), active[0])
    return out


@torch.no_grad()
def residual_covariance(model, prompts_ids: list[torch.Tensor], layers, skip_first: int = 16):
    """{layer: (mean [d], Sigma^(1/2) [d, d])} from residuals at positions skip_first..T-2."""
    acc = {l: [] for l in layers}
    for ids in prompts_ids:
        res = jspace.residuals(model, ids if ids.dim() == 2 else ids[None], layers)
        for l in layers:
            acc[l].append(res[l][skip_first:-1].double())
    out = {}
    for l in layers:
        X = torch.cat(acc[l])
        mu = X.mean(0)
        C = torch.cov(X.T)
        w, U = torch.linalg.eigh(C)
        out[l] = (mu.float(), (U * w.clamp_min(0).sqrt()[None]) @ U.T)
    return out


def random_sigma(sqrt_sigma: torch.Tensor, n: int, gen: torch.Generator) -> torch.Tensor:
    g = torch.randn(n, sqrt_sigma.shape[0], generator=gen, dtype=torch.float64).to(sqrt_sigma.device)
    return unit((g @ sqrt_sigma).float())


def random_iso(d: int, n: int, gen: torch.Generator, device) -> torch.Tensor:
    return unit(torch.randn(n, d, generator=gen).to(device))


@torch.no_grad()
def last_token_residuals(model, texts: list[str], layers) -> dict:
    """{layer: [n_texts, d]} residual at the final token of each text."""
    out = {l: [] for l in layers}
    for t in texts:
        res = jspace.residuals(model, model.encode(t), layers)
        for l in layers:
            out[l].append(res[l][-1])
    return {l: torch.stack(v) for l, v in out.items()}


@torch.no_grad()
def concept_caa(model, concepts: list[str], templates: list[str], layers, sae_by_layer=None) -> dict:
    """Diff-of-means concept vectors: mean over templates of h_l[last] for concept X minus the
    mean over all other concepts. Templates end with '{X}', so the last token belongs to X.
    Returns {concept: {layer: {'caa': unit vec, 'sae_feature': idx or None}}}."""
    per = {}
    for c in concepts:
        per[c] = last_token_residuals(model, [tpl.format(X=c) for tpl in templates], layers)
    means = {c: {l: per[c][l].mean(0) for l in layers} for c in concepts}
    out = {}
    for c in concepts:
        out[c] = {}
        for l in layers:
            others = torch.stack([means[o][l] for o in concepts if o != c]).mean(0)
            rec = {"caa": unit(means[c][l] - others), "sae_feature": None}
            if sae_by_layer is not None and l in sae_by_layer:
                sae = sae_by_layer[l]
                a_c = sae.encode(per[c][l]).mean(0)
                a_o = torch.stack([sae.encode(per[o][l]).mean(0) for o in concepts if o != c]).mean(0)
                rec["sae_feature"] = int((a_c - a_o).argmax())
            out[c][l] = rec
    return out


@torch.no_grad()
def behaviour_caa(model, pos_texts: list[str], neg_texts: list[str], layers) -> dict:
    """2610.16084 Eq. 3: mean over pairs of h_l(x+) - h_l(x-) at the last token (raw norm)."""
    P = last_token_residuals(model, pos_texts, layers)
    N = last_token_residuals(model, neg_texts, layers)
    return {l: (P[l] - N[l]).mean(0) for l in layers}


def sae_directions(sae, h: torch.Tensor, prompt_resid: torch.Tensor, n_active: int, n_random: int, gen) -> dict:
    """Most active features at h, plus random features that are active somewhere in the prompt."""
    idx, vals = sae.top_active(h, n_active)
    out = {}
    for i, (f, a) in enumerate(zip(idx.tolist(), vals.tolist(), strict=True)):
        out[f"sae_active_{i}"] = (sae.directions([f])[0], f)
    alive = torch.unique((sae.encode(prompt_resid) > 0).nonzero()[:, 1]).cpu()
    alive = alive[~torch.isin(alive, idx.cpu())]
    if len(alive):
        pick = alive[torch.randperm(len(alive), generator=gen)[:n_random]]
        for i, f in enumerate(pick.tolist()):
            out[f"sae_random_{i}"] = (sae.directions([f])[0], f)
    return out
