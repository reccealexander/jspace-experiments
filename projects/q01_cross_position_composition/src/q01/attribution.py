"""Closed-form per-site attribution of a scalar interaction c . d2z/dadb.

Second-order adjoint identity (exact): for the readout r = c . z,

    d2 r / da db = sum over primitive nonlinear ops  lambda_op . D2 op[tau_a, tau_b]

with tau_a, tau_b the forward tangents of the op's inputs (one forward-mode pass per
perturbation) and lambda_op the gradient of r with respect to the op's output (one
reverse pass), all at the clean point. This gives every op's share in three passes:
per layer and head for the attention terms (score, softmax, pv), and per position
for the MLP and norm terms. The shares sum to the exact interaction, which the
tests check against `interact.scalar_rev_rev`.
"""

from __future__ import annotations

import torch
import torch.autograd.forward_ad as fwAD

from q01.model import Pert
from q01.tape import TAPE


def _tangents(model, ids, p: Pert):
    TAPE.set_nonlinear(None)
    TAPE.capture, TAPE.captured = "tangent", {}
    try:
        with torch.no_grad(), fwAD.dual_level():
            coef = fwAD.make_dual(torch.zeros((), dtype=model.dtype, device=model.device),
                                  torch.ones((), dtype=model.dtype, device=model.device))
            model.run(ids, [p], [coef])
        return TAPE.captured
    finally:
        TAPE.capture, TAPE.captured = None, {}


def _adjoints(model, ids, pa, pb, c):
    TAPE.set_nonlinear(None)
    TAPE.capture, TAPE.captured = "adjoint", {}
    try:
        a = torch.zeros((), dtype=model.dtype, device=model.device, requires_grad=True)
        b = torch.zeros((), dtype=model.dtype, device=model.device, requires_grad=True)
        with torch.enable_grad():
            z = model.run(ids, [pa, pb], [a, b])
            (c.to(z.dtype) * z).sum().backward()
        out = {}
        for site, d in TAPE.captured.items():
            out[site] = {k: (v.grad.detach() if v.grad is not None else None) for k, v in d.items()}
        return out, z.detach()
    finally:
        TAPE.capture, TAPE.captured = None, {}


def _rms_d2(x, ta, tb, eps):
    """D2 of y = x * (mean(x^2) + eps)^(-1/2) along (ta, tb), on the last axis."""
    r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    al = (x * ta).mean(-1, keepdim=True)
    be = (x * tb).mean(-1, keepdim=True)
    ga = (ta * tb).mean(-1, keepdim=True)
    return -r.pow(3) * (ta * be + tb * al) + x * (3 * r.pow(5) * al * be - r.pow(3) * ga)


def _softmax_d2(p, da, db):
    dpb = p * (db - (p * db).sum(-1, keepdim=True))
    return dpb * (da - (p * da).sum(-1, keepdim=True)) - p * (dpb * da).sum(-1, keepdim=True)


def _silu_d(g):
    s = torch.sigmoid(g)
    return s * (1 + g * (1 - s)), s * (1 - s) * (2 + g * (1 - 2 * s))


def attribute(model, ids, pa: Pert, pb: Pert, c: torch.Tensor, *, positions=None):
    """Per-site decomposition of c . d2z/dadb. Requires `model.record_clean(ids)`.

    positions: optional dict name -> position, for a per-position split of the
    pv / mlp / norm terms (the rest is pooled under "other").

    Returns a dict with
      total                       sum of all terms
      by_group {group: float}
      by_layer {group: [n_layers]}
      heads    {score|softmax|pv: [n_layers, H]}  (summed over query positions)
      by_pos   {group: {name: float}}             query position split
    """
    clean = TAPE.clean
    ta = _tangents(model, ids, pa)
    tb = _tangents(model, ids, pb)
    lam, _ = _adjoints(model, ids, pa, pb, c)
    L = model.n_layers
    T = ids.shape[1]
    # one name per distinct position (coinciding sites are merged, e.g. "A+B")
    names_at: dict[int, list] = {}
    for n, t in (positions or {}).items():
        names_at.setdefault(t if t >= 0 else T + t, []).append(n)
    positions = {"+".join(ns): t for t, ns in names_at.items()}
    groups = ("norm", "qknorm", "score", "softmax", "pv", "mlp", "final")
    by_layer = {g: torch.zeros(L, dtype=torch.float64) for g in groups}
    heads: dict[str, torch.Tensor] = {}
    by_pos = {g: {n: 0.0 for n in (*positions, "other")} for g in ("pv", "mlp", "norm", "score", "softmax")}

    def split(group, per_pos):  # per_pos [T]
        rest = per_pos.clone()
        for n, t in positions.items():
            by_pos[group][n] += per_pos[t].item()
            rest[t] = 0
        by_pos[group]["other"] += rest.sum().item()

    for site, lam_d in lam.items():
        if site not in ta or site not in tb:
            continue
        A, B = ta[site], tb[site]
        kind = site[0]
        if kind in ("norm", "qknorm", "final"):
            if lam_d.get("y") is None or A["x"] is None or B["x"] is None:
                continue
            x0 = clean[site]["x"]
            eps = model_eps(model, site)
            contrib = (lam_d["y"] * _rms_d2(x0, A["x"], B["x"], eps)).double()
            layer = site[1] if kind != "final" else L - 1
            group = "final" if kind == "final" else kind
            if kind == "qknorm":  # [1, T, H, dh] (before the transpose)
                tot = contrib.sum().item()
            else:  # norm: [1, T, d]; final: [1, d] at the readout position
                tot = contrib.sum().item()
                if kind == "norm":
                    split("norm", contrib[0].sum(-1))
            by_layer[group][layer] += tot
        elif kind == "attn":
            layer = site[1]
            if A["q"] is None or B["q"] is None:
                continue
            cl = clean[site]
            p0 = cl["p"]
            scale = model.layers[layer].self_attn.scaling
            parts = {}
            if lam_d.get("s") is not None:
                d2s = (A["q"] @ B["k"].transpose(-1, -2) + B["q"] @ A["k"].transpose(-1, -2)) * scale
                parts["score"] = (lam_d["s"] * d2s).double()
            if lam_d.get("p") is not None:
                parts["softmax"] = (lam_d["p"] * _softmax_d2(p0, A["s"], B["s"])).double()
            if lam_d.get("o") is not None:
                d2o = A["p"] @ B["v"] + B["p"] @ A["v"]
                parts["pv"] = (lam_d["o"] * d2o).double()
            for g, t in parts.items():  # t [1, H, T, T] or [1, H, T, dh]; axis 2 = query position
                per_head = t[0].sum(dim=(1, 2))
                heads.setdefault(g, torch.zeros(L, t.shape[1], dtype=torch.float64))[layer] += per_head.cpu()
                by_layer[g][layer] += per_head.sum().item()
                split(g, t[0].sum(dim=(0, 2)))
        elif kind == "mlp":
            layer = site[1]
            if lam_d.get("a") is None or A["g"] is None or B["g"] is None:
                continue
            g0, u0 = clean[site]["g"], clean[site]["u"]
            d1, d2 = _silu_d(g0)
            d2a = d2 * A["g"] * B["g"] * u0 + d1 * (A["g"] * B["u"] + B["g"] * A["u"])
            contrib = (lam_d["a"] * d2a).double()
            by_layer["mlp"][layer] += contrib.sum().item()
            split("mlp", contrib[0].sum(-1))
    by_group = {g: v.sum().item() for g, v in by_layer.items()}
    return {"total": sum(by_group.values()), "by_group": by_group,
            "by_layer": {g: v.tolist() for g, v in by_layer.items()},
            "heads": {g: v for g, v in heads.items()}, "by_pos": by_pos, "T": T}


def model_eps(model, site):
    if site[0] == "final":
        return model.decoder.norm.variance_epsilon
    layer = model.layers[site[1]]
    if site[0] == "norm":
        return (layer.input_layernorm if site[2] == "in" else layer.post_attention_layernorm).variance_epsilon
    return (layer.self_attn.q_norm if site[2] == "q" else layer.self_attn.k_norm).variance_epsilon
