"""Patching faithfulness of attribution graphs.

1. Node-ablation agreement. For the top-M feature nodes by graph influence, the graph predicts
   the change in the top logit (demeaned) from zeroing the node: -a_s * dlogit/da_s through the
   graph's rows. The actual change is measured in the spliced model with error nodes held at
   their clean values and every downstream feature recomputed:
     - ``live``:   attention and norms recomputed (the real model's response)
     - ``frozen``: attention / norm scales frozen (isolates the feature nonlinearity)
   We report Spearman rank correlation, sign agreement and normalised MSE across nodes.
2. Circuit sufficiency. Keep only the top-N features by influence (everything else zeroed,
   errors held at clean values) and report (m_N - m_0) / (m_clean - m_0) for the top logit, and
   KL(clean || circuit) of the last-position distribution. N = "all" must give 1 exactly.
"""

from __future__ import annotations

import torch

from q07.attribution import Graph, influence, total_effects
from q07.replacement import spliced_mlp_fn


def spearman(a, b):
    a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()
    if a.numel() < 3:
        return float("nan")
    ra = a.argsort().argsort().double()
    rb = b.argsort().argsort().double()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = (ra.norm() * rb.norm()).item()
    return float((ra @ rb).item() / den) if den > 0 else float("nan")


def _batched_errors(g: Graph, B):
    return {l: e[None].expand(B, -1, -1) for l, e in g.errors.items()}


@torch.no_grad()
def _run_masked(replay, R, ids, g: Graph, mask_fn, B, frozen):
    errs = _batched_errors(g, B)
    pos0 = {l: v.expand(B, -1) for l, v in g.pos0.items()}
    fn = spliced_mlp_fn(R, errors=errs, mask_fn=mask_fn, freeze_pos0=pos0)

    def full_fn(l, x):
        y = fn(l, x)
        if y is None:  # uncovered layer: its whole output is an error node, held at the clean value
            y = errs[l].clone()
            y[:, 0] = pos0[l]
            return y.to(x.dtype)
        return y
    out = replay.run(ids.expand(B, -1), mlp_fn=full_fn, frozen=g.frozen if frozen else None, final="last")
    lg = out.logits.float()
    return lg - lg.mean(-1, keepdim=True), lg.log_softmax(-1)


@torch.no_grad()
def node_ablation(replay, R, ids, g: Graph, *, n_nodes=32, batch=16, frac=1.0):
    """frac: fraction of each node's activation removed (1.0 = zero ablation; small values test
    the graph's first-order exactness)."""
    ids = ids.to(replay.device)
    N = g.N
    if N == 0:
        return {"n": 0}
    inf = influence(g.rows, g.row_ids, g.logit_probs, N, g.n_cols, g.n_layers)[:N]
    top = inf.topk(min(n_nodes, N)).indices
    D = total_effects(g, row=0)
    pred = (-frac * g.acts[top] * D[top]).cpu()
    tok = int(g.logit_tokens[0])
    base = float(g.logit_values[0])
    actual = {"live": [], "frozen": []}
    for mode in actual:
        for i in range(0, len(top), batch):
            sel = top[i:i + batch]
            B = len(sel)
            fl, fp, ff = g.feat[sel, 0], g.feat[sel, 1], g.feat[sel, 2]

            def mask_fn(l, a, fl=fl, fp=fp, ff=ff):
                hit = (fl == l).nonzero()[:, 0]
                if len(hit) == 0:
                    return a
                a = a.clone()
                a[hit, fp[hit], ff[hit]] *= (1.0 - frac)
                return a
            dm, _ = _run_masked(replay, R, ids, g, mask_fn, B, frozen=(mode == "frozen"))
            actual[mode].append((dm[:, tok] - base).cpu())
        actual[mode] = torch.cat(actual[mode])
    res = {"n": len(top), "pred": pred.tolist()}
    for mode, act in actual.items():
        res[f"actual_{mode}"] = act.tolist()
        res[f"spearman_{mode}"] = spearman(pred, act)
        res[f"sign_agree_{mode}"] = float(((pred.sign() == act.sign()) | (act.abs() < 1e-6)).float().mean())
        res[f"nmse_{mode}"] = float((pred - act).pow(2).sum() / act.pow(2).sum().clamp_min(1e-12))
    return res


@torch.no_grad()
def circuit_sufficiency(replay, R, ids, g: Graph, *, sizes=(8, 32, 128, 512)):
    ids = ids.to(replay.device)
    N, T = g.N, g.T
    inf = influence(g.rows, g.row_ids, g.logit_probs, N, g.n_cols, g.n_layers)[:N]
    order = inf.argsort(descending=True)
    sizes = [s for s in sizes if s < N] + ["all", 0]
    B = len(sizes)
    keep = {}
    width = getattr(R, "width", None)
    for l in range(g.n_layers):
        if not R.covers(l):
            continue
        keep[l] = torch.zeros(B, T, width, dtype=torch.bool, device=replay.device)
    for b, s in enumerate(sizes):
        sel = order if s == "all" else order[:s]
        for l in keep:
            m = g.feat[sel, 0] == l
            keep[l][b, g.feat[sel][m, 1], g.feat[sel][m, 2]] = True

    def mask_fn(l, a):
        return a * keep[l]
    tok = int(g.logit_tokens[0])
    res = {}
    for mode in ("live", "frozen"):
        dm, lp = _run_masked(replay, R, ids, g, mask_fn, B, frozen=(mode == "frozen"))
        m = dm[:, tok]
        m_clean, m_empty = float(g.logit_values[0]), float(m[-1])
        denom = m_clean - m_empty
        lp_clean = lp[sizes.index("all")]
        out = {}
        for b, s in enumerate(sizes):
            kl = float((lp_clean.exp() * (lp_clean - lp[b])).sum())
            out[str(s)] = {"recovery": (float(m[b]) - m_empty) / denom if abs(denom) > 1e-6 else float("nan"),
                           "kl_vs_clean": kl, "logit": float(m[b])}
        out["denominator"] = denom
        res[mode] = out
    return res
