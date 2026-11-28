"""Rank metrics (Phase 1a conventions) and statistics."""

from __future__ import annotations

import math

import numpy as np
import torch


def centered(z: torch.Tensor) -> torch.Tensor:
    return z - z.mean(-1, keepdim=True)


def best_rank(scores: torch.Tensor, ids) -> int | None:
    """1 + number of tokens scoring strictly above the best of `ids` (centered)."""
    ids = list(ids)
    if not ids:
        return None
    s = centered(scores.float())
    return int((s > s[ids].max()).sum()) + 1


def identifies(scores, target_ids, rival_id_sets) -> int | None:
    """1 if the target outranks every rival answer set (ties count against)."""
    rivals = [r for r in rival_id_sets if r and not set(r) & set(target_ids)]
    if not rivals or not target_ids:
        return None
    rt = best_rank(scores, target_ids)
    return int(all(rt < best_rank(scores, r) for r in rivals))


def contrast(ids, vocab, device, dtype=torch.float32):
    """c with c . z = mean target logit - mean logit."""
    c = torch.full((vocab,), -1.0 / vocab, device=device, dtype=dtype)
    c[list(ids)] += 1.0 / len(ids)
    return c


def margin(ids_a, ids_b, vocab, device, dtype=torch.float32):
    c = torch.zeros(vocab, device=device, dtype=dtype)
    c[list(ids_a)] += 1.0 / len(ids_a)
    c[list(ids_b)] -= 1.0 / len(ids_b)
    return c


def cos(a, b):
    a, b = centered(a.float()), centered(b.float())
    return (a @ b / (a.norm() * b.norm()).clamp_min(1e-30)).item()


def deflate(I, e_hat):
    """Remove the component of centered I along the unit vector e_hat."""
    Ic = centered(I.float())
    return Ic - (Ic @ e_hat) * e_hat


# ----------------------------------------------------------------------------- statistics


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (p, centre - half, centre + half)


def bootstrap_ci(values, stat=np.mean, n_boot=10000, seed=0, alpha=0.05):
    v = np.asarray([x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))],
                   dtype=float)
    if len(v) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    boots = np.apply_along_axis(stat, 1, v[idx]) if stat is not np.mean else v[idx].mean(1)
    return (float(stat(v)), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2)))


def paired_test(x, y):
    """Wilcoxon signed-rank on paired values (x - y), two-sided; ignores None pairs."""
    from scipy.stats import wilcoxon

    pairs = [(a, b) for a, b in zip(x, y, strict=True) if a is not None and b is not None]
    if len(pairs) < 5:
        return {"n": len(pairs), "p": float("nan"), "median_diff": float("nan")}
    d = np.array([a - b for a, b in pairs], dtype=float)
    if np.allclose(d, 0):
        return {"n": len(pairs), "p": 1.0, "median_diff": 0.0}
    res = wilcoxon(d)
    return {"n": len(pairs), "p": float(res.pvalue), "median_diff": float(np.median(d))}


def holm(pvals: dict):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[k] = running
    return out
