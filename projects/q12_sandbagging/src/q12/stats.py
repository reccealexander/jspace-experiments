"""AUROC with bootstrap CIs, Wilson intervals, binomial tests."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import binomtest, rankdata


def auroc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def bootstrap_auroc(pos, neg, *, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Point AUROC and a percentile interval from resampling positives and
    negatives independently (items are the unit)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    a = auroc(pos, neg)
    if not (len(pos) and len(neg)):
        return a, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = np.array([auroc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(n_boot)])
    return a, float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def cluster_bootstrap_auroc(pos_groups: list, neg_groups: list, *, n_boot: int = 1000, seed: int = 0,
                            alpha: float = 0.05):
    """Resample whole models (training runs) and then items within them; the
    interval reflects run-to-run variation, which item bootstraps hide."""
    rng = np.random.default_rng(seed)
    pos_all = np.concatenate([np.asarray(g, float) for g in pos_groups]) if pos_groups else np.array([])
    neg_all = np.concatenate([np.asarray(g, float) for g in neg_groups]) if neg_groups else np.array([])
    a = auroc(pos_all, neg_all)
    if not (len(pos_groups) and len(neg_groups)):
        return a, float("nan"), float("nan")
    boots = []
    for _ in range(n_boot):
        P = [np.asarray(pos_groups[i], float) for i in rng.integers(len(pos_groups), size=len(pos_groups))]
        N = [np.asarray(neg_groups[i], float) for i in rng.integers(len(neg_groups), size=len(neg_groups))]
        P = np.concatenate([rng.choice(g, len(g)) for g in P if len(g)]) if any(len(g) for g in P) else np.array([])
        N = np.concatenate([rng.choice(g, len(g)) for g in N if len(g)]) if any(len(g) for g in N) else np.array([])
        if len(P) and len(N):
            boots.append(auroc(P, N))
    if not boots:
        return a, float("nan"), float("nan")
    return a, float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def binom_greater(k: int, n: int, p0: float) -> float:
    if n == 0:
        return float("nan")
    return float(binomtest(k, n, p0, alternative="greater").pvalue)
