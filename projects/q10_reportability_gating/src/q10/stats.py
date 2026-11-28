"""Statistics. Units of resampling are concepts (the injected content), with questions
nested inside, because trials of one concept are strongly correlated."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 3
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [p, max(0.0, c - h), min(1.0, c + h)]


def auroc(pos, neg) -> float:
    """P(score_pos > score_neg) + 0.5 P(tie) (Mann-Whitney)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):  # average ranks over ties
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    rp = ranks[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def by_cluster(values, clusters):
    g = defaultdict(list)
    for v, c in zip(values, clusters):
        g[c].append(v)
    return {c: float(np.mean(v)) for c, v in g.items()}


def cluster_bootstrap_mean(values, clusters, n_boot=2000, seed=0):
    """Mean of per-cluster means with a percentile CI from resampling clusters."""
    m = by_cluster(values, clusters)
    arr = np.array(list(m.values()))
    if len(arr) == 0:
        return [float("nan")] * 3
    rng = np.random.default_rng(seed)
    boots = arr[rng.integers(0, len(arr), (n_boot, len(arr)))].mean(1)
    return [float(arr.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def paired_contrast(a: dict, b: dict, n_boot=2000, n_perm=10000, seed=0):
    """Contrast of two conditions given per-cluster means {cluster: mean}. Returns
    mean difference, cluster-bootstrap CI and a two-sided sign-flip permutation p."""
    keys = sorted(set(a) & set(b))
    if not keys:
        return {"diff": float("nan"), "ci": [float("nan")] * 2, "p": float("nan"), "n": 0}
    d = np.array([a[k] - b[k] for k in keys])
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = (signs * d[None]).mean(1)
    p = float((np.abs(null) >= abs(d.mean()) - 1e-12).mean())
    return {"diff": float(d.mean()), "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "p": max(p, 1.0 / n_perm), "n": len(d)}


def cluster_bootstrap_auroc(pos, pos_cl, neg, neg_cl, n_boot=1000, seed=0):
    """AUROC with a CI from resampling concepts (both groups resampled jointly)."""
    point = auroc(pos, neg)
    pg, ng = defaultdict(list), defaultdict(list)
    for v, c in zip(pos, pos_cl):
        pg[c].append(v)
    for v, c in zip(neg, neg_cl):
        ng[c].append(v)
    cl = sorted(set(pg) | set(ng))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        s = rng.choice(cl, len(cl))
        P = [v for c in s for v in pg.get(c, [])]
        N = [v for c in s for v in ng.get(c, [])]
        if P and N:
            boots.append(auroc(P, N))
    if not boots:
        return [point, float("nan"), float("nan")]
    return [point, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def holm(pvals: dict) -> dict:
    """Holm-Bonferroni adjusted p-values."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out
