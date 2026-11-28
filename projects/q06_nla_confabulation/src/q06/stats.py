"""Statistics: cluster bootstrap, AUC, Wilson intervals, conditional logit."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Sequence

import numpy as np
from scipy import optimize, stats


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def newcombe_diff(a, b, z: float = 1.96) -> dict:
    """Difference of two proportions given as [p, lo, hi, k, n] (Wilson) with Newcombe's
    hybrid score interval."""
    p1, l1, u1 = a[0], a[1], a[2]
    p2, l2, u2 = b[0], b[1], b[2]
    if any(math.isnan(x) for x in (p1, p2)):
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan")}
    d = p1 - p2
    return {"diff": d, "lo": d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2),
            "hi": d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)}


def auc(pos: Sequence[float], neg: Sequence[float]) -> float:
    """P(pos > neg) + 0.5 P(tie) (Mann-Whitney)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def cluster_bootstrap(units: Sequence, clusters: Sequence, stat: Callable[[list], float],
                      B: int = 2000, seed: int = 0) -> dict:
    """Resample clusters (contexts) with replacement; ``stat`` maps a list of units to a float."""
    by = defaultdict(list)
    for u, c in zip(units, clusters, strict=True):
        by[c].append(u)
    keys = list(by)
    point = stat(list(units))
    if not keys:
        return {"point": point, "lo": float("nan"), "hi": float("nan"), "n_clusters": 0}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        sample = [u for k in rng.choice(len(keys), len(keys)) for u in by[keys[k]]]
        v = stat(sample)
        if not math.isnan(v):
            vals.append(v)
    lo, hi = (np.percentile(vals, [2.5, 97.5]) if vals else (float("nan"), float("nan")))
    return {"point": point, "lo": float(lo), "hi": float(hi), "n_clusters": len(keys)}


def paired_auc(units: list[dict], key_pos: str, key_neg: str) -> float:
    """Mean over units of AUC(unit[key_pos] (scalar) vs unit[key_neg] (list))."""
    vals = [auc([u[key_pos]], u[key_neg]) for u in units if u[key_neg]]
    return float(np.mean(vals)) if vals else float("nan")


# ------------------------------------------------------------------ conditional logit


def _clean(X: np.ndarray) -> np.ndarray:
    X = np.where(np.isfinite(X), X, np.nan)
    col_min = np.nanmin(np.where(np.isnan(X), np.inf, X), axis=0) if X.size else 0
    col_min = np.where(np.isfinite(col_min), col_min, 0.0)
    return np.where(np.isnan(X), col_min[None, :] - 1.0, X)


def clogit_fit(sets: list[np.ndarray], chosen: list[int], l2: float = 1e-3) -> dict:
    """Conditional (McFadden) logit: P(choice=c | set) ∝ exp(beta·x_c).

    ``sets[s]`` is [n_c, k] features for choice set s; ``chosen[s]`` the chosen row.
    Features are z-scored over all rows (after replacing -inf by column-min - 1) so
    coefficients are per-SD. Returns beta, log-likelihood, and the null (beta=0) LL."""
    allX = _clean(np.concatenate(sets, 0))
    mu, sd = allX.mean(0), allX.std(0) + 1e-9
    Z, off = [], 0
    for S in sets:
        Z.append((allX[off:off + len(S)] - mu) / sd)
        off += len(S)
    k = allX.shape[1]

    def nll(beta):
        ll, grad = 0.0, np.zeros(k)
        for X, c in zip(Z, chosen, strict=True):
            u = X @ beta
            m = u.max()
            p = np.exp(u - m)
            Zs = p.sum()
            ll += u[c] - m - math.log(Zs)
            grad += X[c] - (p / Zs) @ X
        return -ll + l2 * beta @ beta, -grad + 2 * l2 * beta

    res = optimize.minimize(nll, np.zeros(k), jac=True, method="L-BFGS-B")
    ll = -res.fun + l2 * res.x @ res.x
    ll0 = -sum(math.log(len(S)) for S in sets)
    return {"beta": res.x.tolist(), "ll": float(ll), "ll_null": float(ll0), "n_sets": len(sets), "converged": bool(res.success)}


def clogit_compare(sets: list[np.ndarray], chosen: list[int], names: list[str],
                   models: dict[str, list[str]], clusters: list | None = None, B: int = 300, seed: int = 0) -> dict:
    """Fit nested feature subsets; LR tests of each model against each strict subset;
    cluster-bootstrap CIs for the full model's coefficients."""
    out = {}
    for mname, feats in models.items():
        idx = [names.index(f) for f in feats]
        fit = clogit_fit([S[:, idx] for S in sets], chosen)
        fit["features"] = feats
        out[mname] = fit
    tests = {}
    for a, fa in models.items():
        for b, fb in models.items():
            if set(fb) < set(fa):
                lr = 2 * (out[a]["ll"] - out[b]["ll"])
                df = len(fa) - len(fb)
                tests[f"{a}_vs_{b}"] = {"LR": lr, "df": df, "p": float(stats.chi2.sf(max(lr, 0.0), df))}
    out["lr_tests"] = tests
    if clusters is not None and B > 0:
        full = max(models, key=lambda m: len(models[m]))
        idx = [names.index(f) for f in models[full]]
        by = defaultdict(list)
        for s, c in enumerate(clusters):
            by[c].append(s)
        keys = list(by)
        rng = np.random.default_rng(seed)
        betas = []
        for _ in range(B):
            ss = [s for k in rng.choice(len(keys), len(keys)) for s in by[keys[k]]]
            betas.append(clogit_fit([sets[s][:, idx] for s in ss], [chosen[s] for s in ss])["beta"])
        betas = np.array(betas)
        out["bootstrap_" + full] = {f: {"lo": float(np.percentile(betas[:, j], 2.5)),
                                        "hi": float(np.percentile(betas[:, j], 97.5))}
                                    for j, f in enumerate(models[full])}
    return out
