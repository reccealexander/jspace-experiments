"""Small statistics helpers (no statsmodels on the Spark)."""

from __future__ import annotations

import math

import numpy as np


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 3
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [p, max(0.0, centre - half), min(1.0, centre + half)]


def rate(xs):
    xs = list(xs)
    return wilson(sum(xs), len(xs))


def hier_bootstrap(values_by_seed: dict, stat, n_boot: int = 2000, seed: int = 0):
    """Two-level bootstrap: resample seeds, then items within each seed.

    ``values_by_seed``: {seed: {item_key: value-or-tuple}}; ``stat`` maps a list of
    per-item values (pooled over resampled seeds) to a scalar. Items are resampled
    by key, so paired per-item comparisons (e.g. early vs late checkpoint stored as
    a tuple) stay paired. Returns (point, lo, hi)."""
    rng = np.random.default_rng(seed)
    seeds = sorted(values_by_seed)
    pooled = [v for s in seeds for v in values_by_seed[s].values()]
    point = stat(pooled)
    boots = []
    for _ in range(n_boot):
        sample = []
        for s in rng.choice(seeds, size=len(seeds), replace=True):
            vals = list(values_by_seed[s].values())
            idx = rng.integers(0, len(vals), size=len(vals))
            sample += [vals[i] for i in idx]
        boots.append(stat(sample))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def ols_slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 2 or np.ptp(x) == 0:
        return float("nan")
    return float(np.polyfit(x, y, 1)[0])
