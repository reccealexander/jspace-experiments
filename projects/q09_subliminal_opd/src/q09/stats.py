"""Statistics used in PLAN.md: paired item bootstrap within a run, seed-level
tests across runs, ratio CIs, Holm correction."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats as sps


def paired_bootstrap(a, b, n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean of (a - b) over paired items with a percentile 95% CI."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return {"mean": float(d.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
            "p_two_sided": float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))), "n": int(len(d))}


def ratio_bootstrap(num_a, num_b, den_a, den_b, n_boot: int = 2000, seed: int = 0) -> dict:
    """(mean(num_a - num_b)) / (mean(den_a - den_b)) over paired items, percentile CI.
    Used for 'fraction of trait recovered by a graft' and 'transfer ratio'."""
    na, nb, da, db = (np.asarray(x, float) for x in (num_a, num_b, den_a, den_b))
    rng = np.random.default_rng(seed)
    n = len(na)
    idx = rng.integers(0, n, (n_boot, n))
    num = (na[idx] - nb[idx]).mean(1)
    den = (da[idx] - db[idx]).mean(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = num / den
    point = float((na - nb).mean() / (da - db).mean()) if abs((da - db).mean()) > 1e-12 else float("nan")
    r = r[np.isfinite(r)]
    return {"ratio": point, "lo": float(np.percentile(r, 2.5)) if len(r) else float("nan"),
            "hi": float(np.percentile(r, 97.5)) if len(r) else float("nan")}


def seed_test(x, y) -> dict:
    """Run-level comparison (one value per seed): Welch t and exact permutation p."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    out = {"mean_x": float(x.mean()), "mean_y": float(y.mean()), "diff": float(x.mean() - y.mean()),
           "n_x": int(len(x)), "n_y": int(len(y))}
    if len(x) >= 2 and len(y) >= 2:
        t = sps.ttest_ind(x, y, equal_var=False)
        out["welch_t"], out["welch_p"] = float(t.statistic), float(t.pvalue)
        r = sps.permutation_test((x, y), lambda a, b: a.mean() - b.mean(), permutation_type="independent",
                                 n_resamples=10000, alternative="two-sided", random_state=0)
        out["perm_p"] = float(r.pvalue)
    return out


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


def mean_ci(x) -> dict:
    x = np.asarray(x, float)
    if len(x) < 2:
        return {"mean": float(x.mean()) if len(x) else float("nan"), "lo": float("nan"), "hi": float("nan")}
    se = x.std(ddof=1) / math.sqrt(len(x))
    t = sps.t.ppf(0.975, len(x) - 1)
    return {"mean": float(x.mean()), "lo": float(x.mean() - t * se), "hi": float(x.mean() + t * se)}
