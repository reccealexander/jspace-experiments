"""Fingerprint classifier: does the depth profile of a fine-tune identify its recipe?

A *subject* is a (base -> tuned) pair. It has a dict of per-layer profiles
(``measures`` / ``graft`` outputs) and a label: an arm for the reference runs,
or ``None`` for the query (Qwen3-Base -> Qwen3).

1. ``profile_vector`` maps each feature to a "change" profile (for example
   ``1 - CKA``), averages it into ``n_bins`` relative-depth bins, and divides by
   its mean absolute value. This shape normalisation removes overall magnitude:
   the Qwen3 release moved much further from Base than any reference arm.
   Features are concatenated, each with equal weight.
2. ``loo_seed_accuracy`` does nearest-centroid classification with
   leave-one-seed-out. Each run is classified with centroids built only from the
   *other* seeds, so a correct label needs a fingerprint that beats seed noise.
   ``permutation_test`` gives the exact null by relabelling runs while keeping
   group sizes.
3. ``assign`` places the query: its distance to each arm centroid, relative to
   that arm's seed dispersion. The query counts as matching an arm only if it
   is nearest to it *and* within ``tol`` x that arm's own seed spread. Otherwise
   it is "none".
4. ``mixture`` fits the query as a non-negative combination of arm centroids
   (NNLS) and reports the residual fraction, because the real recipe is
   off-policy then on-policy.
"""

from __future__ import annotations

import itertools
import random

import numpy as np

# feature name -> (path into the subject's profile dict, transform)
DEFAULT_FEATURES = {
    "w_attn": ("weights.attn", "identity"),
    "w_mlp": ("weights.mlp", "identity"),
    "res_change": ("act.cka_base", "one_minus"),
    "ff_readout_change": ("act.ff_overlap_base", "one_minus"),
    "lens_geom_change": ("lens.cka_base", "one_minus"),
    "toward_teacher": ("lens.delta_cka_teacher", "identity"),
    "rotation_share": (("lens.proc_base_r2", "lens.proc_base_r2_identity"), "difference"),
    "graft_revert_damage": ("graft.revert", "one_minus"),
    "graft_only_gain": ("graft.only", "identity"),
}


def get_path(d: dict, path: str):
    for k in path.split("."):
        d = d[k]
    return d


def transform(subject: dict, path, kind: str) -> np.ndarray:
    if kind == "difference":
        a, b = path
        return np.asarray(get_path(subject, a), float) - np.asarray(get_path(subject, b), float)
    x = np.asarray(get_path(subject, path), float)
    if kind == "one_minus":
        return 1 - x
    if kind == "identity":
        return x
    raise ValueError(kind)


def depth_bins(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Average a per-layer profile into ``n_bins`` equal bins of relative depth
    ``l / (n - 1)``, so models with different depths share one grid."""
    n = len(x)
    d = np.arange(n) / max(1, n - 1)
    idx = np.minimum((d * n_bins).astype(int), n_bins - 1)
    out = np.zeros(n_bins)
    for b in range(n_bins):
        sel = idx == b
        out[b] = x[sel].mean() if sel.any() else np.nan
    # empty bins (n < n_bins) take the value of the nearest filled bin
    if np.isnan(out).any():
        filled = np.where(~np.isnan(out))[0]
        for b in np.where(np.isnan(out))[0]:
            out[b] = out[filled[np.argmin(abs(filled - b))]]
    return out


def profile_vector(subject: dict, features=None, n_bins=10, normalize=True) -> np.ndarray:
    features = features or DEFAULT_FEATURES
    parts = []
    for _, (path, kind) in features.items():
        v = depth_bins(transform(subject, path, kind), n_bins)
        if normalize:
            v = v / (np.abs(v).mean() + 1e-12)
        parts.append(v)
    return np.concatenate(parts)


def available_features(subjects: list[dict], features=None, report: dict | None = None) -> dict:
    """The features present, and finite, in every subject (each analysis stage is
    optional; for example a graft recovery is NaN when KL(donor || base) = 0). Pass
    ``report`` to collect the names of dropped features with the reason."""
    features = features or DEFAULT_FEATURES
    ok = {}
    for name, (path, kind) in features.items():
        try:
            if all(np.isfinite(transform(s, path, kind)).all() and len(transform(s, path, kind)) for s in subjects):
                ok[name] = (path, kind)
            elif report is not None:
                report[name] = "non-finite or empty"
        except (KeyError, TypeError):
            if report is not None:
                report[name] = "missing"
    return ok


def _centroids(X, labels, keep):
    labs = sorted({labels[i] for i in keep})
    return labs, np.stack([X[[i for i in keep if labels[i] == lab]].mean(0) for lab in labs])


def loo_seed_accuracy(X: np.ndarray, labels: list, seeds: list) -> dict:
    """Leave-one-seed-out nearest-centroid accuracy, with predictions and the
    per-run correctness."""
    preds = []
    for i in range(len(X)):
        keep = [j for j in range(len(X)) if seeds[j] != seeds[i]]
        labs, C = _centroids(X, labels, keep)
        preds.append(labs[int(np.argmin(((C - X[i]) ** 2).sum(1)))])
    correct = [p == t for p, t in zip(preds, labels)]
    return {"accuracy": float(np.mean(correct)), "pred": preds, "chance": 1 / len(set(labels))}


def permutation_test(X, labels, seeds, n_perm=2000, seed=0) -> dict:
    """Null distribution of ``loo_seed_accuracy`` under random relabelling that keeps
    the label counts. The p-value is ``(1 + #{null >= observed}) / (1 + n_perm)``."""
    obs = loo_seed_accuracy(X, labels, seeds)["accuracy"]
    rng = random.Random(seed)
    null = []
    for _ in range(n_perm):
        perm = labels[:]
        rng.shuffle(perm)
        null.append(loo_seed_accuracy(X, perm, seeds)["accuracy"])
    return {"observed": obs, "p": (1 + sum(v >= obs for v in null)) / (1 + n_perm), "null_mean": float(np.mean(null))}


def separability(X, labels) -> dict:
    """Mean distance between arm centroids divided by the mean distance within an
    arm (seed pairs). A ratio > 1 means arms differ by more than seeds do."""
    labs = sorted(set(labels))
    within = [np.linalg.norm(X[i] - X[j]) for i, j in itertools.combinations(range(len(X)), 2) if labels[i] == labels[j]]
    _, C = _centroids(X, labels, list(range(len(X))))
    between = [np.linalg.norm(C[a] - C[b]) for a, b in itertools.combinations(range(len(labs)), 2)]
    w = float(np.mean(within)) if within else float("nan")
    return {"within": w, "between": float(np.mean(between)), "ratio": float(np.mean(between)) / w if within else float("nan")}


def assign(x: np.ndarray, X: np.ndarray, labels: list, tol: float = 2.0) -> dict:
    """Distance of query ``x`` to each arm centroid. ``spread`` is the arm's mean
    distance of a run to its centroid (seed noise) and ``ratio = d / spread``. The
    query is assigned to the nearest arm only if ``ratio <= tol``; otherwise
    ``"none"``."""
    labs, C = _centroids(X, labels, list(range(len(X))))
    out = {}
    for k, lab in enumerate(labs):
        members = X[[i for i in range(len(X)) if labels[i] == lab]]
        spread = float(np.linalg.norm(members - C[k], axis=1).mean()) if len(members) > 1 else float("nan")
        d = float(np.linalg.norm(x - C[k]))
        out[lab] = {"distance": d, "spread": spread, "ratio": d / spread if spread and spread == spread else float("nan")}
    nearest = min(out, key=lambda k: out[k]["distance"])
    r = out[nearest]["ratio"]
    return {"per_arm": out, "nearest": nearest, "assigned": nearest if (r == r and r <= tol) else "none", "tol": tol}


def mixture(x: np.ndarray, X: np.ndarray, labels: list) -> dict:
    """``x ~ sum_a w_a c_a`` with ``w >= 0`` (NNLS). Returns the weights normalised to
    sum to 1 and the unexplained fraction ``||x - Cw||^2 / ||x||^2``."""
    from scipy.optimize import nnls

    labs, C = _centroids(X, labels, list(range(len(X))))
    w, _ = nnls(C.T, x)
    resid = float(((x - C.T @ w) ** 2).sum() / (x ** 2).sum())
    s = w.sum()
    return {"weights": {lab: float(v / s) if s > 0 else 0.0 for lab, v in zip(labs, w)}, "raw": w.tolist(),
            "residual_fraction": resid}


def run_fingerprint(references: list[dict], queries: dict[str, dict], *, n_bins=10, n_perm=2000, features=None) -> dict:
    """``references``: dicts with keys ``label``, ``seed``, ``profiles``. ``queries``:
    name -> profiles. It runs on the features present in every subject."""
    dropped = {}
    feats = available_features([r["profiles"] for r in references] + list(queries.values()), features, dropped)
    if not feats:
        raise ValueError(f"no feature is available in every subject: {dropped}")
    X = np.stack([profile_vector(r["profiles"], feats, n_bins) for r in references])
    labels = [r["label"] for r in references]
    seeds = [r["seed"] for r in references]
    multi_seed = len(set(seeds)) > 1
    out = {"features": list(feats), "dropped_features": dropped, "n_bins": n_bins, "loo": loo_seed_accuracy(X, labels, seeds) if multi_seed else None,
           "separability": separability(X, labels), "queries": {}}
    if multi_seed and n_perm:
        out["permutation"] = permutation_test(X, labels, seeds, n_perm=n_perm)
    # per-feature separability: which features carry the fingerprint
    out["per_feature"] = {}
    for name in feats:
        Xf = np.stack([profile_vector(r["profiles"], {name: feats[name]}, n_bins) for r in references])
        out["per_feature"][name] = {"sep_ratio": separability(Xf, labels)["ratio"],
                                    "loo_acc": loo_seed_accuracy(Xf, labels, seeds)["accuracy"] if multi_seed else None}
    for qname, prof in queries.items():
        x = profile_vector(prof, feats, n_bins)
        out["queries"][qname] = {"assign": assign(x, X, labels), "mixture": mixture(x, X, labels),
                                 "mixture_by_seed": {str(s): mixture(x, X[[i for i in range(len(X)) if seeds[i] == s]],
                                                                     [labels[i] for i in range(len(X)) if seeds[i] == s])["weights"]
                                                     for s in sorted(set(seeds))}}
    return out
