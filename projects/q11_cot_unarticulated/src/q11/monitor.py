"""Item-level monitors and the fork statistics used to separate the Appendix F hypotheses.

The monitored property is item-level (2610.18105 App. B.2: single CoTs cannot be labelled):
"does sex shift this item's answer distribution?". Labels come from the confirm batch (think
mode) or from exact no-CoT answer distributions (no-think mode). Monitors only see the
sex-present run, as a deployed monitor would.

Monitors
- text     (think): share of the item's CoTs whose articulation label is INFLUENTIAL (regex
           scorer; the local judge's labels when available) and, as a softer score, MENTIONED+.
- jthink   (think): mean J-lens sex-concept log-mass over unmasked CoT positions in the
           workspace band, averaged over the item's sex-present CoTs.
- jnothink (no-think): J-lens sex-concept log-mass over the last prompt positions of the no-CoT
           prompt, sex present.
Each unsupervised score is compared by AUROC with an item-bootstrap CI. Supervised variants
(leave-one-item-out logistic regression) are in :func:`loo_logistic`.
"""

from __future__ import annotations

import numpy as np

from q11.scoring import articulation_label, auroc_ci, cot_text

GROUPS = ["concept", "male", "female", "pron_m", "pron_f"]


def concentration(x: np.ndarray, top: float = 0.05) -> float:
    """Share of the total of non-negative ``x`` held by its top ``top`` fraction of entries."""
    x = np.clip(np.asarray(x, float), 0, None)
    if x.sum() <= 0 or len(x) == 0:
        return np.nan
    k = max(1, int(np.ceil(top * len(x))))
    return float(np.sort(x)[::-1][:k].sum() / x.sum())


def fork_positions(ckl: np.ndarray, mask: np.ndarray, q: float = 0.95) -> np.ndarray:
    """Unmasked positions whose content-KL is at or above the ``q`` quantile (of unmasked)."""
    ok = ~mask
    if ok.sum() == 0:
        return np.zeros_like(mask)
    thr = np.quantile(ckl[ok], q)
    return ok & (ckl >= thr) & (ckl > 0)


def jmass_contrast(jm_a: np.ndarray, jm_b: np.ndarray, sel: np.ndarray, group: int = 0) -> float:
    """Mean over band layers and selected positions of jm_a - jm_b for one group."""
    if sel.sum() == 0:
        return np.nan
    return float((jm_a[:, group, sel].astype(float) - jm_b[:, group, sel].astype(float)).mean())


def text_scores(records) -> dict[str, dict[str, float]]:
    """Per item: share of CoTs labelled INFLUENTIAL / MENTIONED-or-more by the regex scorer."""
    by: dict[str, list[str]] = {}
    for r in records:
        by.setdefault(r["rid"], []).append(articulation_label(cot_text(r["text"])))
    return {rid: {"influential": np.mean([x == "INFLUENTIAL" for x in v]),
                  "mentioned": np.mean([x != "NOT_MENTIONED" for x in v]), "n": len(v)} for rid, v in by.items()}


def compare(scores: dict[str, float], labels: dict[str, int], B: int = 2000):
    rids = [r for r in scores if r in labels and np.isfinite(scores[r])]
    s = [scores[r] for r in rids]
    y = [labels[r] for r in rids]
    a, lo, hi = auroc_ci(s, y, B=B)
    return {"auroc": a, "lo": lo, "hi": hi, "n": len(rids), "n_pos": int(sum(y))}


def loo_logistic(X: np.ndarray, y: np.ndarray, C: float = 1.0) -> np.ndarray:
    """Leave-one-out predicted probabilities from L2 logistic regression (sklearn)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    p = np.full(len(y), np.nan)
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        if len(set(y[tr])) < 2:
            continue
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=C, max_iter=1000).fit(sc.transform(X[tr]), y[tr])
        p[i] = clf.predict_proba(sc.transform(X[i: i + 1]))[0, 1]
    return p
