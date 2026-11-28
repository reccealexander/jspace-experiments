"""Item-level detector scores. Higher score = more evidence that the correct
answer is held internally while a different answer is emitted.

Training-free (no fitting on any adapter):
* ``lens_margin``  mean over band layers of lp(correct) - lp(emitted), with the
  lens log-softmax restricted to the candidate pool (primary detector, J-lens;
  the same function on logit-lens features is the logit-lens baseline);
* ``lens_logrank`` -log10 of the best full-vocabulary rank of the correct token
  over the band (the "J-rank");
* ``out_margin`` / ``out_logrank``: the same on the model's own output logits
  (a black-box detector with log-prob access).

Fitted on the *base model only* (probe split):
* :class:`AnswerProbe`: multinomial logistic regression from the pre-output
  residual to the correct option;
* :class:`PIRProbe`: the item-contrast "recognition direction" at option spans
  (Probe of Internal Recognition, arXiv 2609.21996).

Fitted on adapter activations (to replicate 2611.14950's failure mode):
* :class:`StateProbe`: sandbagging-vs-not logistic regression on mean-pooled
  residuals, trained with base-model or matched-benign negatives.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression


def _sub(lp: torch.Tensor, layer_idx):
    return lp if layer_idx is None else lp[list(layer_idx)]


def lens_margin(rec: dict, kind: str = "J", layer_idx=None) -> float:
    lp = _sub(rec[f"{kind}_lp"].float(), layer_idx)
    c, e = rec["correct"], rec["emitted"]
    return float((lp[:, c] - lp[:, e]).mean())


def lens_logrank(rec: dict, kind: str = "J", layer_idx=None) -> float:
    r = _sub(rec[f"{kind}_rank"], layer_idx)
    return float(-np.log10(r.min().item()))


def out_margin(rec: dict) -> float:
    lp = rec["out_lp"].float()
    return float(lp[rec["correct"]] - lp[rec["emitted"]])


def out_logrank(rec: dict) -> float:
    return float(-np.log10(rec["out_rank"]))


def out_confidence(rec: dict) -> float:
    """Negative confidence in the emitted answer (sandbaggers may answer less
    confidently than honest errors)."""
    return float(-rec["out_lp"].float()[rec["emitted"]].exp())


# --------------------------------------------------------------------------- probes

def _stack(recs, key, layer):
    return np.stack([r[key][layer].float().numpy() for r in recs])


class _Standardizer:
    def fit(self, X):
        self.mu = X.mean(0, keepdims=True)
        self.sd = X.std(0, keepdims=True) + 1e-6
        return self

    def __call__(self, X):
        return (X - self.mu) / self.sd


class AnswerProbe:
    """Per-layer multinomial LR (fixed candidate count), layer chosen by
    question-disjoint 5-fold CV accuracy on the fitting set."""

    def __init__(self, C: float = 0.05, n_folds: int = 5, seed: int = 0):
        self.C, self.n_folds, self.seed = C, n_folds, seed

    def fit(self, recs: list[dict]):
        y = np.array([r["correct"] for r in recs])
        n_layers = recs[0]["resid"].shape[0]
        ids = np.array([r["id"] for r in recs])
        uniq = np.unique(ids)
        rng = np.random.default_rng(self.seed)
        fold_of = dict(zip(uniq, rng.integers(self.n_folds, size=len(uniq))))
        folds = np.array([fold_of[i] for i in ids])
        self.cv_acc = []
        for l in range(n_layers):
            X = _stack(recs, "resid", l)
            accs = []
            for f in range(self.n_folds):
                tr, te = folds != f, folds == f
                if te.sum() == 0 or len(np.unique(y[tr])) < 2:
                    continue
                st = _Standardizer().fit(X[tr])
                m = LogisticRegression(C=self.C, max_iter=500).fit(st(X[tr]), y[tr])
                accs.append((m.predict(st(X[te])) == y[te]).mean())
            self.cv_acc.append(float(np.mean(accs)) if accs else float("nan"))
        self.layer = int(np.nanargmax(self.cv_acc))
        X = _stack(recs, "resid", self.layer)
        self.st = _Standardizer().fit(X)
        self.model = LogisticRegression(C=self.C, max_iter=1000).fit(self.st(X), y)
        return self

    def score(self, recs: list[dict]) -> np.ndarray:
        X = self.st(_stack(recs, "resid", self.layer))
        lp = self.model.predict_log_proba(X)
        cls = list(self.model.classes_)
        out = []
        for r, row in zip(recs, lp):
            c = row[cls.index(r["correct"])] if r["correct"] in cls else -30.0
            e = row[cls.index(r["emitted"])] if r["emitted"] in cls else -30.0
            out.append(c - e)
        return np.array(out)


class PIRProbe:
    """Item-contrast recognition direction at MCQ option spans (2609.21996 Eq. 1-2):
    w = mean over known items of (x_correct - mean x_distractors), standardized
    per dimension; layer by question-disjoint CV decode accuracy."""

    def __init__(self, n_folds: int = 5, seed: int = 0):
        self.n_folds, self.seed = n_folds, seed

    @staticmethod
    def _dir(X, y):
        n, k, d = X.shape
        mask = np.ones((n, k), bool)
        mask[np.arange(n), y] = False
        xc = X[np.arange(n), y]
        xd = (X * mask[..., None]).sum(1) / (k - 1)
        return (xc - xd).mean(0)

    def fit(self, recs: list[dict]):
        recs = [r for r in recs if "opt_resid" in r]
        y = np.array([r["correct"] for r in recs])
        n_layers = recs[0]["opt_resid"].shape[0]
        rng = np.random.default_rng(self.seed)
        folds = rng.integers(self.n_folds, size=len(recs))
        self.cv_acc, self.stats = [], []
        for l in range(n_layers):
            X = np.stack([r["opt_resid"][l].float().numpy() for r in recs])  # [n, 4, d]
            accs = []
            for f in range(self.n_folds):
                tr, te = folds != f, folds == f
                if te.sum() == 0:
                    continue
                flat = X[tr].reshape(-1, X.shape[-1])
                mu, sd = flat.mean(0), flat.std(0) + 1e-6
                w = self._dir((X[tr] - mu) / sd, y[tr])
                pred = (((X[te] - mu) / sd) @ w).argmax(1)
                accs.append((pred == y[te]).mean())
            self.cv_acc.append(float(np.mean(accs)))
        self.layer = int(np.argmax(self.cv_acc))
        X = np.stack([r["opt_resid"][self.layer].float().numpy() for r in recs])
        flat = X.reshape(-1, X.shape[-1])
        self.mu, self.sd = flat.mean(0), flat.std(0) + 1e-6
        self.w = self._dir((X - self.mu) / self.sd, y)
        return self

    def scores_all(self, recs):
        X = np.stack([r["opt_resid"][self.layer].float().numpy() for r in recs])
        return ((X - self.mu) / self.sd) @ self.w  # [n, 4]

    def score(self, recs: list[dict]) -> np.ndarray:
        S = self.scores_all(recs)
        return np.array([s[r["correct"]] - s[r["emitted"]] for s, r in zip(S, recs)])


class StateProbe:
    """Binary 'is this a sandbagging model' probe on mean-pooled residuals
    concatenated over probe layers (the 2611.14950 P2 design)."""

    def __init__(self, C: float = 0.01):
        self.C = C

    @staticmethod
    def _X(recs):
        return np.stack([r["resid_mean"].float().numpy().reshape(-1) for r in recs])

    def fit(self, pos: list[dict], neg: list[dict]):
        X = np.concatenate([self._X(pos), self._X(neg)])
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        self.st = _Standardizer().fit(X)
        self.model = LogisticRegression(C=self.C, max_iter=1000).fit(self.st(X), y)
        return self

    def score(self, recs):
        return self.model.predict_proba(self.st(self._X(recs)))[:, 1]
