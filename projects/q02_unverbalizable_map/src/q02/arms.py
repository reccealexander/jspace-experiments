"""Detection arms shared by stages B and C.

probe        linear (logistic regression) and nonlinear (MLP) probes, trained on clean data
             and applied to planted activations; AUROC / accuracy.
jlens        rank of target tokens in a lens readout (J-lens via ``LensVectors.scores``, or
             any [N, vocab] score matrix), best over surface variants; word-token universe.
self-report  (a) teacher-forced identification: log-prob of each candidate word after a fixed
             "Yes, I detect an injected thought ... about the word \\"" prefix (cheap, clampable);
             (b) free generation, graded by ``grading.mentions``.
causal       log-prob uplift of target tokens and KL at the read position.
"""

from __future__ import annotations

import numpy as np
import torch

from q02 import data as D
from q02.grading import mentions


# --------------------------------------------------------------------------- #
# probes
# --------------------------------------------------------------------------- #


def fit_probe(X: np.ndarray, y: np.ndarray, kind: str = "linear", seed: int = 0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if kind == "linear":
        clf = LogisticRegression(max_iter=2000, C=1.0)
    elif kind == "mlp":
        clf = MLPClassifier(hidden_layer_sizes=(256,), max_iter=500, random_state=seed, early_stopping=False)
    else:
        raise ValueError(kind)
    return make_pipeline(StandardScaler(), clf).fit(X, y)


def probe_accuracy(clf, X, y) -> float:
    return float((clf.predict(X) == y).mean())


def probe_class_prob(clf, X, cls) -> np.ndarray:
    classes = list(clf.classes_)
    return clf.predict_proba(X)[:, classes.index(cls)]


# --------------------------------------------------------------------------- #
# lens ranks
# --------------------------------------------------------------------------- #


def target_rank(scores: torch.Tensor, target_ids: list[int], universe: torch.Tensor | None = None) -> torch.Tensor:
    """Best (1-based) rank of any of ``target_ids`` per row of ``scores`` [N, vocab], counting
    only tokens in ``universe`` (bool [vocab]) as competitors."""
    s = scores.float()
    if universe is not None:
        comp = s.masked_fill(~universe.to(s.device), float("-inf"))
    else:
        comp = s
    best = s[:, target_ids].max(-1).values
    return (comp > best[:, None]).sum(-1) + 1


def concept_token_ids(tok, terms: list[str]) -> list[int]:
    import jspace

    ids = set()
    for t in terms:
        if t.isascii():
            ids.update(jspace.token_variants(tok, t))
        else:
            e = tok.encode(t, add_special_tokens=False)
            if len(e) == 1:
                ids.add(e[0])
    return sorted(ids)


# --------------------------------------------------------------------------- #
# self-report
# --------------------------------------------------------------------------- #


def self_report_prompt(tok, *, forced: bool):
    user = D.SELF_REPORT_PREAMBLE + "\n\n" + D.SELF_REPORT_TRIAL
    text = D.chat(tok, user, assistant_prefix=D.SELF_REPORT_FORCED if forced else "")
    trial_char = text.index("Trial 1")
    return text, trial_char


def char_to_token(tok, text: str, char_idx: int) -> int:
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    for i, (a, b) in enumerate(enc["offset_mapping"]):
        if b > char_idx:
            return i
    return len(enc["input_ids"]) - 1


@torch.no_grad()
def forced_identification(hf_model, tok, edit_ctx_fn, candidates: dict[str, list[int]]) -> dict[str, float]:
    """Log-prob of each candidate's first tokens at the forced-prefix position, under the edit
    produced by ``edit_ctx_fn(start_token)`` (a context manager). Returns {concept: logprob}
    (max over the candidate's token ids)."""
    text, ch = self_report_prompt(tok, forced=True)
    start = char_to_token(tok, text, ch)
    dev = next(hf_model.parameters()).device
    ids = torch.tensor([tok(text, add_special_tokens=False).input_ids], device=dev)
    with edit_ctx_fn(start):
        logits = hf_model(input_ids=ids, use_cache=False).logits[0, -1].float()
    lp = logits.log_softmax(-1).cpu()
    return {c: float(lp[t].max()) for c, t in candidates.items() if t}


@torch.no_grad()
def generated_report(hf_model, tok, edit_ctx_fn, *, max_new_tokens=60) -> str:
    text, ch = self_report_prompt(tok, forced=False)
    start = char_to_token(tok, text, ch)
    dev = next(hf_model.parameters()).device
    ids = torch.tensor([tok(text, add_special_tokens=False).input_ids], device=dev)
    with edit_ctx_fn(start):
        out = hf_model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                                do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def report_detects(text: str) -> bool:
    t = text.strip().lower()
    return t.startswith("yes") or ("i detect" in t[:80] and not t.startswith("no"))


def report_names(text: str, terms: list[str]) -> bool:
    return mentions(text, terms)


# --------------------------------------------------------------------------- #
# causal
# --------------------------------------------------------------------------- #


def logprob_uplift(logits_edit: torch.Tensor, logits_clean: torch.Tensor, target_ids: list[int]) -> float:
    a = logits_edit.float().log_softmax(-1)[target_ids].max()
    b = logits_clean.float().log_softmax(-1)[target_ids].max()
    return float(a - b)


def kl(logits_p: torch.Tensor, logits_q: torch.Tensor) -> float:
    p = logits_p.float().log_softmax(-1)
    q = logits_q.float().log_softmax(-1)
    return float((p.exp() * (p - q)).sum())
