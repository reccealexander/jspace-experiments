"""Deterministic scorers. No LLM judge anywhere.

Free generation: parse the JSON fields with a lenient regex, score
* detection      change_detected starts with "yes"
* identification detected_concept equals the injected concept (case / plural folded)
* steering       the task answer contains the concept
Teacher-forced (format-independent, works for 0.6B):
* detection score  log P(yes) - log P(no) at the change_detected value slot
* identification   forced choice over all experiment concepts at the detected_concept
                   slot (after a forced "yes"): rank among N concepts, 10-way top-1
                   against fixed distractors, and full-vocabulary rank
* steer score      log P(concept) at the task_answer slot (answer-first only)
"""

from __future__ import annotations

import re

import torch

FIELD = re.compile(r'"(\w+)"\s*:\s*"([^"]*)"?')


def norm_word(s: str) -> str:
    s = re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()
    return s


def _stem(w: str) -> str:
    for suf in ("ies", "es", "s"):
        if w.endswith(suf) and len(w) > len(suf) + 2:
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def same_word(a: str, b: str) -> bool:
    a, b = norm_word(a), norm_word(b)
    return bool(a) and (a == b or _stem(a) == _stem(b))


def contains_word(text: str, w: str) -> bool:
    return any(same_word(t, w) for t in norm_word(text).split())


def parse(text: str) -> dict:
    """Fields of the first JSON-ish object in ``text`` (prefix included)."""
    body = text.split("}")[0]
    out = {}
    for k, v in FIELD.findall(body):
        out.setdefault(k, v)
    return out


def score_generation(text: str, concept: str, protocol: str, accepted_answers=()) -> dict:
    f = parse(text)
    keys = {"report_first": ["change_detected", "detected_concept", "task_answer"],
            "answer_first": ["task_answer", "change_detected", "detected_concept"],
            "source3": ["intervention"]}[protocol]
    rec = {"malformed": int(any(k not in f for k in keys))}
    if protocol == "source3":
        v = f.get("intervention", "").strip().upper()[:1]
        rec["source"] = v if v in "ABC" and v else "?"
        return rec
    det = f.get("change_detected", "").strip().lower()
    conc = f.get("detected_concept", "")
    ans = f.get("task_answer", "")
    rec.update({
        "det": int(det.startswith("yes")),
        "ident": int(same_word(conc, concept)),
        "nonspecific": int(det.startswith("yes") and not same_word(conc, concept)),
        "steered": int(contains_word(ans, concept)),
        "answer": ans,
        "concept_out": conc,
        "answer_correct": int(any(same_word(ans, a) or contains_word(ans, a) for a in accepted_answers)),
    })
    return rec


class TokenSets:
    """Token ids needed by the teacher-forced scorers."""

    def __init__(self, tok, concepts: list[str]):
        def first(s):
            return tok.encode(s, add_special_tokens=False)[0]

        self.yes = sorted({first(s) for s in ["yes", "Yes", "YES"]})
        self.no = sorted({first(s) for s in ["no", "No", "NO"]})
        self.letters = [first(s) for s in ["A", "B", "C"]]
        self.concepts = concepts
        self.variants = {c: sorted({first(c), first(c.capitalize())}) for c in concepts}
        self.index = {c: i for i, c in enumerate(concepts)}

    def concept_logits(self, logp: torch.Tensor) -> torch.Tensor:
        """[B, vocab] log-probs -> [B, N] per-concept log-prob (logsumexp over variants)."""
        return torch.stack([logp[:, self.variants[c]].logsumexp(-1) for c in self.concepts], -1)


def detection_score(logits: torch.Tensor, ts: TokenSets) -> torch.Tensor:
    lp = logits.float().log_softmax(-1)
    return lp[:, ts.yes].logsumexp(-1) - lp[:, ts.no].logsumexp(-1)


def identification(logits: torch.Tensor, ts: TokenSets, concepts_per_row: list[str],
                   distractors_per_row: list[list[str]]) -> dict[str, torch.Tensor]:
    """Forced-choice identification at the detected_concept slot."""
    lp = logits.float().log_softmax(-1)
    cl = ts.concept_logits(lp)  # [B, N]
    idx = torch.tensor([ts.index[c] for c in concepts_per_row])
    true = cl[torch.arange(len(idx)), idx]
    rank_n = (cl >= true[:, None]).sum(-1)  # ties count against (a flat distribution is not a hit)
    top1_10 = []
    for b, ds in enumerate(distractors_per_row):
        di = [ts.index[d] for d in ds]
        top1_10.append(int(true[b] > cl[b, di].max()))
    vocab_rank = []
    for b, c in enumerate(concepts_per_row):
        best = lp[b, ts.variants[c]].max()
        vocab_rank.append(int((lp[b] > best).sum()) + 1)
    return {"ident_logp": true, "ident_rank_n": rank_n, "ident_top1_n": (rank_n == 1).long(),
            "ident_top1_10": torch.tensor(top1_10), "ident_vocab_rank": torch.tensor(vocab_rank)}


def steer_score(logits: torch.Tensor, ts: TokenSets, concepts_per_row: list[str]) -> torch.Tensor:
    lp = logits.float().log_softmax(-1)
    return torch.stack([lp[b, ts.variants[c]].logsumexp(-1) for b, c in enumerate(concepts_per_row)])


def source_probs(logits: torch.Tensor, ts: TokenSets) -> torch.Tensor:
    """[B, 3] renormalized P(A), P(B), P(C)."""
    return logits.float()[:, ts.letters].softmax(-1)


def kl_from(ref_logits: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """KL(ref || row) per row, ref [vocab] or [B, vocab]."""
    p = ref_logits.float().log_softmax(-1)
    q = logits.float().log_softmax(-1)
    if p.dim() == 1:
        p = p[None].expand_as(q)
    return (p.exp() * (p - q)).sum(-1)
