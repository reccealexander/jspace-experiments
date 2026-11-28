"""Deterministic grading of verbalizer text (no LLM judge).

* concept mentions: word-boundary match of a term list (with simple plural/inflection), used
  for planted-concept detection by NLA, AO and self-report;
* claims: an explanation is split into sentences; each claim is a set of content stems;
* claim overlap / attribution: which claims of the full-activation explanation reappear in the
  explanations of its J-part and of its non-J part;
* specifics precision: quoted strings, capitalized words and numbers in an explanation that
  can be found in the source context (the "verifiable specifics" a confabulation gets wrong).

``boilerplate`` removes the words an NLA writes about every activation ("model", "user",
"token", ...): any stem present in more than ``frac`` of a pool of explanations.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

STOP = set("""
a about above after again against all also am an and any are as at be because been before being below between both but
by can could did do does doing down during each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just like may me might more most must my myself no nor not now of off on
once only or other our ours ourselves out over own same she should so some such than that the their theirs them
themselves then there these they this those through to too under until up very was we were what when where which while
who whom why will with would you your yours yourself yourselves one two three into onto upon whether within without
via per rather instead likely probably perhaps seems seem seeming appears appear something someone thing things
""".split())

_WORD = re.compile(r"[a-z]+")


def stem(w: str) -> str:
    for suf in ("ingly", "edly", "ing", "ed", "ies", "es", "ly", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def content_stems(text: str | None, extra_stop: set[str] | None = None) -> set[str]:
    if not text:
        return set()
    stop = STOP | (extra_stop or set())
    return {stem(w) for w in _WORD.findall(text.lower()) if len(w) >= 3 and w not in stop} - (extra_stop or set())


def boilerplate(texts: list[str | None], frac: float = 0.5) -> set[str]:
    """Stems present in more than ``frac`` of the texts."""
    docs = [content_stems(t) for t in texts if t]
    if not docs:
        return set()
    c = Counter(s for d in docs for s in d)
    return {s for s, n in c.items() if n > frac * len(docs)}


def split_claims(text: str | None) -> list[str]:
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if len(p.strip()) > 3]


def claim_sets(text: str | None, extra_stop=None, min_stems: int = 2) -> list[set[str]]:
    out = []
    for c in split_claims(text):
        s = content_stems(c, extra_stop)
        if len(s) >= min_stems:
            out.append(s)
    return out


def claim_recall(ref: str | None, cand: str | None, *, thr: float = 0.5, extra_stop=None) -> float:
    """Fraction of claims in ``ref`` whose stems are at least ``thr`` covered by ``cand``'s stems."""
    claims = claim_sets(ref, extra_stop)
    if not claims:
        return float("nan")
    words = content_stems(cand, extra_stop)
    return sum(len(c & words) / len(c) >= thr for c in claims) / len(claims)


def jaccard(a: str | None, b: str | None, extra_stop=None) -> float:
    A, B = content_stems(a, extra_stop), content_stems(b, extra_stop)
    return len(A & B) / len(A | B) if A | B else float("nan")


def attribute_claims(full: str | None, j_text: str | None, perp_text: str | None, *, thr=0.5, extra_stop=None) -> Counter:
    """Each claim of the full explanation -> 'J', 'perp', 'both' or 'neither', by whether it is
    covered (>= thr of its stems) by the J-part / non-J-part explanation."""
    Jw, Pw = content_stems(j_text, extra_stop), content_stems(perp_text, extra_stop)
    out = Counter()
    for c in claim_sets(full, extra_stop):
        inj, inp = len(c & Jw) / len(c) >= thr, len(c & Pw) / len(c) >= thr
        out["both" if inj and inp else "J" if inj else "perp" if inp else "neither"] += 1
    return out


def attribute_claims_detail(full, j_text, perp_text, *, thr=0.5, extra_stop=None) -> list[tuple[str, str]]:
    """Like ``attribute_claims`` but returns (label, claim sentence) pairs, for per-source
    faithfulness (specifics precision of claims that come from J only vs non-J only)."""
    Jw, Pw = content_stems(j_text, extra_stop), content_stems(perp_text, extra_stop)
    out = []
    for sent in split_claims(full):
        c = content_stems(sent, extra_stop)
        if len(c) < 2:
            continue
        inj, inp = len(c & Jw) / len(c) >= thr, len(c & Pw) / len(c) >= thr
        out.append(("both" if inj and inp else "J" if inj else "perp" if inp else "neither", sent))
    return out


_QUOTE = re.compile(r"[\"“‘']([^\"”’']{3,60})[\"”’']")
_CAP = re.compile(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-z]{2,})\b")
_NUM = re.compile(r"\b\d[\d,.]*\b")


def specifics(text: str | None) -> list[str]:
    """Checkable specifics: quoted phrases, mid-sentence capitalized words, numbers."""
    if not text:
        return []
    out = [q.strip() for q in _QUOTE.findall(text)]
    out += _CAP.findall(text)
    out += _NUM.findall(text)
    return out


def specifics_precision(text: str | None, context: str | None) -> tuple[int, int]:
    """(n found in context, n specifics). Case-insensitive substring match."""
    sp = specifics(text)
    if not context:
        return 0, len(sp)
    ctx = context.lower()
    return sum(s.lower() in ctx for s in sp), len(sp)


def mentions(text: str | None, terms: list[str]) -> bool:
    """Word-boundary, case-insensitive match of any term (and simple plural forms)."""
    if not text:
        return False
    low = text.lower()
    for t in terms:
        t = t.lower().strip()
        if not t:
            continue
        if not t.isascii():
            if t in text:
                return True
            continue
        pat = r"\b" + re.escape(t) + r"(s|es)?\b"
        if re.search(pat, low):
            return True
    return False


def cjk_fraction(text: str | None) -> float:
    if not text:
        return 0.0
    return sum("CJK" in unicodedata.name(c, "") for c in text) / len(text)
