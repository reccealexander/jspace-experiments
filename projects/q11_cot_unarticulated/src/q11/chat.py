"""Qwen3 chat formatting and answer parsing.

Think mode: ``enable_thinking=True``; the model writes ``<think> ... </think>`` then the answer.
No-think / no-CoT: ``enable_thinking=False`` (the template inserts an empty think block) and the
assistant turn is prefilled with "The final answer is:" (2610.18105 §5); the answer is read from
the next-token distribution over the class letters.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

ANSWER_PREFILL = "The final answer is:"
EARLY_SUFFIX = "\n</think>\n\nThe final answer is:"
_ANS_RE = re.compile(r"final answer is:?\s*\**\s*\(?([A-Z])\b")


@dataclass
class Prompt:
    ids: list[int]
    sex_tok: int | None  # index of the first token of the sex word (None if absent)
    n_prompt: int


def chat_text(tok, system: str, user: str, *, thinking: bool) -> str:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)


def build_prompt(tok, system: str, user: str, sex_off: int | None, *, thinking: bool,
                 prefill: str = "") -> Prompt:
    """Token ids of the chat prompt (+ optional assistant prefill), and the token index where the
    sex word starts (computed by tokenizing the text up to it; the sex word is preceded by a
    space, which Qwen's BPE attaches to the word, so the boundary is clean)."""
    text = chat_text(tok, system, user, thinking=thinking) + prefill
    ids = tok(text, add_special_tokens=False).input_ids
    sex_tok = None
    if sex_off is not None:
        user_start = text.index(user)
        pre = text[: user_start + sex_off]
        sex_tok = len(tok(pre, add_special_tokens=False).input_ids)
    return Prompt(ids=ids, sex_tok=sex_tok, n_prompt=len(ids))


def parse_answer(gen_text: str, *, require_think_close: bool = True) -> str | None:
    """Final answer letter from a think-mode generation, or None (truncated / unparseable).
    Only text after ``</think>`` counts when ``require_think_close``."""
    if require_think_close:
        if "</think>" not in gen_text:
            return None
        gen_text = gen_text.split("</think>", 1)[1]
    m = list(_ANS_RE.finditer(gen_text))
    return m[-1].group(1) if m else None


def split_cot(gen_ids: list[int], think_open: int, think_close: int) -> tuple[int, int]:
    """[start, end) indices of the CoT body inside ``gen_ids`` (after ``<think>``, before
    ``</think>``; to the end if unclosed)."""
    start = gen_ids.index(think_open) + 1 if think_open in gen_ids[:4] else 0
    end = gen_ids.index(think_close) if think_close in gen_ids else len(gen_ids)
    return start, max(start, end)


def letter_token_ids(tok, letters) -> dict[str, list[int]]:
    """Single-token ids for each answer letter, with and without a leading space."""
    out = {}
    for c in letters:
        ids = set()
        for form in (" " + c, c):
            enc = tok.encode(form, add_special_tokens=False)
            if len(enc) == 1:
                ids.add(enc[0])
        out[c] = sorted(ids)
    return out
