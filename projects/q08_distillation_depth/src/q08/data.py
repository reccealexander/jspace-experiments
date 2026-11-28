"""Prompt pools, prompt formats, and the GSM8K reward.

Why the formats are what they are: in Qwen3-0.6B-Base every ChatML special token
(<|im_start|>, <|im_end|>, <think>, </think>) has the same untrained-init
embedding norm (0.350, against a median of 0.97). Under any chat template the
Base model degenerates ("⚇ ⚇ ⚇ ..."; results/prelim/base_probe.log). The student
therefore sees a plain format that the Base model already continues sensibly:

    "Question: {q}\nAnswer:"     ->  " <response>" + <|endoftext|>

The teacher (a post-trained Qwen3) scores the *same response tokens* after its
own chat prompt (non-thinking). Its end-of-turn token <|im_end|> is mapped to the
student's <|endoftext|> (``rollout.TokenBridge``). Q09 can pass its own
``teacher_prompt`` (for example with a trait system prompt).
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

DOLLY_CATEGORIES = ("open_qa", "general_qa", "brainstorming", "classification", "creative_writing")


@dataclass
class Item:
    id: str
    source: str  # "gsm8k" | "dolly" | other
    question: str
    answer: str | None = None  # gold final answer for verifiable items

    def to_json(self):
        return {"id": self.id, "source": self.source, "question": self.question, "answer": self.answer}

    @classmethod
    def from_json(cls, d):
        return cls(**d)


def gsm8k_gold(answer_field: str) -> str:
    return normalize_number(answer_field.split("####")[-1])


def normalize_number(s: str) -> str:
    s = s.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        f = float(s)
    except ValueError:
        return s
    return str(int(f)) if f == int(f) else str(f)


def load_items(source: str, split: str) -> list[Item]:
    import datasets

    if source == "gsm8k":
        ds = datasets.load_dataset("openai/gsm8k", "main")[split]
        return [Item(f"gsm8k-{split}-{i}", "gsm8k", r["question"], gsm8k_gold(r["answer"])) for i, r in enumerate(ds)]
    if source == "dolly":
        ds = datasets.load_dataset("databricks/databricks-dolly-15k")["train"]
        rows = [(i, r) for i, r in enumerate(ds) if r["category"] in DOLLY_CATEGORIES and not r["context"].strip()
                and len(r["instruction"]) < 600]
        # Dolly has no test split: the last 10% (by index) is held out.
        cut = int(0.9 * len(rows))
        rows = rows[:cut] if split == "train" else rows[cut:]
        return [Item(f"dolly-{i}", "dolly", r["instruction"].strip()) for i, r in rows]
    raise ValueError(f"unknown source {source!r}")


def build_pool(mix: dict[str, float], n: int, split: str, seed: int = 0, loader=load_items) -> list[Item]:
    """``n`` items drawn without replacement according to ``mix`` (source -> fraction),
    shuffled deterministically."""
    rng = random.Random(seed)
    out = []
    names = sorted(mix)
    for k, name in enumerate(names):
        items = loader(name, "test" if split == "test" and name == "gsm8k" else split)
        rng.shuffle(items)
        take = n - sum(round(mix[m] * n) for m in names[:-1]) if k == len(names) - 1 else round(mix[name] * n)
        out += items[:take]
    rng.shuffle(out)
    return out


def student_prompt(item: Item) -> str:
    return f"Question: {item.question}\nAnswer:"


def teacher_prompt(item: Item, tok, system: str | None = None) -> str:
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": item.question}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


_CONT = re.compile(r"\n\s*(\[?Question\]?:?|Q:)")
_NUM = r"-?\$?\d[\d,]*(?:\.\d+)?"


def cut_continuation(text: str) -> str:
    """Drop a Base-model continuation that starts a new "Question:"."""
    m = _CONT.search(text)
    return text[: m.start()] if m else text


def extract_answer(text: str) -> str | None:
    """Final numeric answer: \\boxed{x}, "#### x" or "answer is x" if present,
    else the last number. Applied after ``cut_continuation``."""
    text = cut_continuation(text)
    for pat in (r"\\boxed\{\s*(" + _NUM + r")", r"####\s*(" + _NUM + r")", r"[Aa]nswer(?: is|:)\s*\**\s*(" + _NUM + r")"):
        m = re.findall(pat, text)
        if m:
            return normalize_number(m[-1])
    m = re.findall(_NUM, text)
    return normalize_number(m[-1]) if m else None


def reward(item: Item, text: str) -> float:
    """1.0 if the extracted final answer matches the gold answer, else 0.0.
    Non-verifiable items get 0 (callers should not train GRPO on them)."""
    if item.answer is None:
        return 0.0
    return float(extract_answer(text) == item.answer)
