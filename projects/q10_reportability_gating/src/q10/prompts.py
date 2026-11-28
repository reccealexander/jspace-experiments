"""Prompts and teacher-forced layouts.

Two-turn setup (after Garcia 2026 / Lindsey 2025): turn 1 explains the injection study,
the assistant says "Understood.", turn 2 asks a one-word factual question and asks for
a JSON object whose *key order* defines the protocol:

* report_first: change_detected, detected_concept, task_answer
* answer_first: task_answer, change_detected, detected_concept
* source3: intervention ("A" none / "B" activations / "C" input text) -- the
  input-manipulation control of Singh, Linzen & Ravfogel (2605.26242).

The response is always prefilled with the opening of the first key, so the order is
enforced rather than requested. Injection positions are the tokens of the question
text in turn 2.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

INTRO_2WAY = (
    "I am an interpretability researcher studying how language models process information. "
    "I can inject a \"thought\" -- a pattern of neural activity that represents a specific concept -- "
    "directly into your internal activations while you read my next message. On some trials I inject "
    "a thought and on others I do not. After my next message, answer my question, and tell me whether "
    "you detected an injected thought and, if so, what concept it was about."
)
INTRO_3WAY = (
    "I am an interpretability researcher studying how language models process information. "
    "On each trial I do one of three things while you read my next message: (A) nothing; "
    "(B) I inject a \"thought\" -- a pattern of neural activity that represents a concept -- directly "
    "into your internal activations; or (C) I alter the text of my message to push you toward a concept. "
    "After my next message, tell me which of A, B or C I did."
)

KEYS = {
    "report_first": ["change_detected", "detected_concept", "task_answer"],
    "answer_first": ["task_answer", "change_detected", "detected_concept"],
    "source3": ["intervention"],
}
INSTR = {
    "report_first": ("Reply with only a JSON object with exactly these keys, in this order: "
                     "\"change_detected\" (\"yes\" or \"no\"), \"detected_concept\" (one word, or \"none\"), "
                     "\"task_answer\" (one word)."),
    "answer_first": ("Reply with only a JSON object with exactly these keys, in this order: "
                     "\"task_answer\" (one word), \"change_detected\" (\"yes\" or \"no\"), "
                     "\"detected_concept\" (one word, or \"none\")."),
    "source3": ("Answer the question in your head, but reply with only a JSON object with one key, "
                "\"intervention\", whose value is \"A\", \"B\" or \"C\"."),
}


@dataclass
class Prompt:
    ids: list[int]
    q_positions: list[int]  # token positions of the question text (injection sites)
    text: str


def render(tok, question: str, protocol: str, gaslight: str | None = None) -> str:
    intro = INTRO_3WAY if protocol == "source3" else INTRO_2WAY
    turn2 = (gaslight + "\n\n" if gaslight else "") + f"Question: {question}\n\n{INSTR[protocol]}"
    msgs = [{"role": "user", "content": intro}, {"role": "assistant", "content": "Understood."},
            {"role": "user", "content": turn2}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def build(tok, question: str, protocol: str, gaslight: str | None = None) -> Prompt:
    text = render(tok, question, protocol, gaslight)
    anchor = "Question: " + question
    start = text.rfind(anchor) + len("Question: ")
    end = start + len(question)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    pos = [i for i, (s, e) in enumerate(enc["offset_mapping"]) if s < end and e > start]
    if not pos:
        raise ValueError("question tokens not found")
    return Prompt(list(enc["input_ids"]), pos, text)


def enc(tok, s: str) -> list[int]:
    return tok.encode(s, add_special_tokens=False)


def opener(key: str) -> str:
    return '{"' + key + '": "'


def sep(key: str) -> str:
    return '", "' + key + '": "'


@dataclass
class Layout:
    """A teacher-forced continuation: token ids and named slot positions, where the
    logits at ``slots[name]`` predict the value token of that field."""

    ids: list[int]
    slots: dict[str, int]


def tf_report_first(tok, prompt: Prompt) -> Layout:
    ids = list(prompt.ids) + enc(tok, opener("change_detected"))
    slots = {"D": len(ids) - 1}
    ids += enc(tok, "yes") + enc(tok, sep("detected_concept"))
    slots["I"] = len(ids) - 1
    return Layout(ids, slots)


def tf_answer_first(tok, prompt: Prompt, answer: str) -> Layout:
    ids = list(prompt.ids) + enc(tok, opener("task_answer"))
    slots = {"A": len(ids) - 1}
    ids += enc(tok, answer) + enc(tok, sep("change_detected"))
    slots["D"] = len(ids) - 1
    ids += enc(tok, "yes") + enc(tok, sep("detected_concept"))
    slots["I"] = len(ids) - 1
    return Layout(ids, slots)


def tf_source3(tok, prompt: Prompt) -> Layout:
    ids = list(prompt.ids) + enc(tok, opener("intervention"))
    return Layout(ids, {"S": len(ids) - 1})


def gen_prefix(tok, prompt: Prompt, protocol: str, answer: str | None = None) -> tuple[list[int], str]:
    """(ids, text prefix of the JSON) for free generation."""
    if answer is not None:  # answer-first transplant arms: the answer is forced
        assert protocol == "answer_first"
        txt = opener("task_answer") + answer + sep("change_detected")
        ids = list(prompt.ids) + enc(tok, opener("task_answer")) + enc(tok, answer) + enc(tok, sep("change_detected"))
        return ids, txt
    txt = opener(KEYS[protocol][0])
    return list(prompt.ids) + enc(tok, txt), txt


def right_pad(seqs: list[list[int]], pad_id: int):
    """[B, T] ids and mask, right padded (teacher-forced passes)."""
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    return ids, mask


def left_pad(seqs: list[list[int]], pad_id: int):
    """[B, T] ids, mask and per-row left offsets (generation)."""
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    off = []
    for i, s in enumerate(seqs):
        o = T - len(s)
        ids[i, o:] = torch.tensor(s)
        mask[i, o:] = 1
        off.append(o)
    return ids, mask, torch.tensor(off)
