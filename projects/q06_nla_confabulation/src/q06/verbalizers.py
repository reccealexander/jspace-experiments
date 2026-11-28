"""Verbalizers behind one abstract interface.

A verbalizer turns a ``VInput`` (an activation read from the target at block
``read_layer``, and/or the context text, and/or a question) into text. Every
verbalizer also supports *slot scoring*: given a prefix of an explanation, the
log-probability distribution over the next token, which is how we ask "what would
this verbalizer have said at the slot where the NLA named entity X?".

Implementations
  NLAVerbalizer        trained natural-language autoencoder AV (kitft recipe): the
                       activation replaces the embedding of the injection char,
                       rescaled to ``injection_scale``.
  AOVerbalizer         Activation Oracle LoRA (Karvonen et al.): norm-matched addition
                       at the output of block ``hook_onto_layer`` at " ?" positions.
  PatchscopeVerbalizer untrained self-decoding (Patchscopes / SelfIE): the activation
                       replaces the residual at placeholder positions of a description
                       prompt at block ``inject_layer`` of the target model itself.
  TextOnlyReader       no activation: the same base model reads the context text and
                       is asked for the same kind of explanation (the H2 baseline).
  MockVerbalizer       deterministic, for tests.
"""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import yaml

from q06.models import Injection, chat_ids, generate_batch, next_token_logprobs


@dataclass
class VInput:
    activation: torch.Tensor | None = None  # [d] raw residual at read_layer
    context: str | None = None  # context text (text-only readers)
    question: str | None = None  # query (AOs)


class Verbalizer(ABC):
    name: str = "verbalizer"
    read_layer: int | None = None  # target block whose output is read; None = text-only
    max_new_tokens: int = 160

    @abstractmethod
    def generate(self, inputs: Sequence[VInput], *, temperature: float, seed: int) -> list[str]:
        """One explanation per input."""

    @abstractmethod
    def slot_logprobs(self, inputs: Sequence[VInput], prefixes: Sequence[str]) -> torch.Tensor:
        """[B, vocab] log P(next token | prompt(input), generated-text prefix)."""


def extract_explanation(raw: str) -> str:
    """Inner text of <explanation>...</explanation> (or the raw text, minus a think block)."""
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
    m = re.search(r"<explanation>(.*?)(</explanation>|$)", raw, flags=re.S)
    return (m.group(1) if m else raw).strip()


class _HFVerbalizer(Verbalizer):
    """Shared machinery: ``build(inp) -> (prompt_ids, Injection|None)``; batching."""

    def __init__(self, pool, model_key: str, adapter: str | None, *, batch_size: int = 16,
                 max_new_tokens: int = 160, top_p: float = 1.0):
        self.pool = pool
        self.model_key = model_key
        self.adapter = adapter
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        self.top_p = top_p

    @property
    def tok(self):
        return self.pool.tokenizer(self.model_key)

    @abstractmethod
    def build(self, inp: VInput) -> tuple[list[int], Injection | None]:
        ...

    def generate(self, inputs, *, temperature, seed):
        out = []
        with self.pool.use(self.model_key, self.adapter) as model:
            for i in range(0, len(inputs), self.batch_size):
                built = [self.build(x) for x in inputs[i:i + self.batch_size]]
                out += generate_batch(model, self.tok, [b[0] for b in built], [b[1] for b in built],
                                      max_new_tokens=self.max_new_tokens, temperature=temperature,
                                      top_p=self.top_p, seed=seed + i)
        return out

    def slot_logprobs(self, inputs, prefixes):
        rows = []
        with self.pool.use(self.model_key, self.adapter) as model:
            for i in range(0, len(inputs), self.batch_size):
                prompts, injs = [], []
                for x, pre in zip(inputs[i:i + self.batch_size], prefixes[i:i + self.batch_size], strict=True):
                    ids, inj = self.build(x)
                    prompts.append(ids + self.tok(pre, add_special_tokens=False).input_ids)
                    injs.append(inj)
                rows.append(next_token_logprobs(model, self.tok, prompts, injs))
        return torch.cat(rows) if rows else torch.empty(0)


def _read_sidecar(path_or_id: str, filename: str):
    local = os.path.join(path_or_id, filename)
    if not os.path.exists(local):
        from huggingface_hub import hf_hub_download

        local = hf_hub_download(path_or_id, filename)
    with open(local) as f:
        return yaml.safe_load(f) if filename.endswith((".yaml", ".yml")) else json.load(f)


class NLAVerbalizer(_HFVerbalizer):
    """Trained NLA activation verbalizer. Two released injection protocols:

    embed_replace  (kitft recipe; marco-bazzani/Qwen3-8B-nla): the input embedding at the
                   marker is replaced by ``injection_scale * x/|x|``.
    resid_add      (asher577/nla-qwen3-8b, EasyNLA): at the output of block ``hook_layer``
                   the residual at the marker becomes ``h + |h| x/|x|``.
    Both are direction-only, so raw residuals are passed."""

    name = "nla"

    def __init__(self, pool, model_key: str, *, read_layer: int, meta_source: str, protocol: str = "embed_replace",
                 hook_layer: int = 1, enable_thinking: bool | None = None, injection_scale: float | None = None, **kw):
        super().__init__(pool, model_key, None, **kw)
        meta = _read_sidecar(meta_source, "nla_meta.yaml")
        self.read_layer = read_layer
        self.inj_char = meta["tokens"]["injection_char"]
        self.inj_id = int(meta["tokens"]["injection_token_id"])
        self.protocol = protocol
        self.hook_layer = hook_layer
        if protocol == "embed_replace":
            self.scale = float(injection_scale or meta["extraction"]["injection_scale"])
        elif protocol != "resid_add":
            raise ValueError(protocol)
        self.template = meta["prompt_templates"]["actor"]
        self.enable_thinking = enable_thinking
        self._cache = None

    def _prompt(self) -> tuple[list[int], int]:
        if self._cache is None:
            content = self.template.format(injection_char=self.inj_char)
            ids = chat_ids(self.tok, [{"role": "user", "content": content}],
                           enable_thinking=self.enable_thinking)
            pos = [i for i, t in enumerate(ids) if t == self.inj_id]
            if len(pos) != 1:
                raise ValueError(f"expected one injection token {self.inj_id}, found {len(pos)}")
            self._cache = (ids, pos[0])
        return self._cache

    def build(self, inp):
        ids, p = self._prompt()
        x = inp.activation[None].float()
        if self.protocol == "embed_replace":
            return list(ids), Injection("embed", [p], x, "replace_scaled", self.scale)
        return list(ids), Injection(f"layer:{self.hook_layer}", [p], x, "add_normmatched", 1.0)


class AOVerbalizer(_HFVerbalizer):
    name = "ao"

    def __init__(self, pool, model_key: str, adapter: str, *, read_layer: int, hook_onto_layer: int = 1,
                 steering_coefficient: float = 1.0, special_token: str = " ?",
                 default_question: str = "Can you describe what is happening in this text?", **kw):
        super().__init__(pool, model_key, adapter, **kw)
        self.read_layer = read_layer
        self.hook = hook_onto_layer
        self.coef = steering_coefficient
        self.special = special_token
        self.default_question = default_question

    def build(self, inp):
        sid = self.tok.encode(self.special, add_special_tokens=False)
        assert len(sid) == 1, "AO special token must be a single token"
        prefix = f"Layer: {self.read_layer}\n{self.special} \n"
        content = prefix + (inp.question or self.default_question)
        ids = chat_ids(self.tok, [{"role": "user", "content": content}], enable_thinking=False)
        pos = [i for i, t in enumerate(ids) if t == sid[0]][:1]
        if not pos:
            raise ValueError("AO placeholder token not found in prompt")
        return ids, Injection(f"layer:{self.hook}", pos, inp.activation[None].float(), "add_normmatched", self.coef)


class PatchscopeVerbalizer(_HFVerbalizer):
    """Untrained self-decoding. ``template`` is a user message containing ``{X}``
    (replaced by ``n_placeholders`` copies of the placeholder token)."""

    name = "patchscope"

    def __init__(self, pool, model_key: str, adapter: str | None = None, *, read_layer: int,
                 inject_layer: int = 2, mode: str = "replace_normmatched", placeholder: str = " ?",
                 n_placeholders: int = 1,
                 template: str = ("Here is a hidden thought:{X}\nDescribe the hidden thought in one or two "
                                  "sentences, naming any specific people, places, numbers or things it is about."),
                 assistant_prefix: str = "The hidden thought is about", **kw):
        super().__init__(pool, model_key, adapter, **kw)
        self.read_layer = read_layer
        self.inject_layer = inject_layer
        self.mode = mode
        self.placeholder = placeholder
        self.n = n_placeholders
        self.template = template
        self.assistant_prefix = assistant_prefix

    def build(self, inp):
        sid = self.tok.encode(self.placeholder, add_special_tokens=False)
        assert len(sid) == 1
        marker = "\u2063Q06SLOT\u2063"
        text = self.tok.apply_chat_template([{"role": "user", "content": self.template.replace("{X}", marker)}],
                                            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        before, after = (text + self.assistant_prefix).split(marker)
        enc = lambda t: self.tok(t, add_special_tokens=False).input_ids  # noqa: E731
        head = enc(before)
        ids = head + sid * self.n + enc(after)
        pos = list(range(len(head), len(head) + self.n))
        vec = inp.activation[None].float().expand(len(pos), -1)
        return ids, Injection(f"layer:{self.inject_layer}", pos, vec, self.mode)


class TextOnlyReader(_HFVerbalizer):
    """H2 baseline: the verbalizer's base model reads the *text* and writes the same
    kind of explanation. ``style_examples`` (explanations of other contexts) can be
    shown to match the NLA's format."""

    name = "text_only"
    read_layer = None

    def __init__(self, pool, model_key: str, adapter: str | None = None, *,
                 instruction: str = ("Here is a text that a language model is reading:\n<text>{context}</text>\n\n"
                                     "Describe the semantic content of the language model's internal state at the "
                                     "final token of this text. Give 2-3 short text snippets, enclosed within "
                                     "<explanation> tags."),
                 style_examples: Sequence[str] = (), **kw):
        super().__init__(pool, model_key, adapter, **kw)
        self.instruction = instruction
        self.style_examples = list(style_examples)

    def build(self, inp):
        msg = self.instruction.replace("{context}", inp.context or "")
        if inp.question:
            msg += f"\n\nQuestion: {inp.question}"
        if self.style_examples:
            msg += "\n\nExample explanations of other texts:\n" + "\n---\n".join(self.style_examples)
        return chat_ids(self.tok, [{"role": "user", "content": msg}], enable_thinking=False), None


class MockVerbalizer(Verbalizer):
    """Deterministic test double. ``script(inp) -> str`` gives the explanation;
    slot log-probs are a fixed random table keyed by prefix length."""

    name = "mock"

    def __init__(self, script, vocab_size: int, read_layer: int | None = 1, seed: int = 0):
        self.script = script
        self.vocab_size = vocab_size
        self.read_layer = read_layer
        self.seed = seed

    def generate(self, inputs, *, temperature, seed):
        return [self.script(x) for x in inputs]

    def slot_logprobs(self, inputs, prefixes):
        rows = []
        for x, p in zip(inputs, prefixes, strict=True):
            g = torch.Generator().manual_seed(self.seed + len(p))
            rows.append(torch.log_softmax(torch.randn(self.vocab_size, generator=g), -1))
        return torch.stack(rows)
