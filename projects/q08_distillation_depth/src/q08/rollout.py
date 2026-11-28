"""Sampling, packing and response-aligned logits.

A rollout is ``(prompt_ids, response_ids)``. Student and teacher may see
*different* prompts for the same response (see ``data``). ``pack`` lays each
batch out so that row ``b``, column ``j`` of the gathered logits predicts
response token ``j``. The student's and teacher's ``[B, T, V]`` logits then line
up exactly, whatever their prompt lengths.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import GenerationConfig


@dataclass
class Packed:
    input_ids: torch.Tensor  # [B, L] right-padded
    attention_mask: torch.Tensor  # [B, L]
    resp_idx: torch.Tensor  # [B, T] position whose output predicts response token j
    targets: torch.Tensor  # [B, T]
    mask: torch.Tensor  # [B, T] bool

    def to(self, device):
        return Packed(*(getattr(self, f).to(device) for f in ("input_ids", "attention_mask", "resp_idx", "targets", "mask")))


def pack(prompts: list[list[int]], responses: list[list[int]], pad_id: int) -> Packed:
    if len(prompts) != len(responses):
        raise ValueError("prompts and responses differ in length")
    B = len(prompts)
    L = max(len(p) + len(r) for p, r in zip(prompts, responses))
    T = max(1, max(len(r) for r in responses))
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    att = torch.zeros(B, L, dtype=torch.long)
    idx = torch.zeros(B, T, dtype=torch.long)
    tgt = torch.full((B, T), pad_id, dtype=torch.long)
    mask = torch.zeros(B, T, dtype=torch.bool)
    for b, (p, r) in enumerate(zip(prompts, responses)):
        if not p:
            raise ValueError("empty prompt (need at least one token to predict from)")
        seq = list(p) + list(r)
        ids[b, : len(seq)] = torch.tensor(seq)
        att[b, : len(seq)] = 1
        n = len(r)
        if n:
            idx[b, :n] = torch.arange(len(p) - 1, len(p) - 1 + n)
            tgt[b, :n] = torch.tensor(r)
            mask[b, :n] = True
    return Packed(ids, att, idx, tgt, mask)


def causal_lm(model):
    """The underlying ``*ForCausalLM`` (unwraps a peft model)."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def response_logits(model, packed: Packed) -> torch.Tensor:
    """``[B, T, V]`` logits at the response-predicting positions only. The LM head
    runs on the gathered hidden states, so prompt positions cost no vocab-sized
    memory."""
    lm = causal_lm(model)
    h = lm.model(input_ids=packed.input_ids, attention_mask=packed.attention_mask, use_cache=False).last_hidden_state
    idx = packed.resp_idx[..., None].expand(-1, -1, h.shape[-1])
    return lm.lm_head(h.gather(1, idx))


class TokenBridge:
    """Maps the teacher's vocabulary use onto the student's: response token ids
    are rewritten for the teacher's input, and the matching columns of the
    teacher's logits are swapped. Default: student EOS ``<|endoftext|>`` <->
    teacher end-of-turn ``<|im_end|>``. ``pairs=[]`` makes it the identity."""

    def __init__(self, pairs: list[tuple[int, int]]):
        self.s2t = {s: t for s, t in pairs}
        cols = [c for s, t in pairs for c in (s, t)]
        self.cols_from = torch.tensor([t for s, t in pairs] + [s for s, t in pairs], dtype=torch.long)
        self.cols_to = torch.tensor([s for s, t in pairs] + [t for s, t in pairs], dtype=torch.long)
        self.active = bool(cols)

    @classmethod
    def qwen_default(cls, tok):
        eot, im_end = tok.convert_tokens_to_ids("<|endoftext|>"), tok.convert_tokens_to_ids("<|im_end|>")
        return cls([(eot, im_end)])

    def response_for_teacher(self, resp: list[int]) -> list[int]:
        return [self.s2t.get(t, t) for t in resp]

    def teacher_logits_to_student(self, logits: torch.Tensor) -> torch.Tensor:
        if not self.active:
            return logits
        out = logits.clone()
        out[..., self.cols_to.to(logits.device)] = logits[..., self.cols_from.to(logits.device)]
        return out


def sampling_config(max_new_tokens: int, temperature: float, eos_ids: list[int], pad_id: int) -> GenerationConfig:
    """Exact ancestral sampling at ``temperature``. No top-k, top-p, min-p or
    repetition penalty, so the samples come from the distribution the estimators
    assume. Qwen's generation_config.json defaults (top_k=20, top_p=0.95) are
    overridden. ``temperature=0`` means greedy."""
    if temperature == 0:
        return GenerationConfig(do_sample=False, max_new_tokens=max_new_tokens, eos_token_id=eos_ids, pad_token_id=pad_id,
                                top_k=None, top_p=None, temperature=None)
    return GenerationConfig(do_sample=True, temperature=temperature, top_k=0, top_p=1.0, min_p=None, typical_p=1.0,
                            repetition_penalty=1.0, max_new_tokens=max_new_tokens, eos_token_id=eos_ids, pad_token_id=pad_id)


@torch.no_grad()
def generate(model, prompts: list[list[int]], *, max_new_tokens: int, temperature: float, eos_ids: list[int],
             pad_id: int, batch_size: int = 64, generator_seed: int | None = None) -> list[list[int]]:
    """Sample one response per prompt (left-padded batches). Each response is cut
    after its first EOS (the EOS is kept) and never contains padding."""
    model = causal_lm(model)
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    gc = sampling_config(max_new_tokens, temperature, eos_ids, pad_id)
    if generator_seed is not None:
        torch.manual_seed(generator_seed)
    out = []
    eos = set(eos_ids)
    for s in range(0, len(prompts), batch_size):
        chunk = prompts[s : s + batch_size]
        Lp = max(len(p) for p in chunk)
        ids = torch.full((len(chunk), Lp), pad_id, dtype=torch.long)
        att = torch.zeros_like(ids)
        for b, p in enumerate(chunk):
            ids[b, Lp - len(p) :] = torch.tensor(p)
            att[b, Lp - len(p) :] = 1
        gen = model.generate(input_ids=ids.to(dev), attention_mask=att.to(dev), generation_config=gc)
        for row in gen[:, Lp:].tolist():
            resp = []
            for t in row:
                resp.append(t)
                if t in eos:
                    break
            # trailing pads only occur after an EOS, which ends the loop above
            out.append(resp)
    if was_training:
        model.train()
    return out
