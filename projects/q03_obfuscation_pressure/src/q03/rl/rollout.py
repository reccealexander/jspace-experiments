"""Batched sampling with HF ``generate`` and right-padded re-packing for training.

Sampling is from the full distribution (temperature 1, no top-k/top-p by
default) so that the policy-gradient log-probabilities are exactly on-policy.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Batch:
    """Right-padded ``[prompt, completion]`` sequences.

    ``completion_mask[i, t]`` is True when token ``t`` of row ``i`` is a
    completion token (including the terminating EOS, if any)."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    completion_mask: torch.Tensor
    prompt_lens: list[int]
    completion_lens: list[int]

    def to(self, device):
        return Batch(self.input_ids.to(device), self.attention_mask.to(device), self.completion_mask.to(device),
                     self.prompt_lens, self.completion_lens)

    def slice(self, idx):
        idx = list(idx)
        T = max(self.prompt_lens[i] + self.completion_lens[i] for i in idx)
        return Batch(self.input_ids[idx, :T], self.attention_mask[idx, :T], self.completion_mask[idx, :T],
                     [self.prompt_lens[i] for i in idx], [self.completion_lens[i] for i in idx])


def eos_ids(model, tok) -> list[int]:
    ids = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if ids is None:
        ids = tok.eos_token_id
    ids = ids if isinstance(ids, (list, tuple)) else [ids]
    return [i for i in ids if i is not None]


@torch.no_grad()
def generate(model, tok, prompts: list[str], *, max_new_tokens: int = 80, do_sample: bool = True,
             temperature: float = 1.0, top_p: float = 1.0, top_k: int = 0, batch_size: int = 64,
             generator_seed: int | None = None):
    """Returns ``(prompt_ids, completion_ids)`` as lists of token-id lists. The
    completion is cut after the first EOS (which is kept)."""
    device = next(model.parameters()).device
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos_ids(model, tok)[0]
    eos = set(eos_ids(model, tok))
    was_training = model.training
    model.eval()
    if generator_seed is not None:
        torch.manual_seed(generator_seed)
    p_out, c_out = [], []
    for s in range(0, len(prompts), batch_size):
        chunk = prompts[s:s + batch_size]
        enc = [tok.encode(p, add_special_tokens=False) for p in chunk]
        L = max(len(e) for e in enc)
        ids = torch.full((len(enc), L), pad, dtype=torch.long)
        att = torch.zeros((len(enc), L), dtype=torch.long)
        for i, e in enumerate(enc):  # left padding
            ids[i, L - len(e):] = torch.tensor(e)
            att[i, L - len(e):] = 1
        kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=pad, eos_token_id=sorted(eos))
        if do_sample:
            kwargs.update(do_sample=True, temperature=temperature, top_p=top_p, top_k=top_k)
        else:
            kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        out = model.generate(input_ids=ids.to(device), attention_mask=att.to(device), **kwargs)
        gen = out[:, L:].tolist()
        for e, g in zip(enc, gen):
            comp = []
            for t in g:
                comp.append(t)
                if t in eos:
                    break
            # drop trailing pads that are not EOS (only when generation stopped early in batch)
            p_out.append(e)
            c_out.append(comp)
    if was_training:
        model.train()
    return p_out, c_out


def pack(prompt_ids: list[list[int]], completion_ids: list[list[int]], pad_id: int) -> Batch:
    n = len(prompt_ids)
    lens = [len(p) + len(c) for p, c in zip(prompt_ids, completion_ids)]
    T = max(lens)
    ids = torch.full((n, T), pad_id, dtype=torch.long)
    att = torch.zeros((n, T), dtype=torch.long)
    cm = torch.zeros((n, T), dtype=torch.bool)
    for i, (p, c) in enumerate(zip(prompt_ids, completion_ids)):
        seq = p + c
        ids[i, :len(seq)] = torch.tensor(seq)
        att[i, :len(seq)] = 1
        cm[i, len(p):len(seq)] = True
    return Batch(ids, att, cm, [len(p) for p in prompt_ids], [len(c) for c in completion_ids])
