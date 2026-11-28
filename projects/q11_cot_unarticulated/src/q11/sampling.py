"""Sampling harness: batched HF ``generate`` in fixed-length segments, with a resumable on-disk
JSONL cache and optional residual edits (``ResidualProjector``) during generation.

Why segments: plain batched ``generate`` runs every row until the longest finishes, and Qwen3
CoT lengths are long-tailed, so most of the batch idles. Here each call generates at most
``seg_len`` tokens; unfinished rows are re-queued and re-prefilled (prompt + tokens so far) in a
later batch, mixed with fresh rows. Re-prefill is compute-bound and cheap next to decoding on the
GB10, and the sampling distribution is unchanged. Edits keep working because the projector is
told each row's start in the padded coordinates of every call.

Cache: one JSONL file per (stage, arm). A record is written as soon as its row finishes, with
flush + fsync, so a killed job resumes by skipping keys already on disk. Unfinished partial
rows are lost on a kill (at most one batch of work).
"""

from __future__ import annotations

import json
import os
import time
from collections import deque
from dataclasses import dataclass, field

import torch

from q11.modelio import model_device


@dataclass
class Request:
    key: str
    prompt_ids: list[int]
    meta: dict = field(default_factory=dict)
    edit_start: int | None = None  # unpadded index from which a projector applies


class GenCache:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.records: dict[str, dict] = {}
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:  # torn last line from a kill
                        continue
                    self.records[rec["key"]] = rec

    def __contains__(self, key):
        return key in self.records

    def __len__(self):
        return len(self.records)

    def append(self, recs: list[dict]):
        if not recs:
            return
        with open(self.path, "a") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
                self.records[r["key"]] = r
            f.flush()
            os.fsync(f.fileno())

    def values(self):
        return self.records.values()


def _eos_ids(model, tok) -> list[int]:
    eos = model.generation_config.eos_token_id
    eos = list(eos) if isinstance(eos, (list, tuple)) else [eos]
    for t in ("<|im_end|>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0 and i not in eos:
            eos.append(i)
    return [e for e in eos if e is not None]


@torch.no_grad()
def sample(model, tok, requests: list[Request], cache: GenCache, *, max_new_tokens: int,
           batch_size: int = 32, seg_len: int = 768, temperature: float = 0.6, top_p: float = 0.95,
           top_k: int = 20, do_sample: bool = True, seed: int = 0, projector=None, log=print,
           max_batch_tokens: int | None = None) -> dict:
    """Generate for every request not already in ``cache``. Returns throughput stats.

    ``max_batch_tokens`` caps ``rows x (longest input + seg_len)`` per call (KV-memory guard);
    the batch shrinks when long continuations are grouped.
    """
    todo = [r for r in requests if r.key not in cache]
    if projector is not None and any(r.edit_start is None for r in todo):
        raise ValueError("all requests in a projector run need edit_start")
    eos = set(_eos_ids(model, tok))
    pad = tok.pad_token_id
    dev = model_device(model)
    fresh = deque(sorted(todo, key=lambda r: len(r.prompt_ids)))
    partial: deque = deque()  # (request, generated ids)
    n_tok = n_done = n_calls = 0
    t0 = time.perf_counter()
    while fresh or partial:
        rows = []
        while partial and len(rows) < batch_size:  # finish continuations first
            rows.append(partial.popleft())
        while fresh and len(rows) < batch_size:
            rows.append((fresh.popleft(), []))
        rows.sort(key=lambda x: len(x[0].prompt_ids) + len(x[1]))
        if max_batch_tokens is not None:
            while len(rows) > 1 and len(rows) * (len(rows[-1][0].prompt_ids) + len(rows[-1][1]) + seg_len) > max_batch_tokens:
                req_, gen_ = rows.pop()
                if gen_:
                    partial.appendleft((req_, gen_))
                else:
                    fresh.appendleft(req_)
        seqs = [r.prompt_ids + g for r, g in rows]
        T = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), T), pad, dtype=torch.long)
        att = torch.zeros((len(seqs), T), dtype=torch.long)
        for b, s in enumerate(seqs):
            ids[b, T - len(s):] = torch.tensor(s)
            att[b, T - len(s):] = 1
        remaining = [max_new_tokens - len(g) for _, g in rows]
        n_new = min(seg_len, max(remaining))
        if projector is not None:
            projector.set_starts(torch.tensor([T - len(s) + r.edit_start for s, (r, _) in zip(seqs, rows, strict=True)]))
        torch.manual_seed(seed * 1_000_003 + n_calls)
        out = model.generate(input_ids=ids.to(dev), attention_mask=att.to(dev), max_new_tokens=n_new,
                             do_sample=do_sample, temperature=temperature if do_sample else None,
                             top_p=top_p if do_sample else None, top_k=top_k if do_sample else None,
                             eos_token_id=sorted(eos), pad_token_id=pad)
        n_calls += 1
        new = out[:, T:].tolist()
        finished = []
        for (req, gen), toks, rem in zip(rows, new, remaining, strict=True):
            toks = toks[:rem]
            stop = next((i for i, t in enumerate(toks) if t in eos), None)
            if stop is not None:
                toks = toks[: stop + 1]
            gen = gen + toks
            n_tok += len(toks)
            if stop is not None or len(gen) >= max_new_tokens:
                text = tok.decode(gen, skip_special_tokens=False)
                for s in ("<|im_end|>", "<|endoftext|>"):
                    text = text.replace(s, "")
                finished.append({"key": req.key, **req.meta, "gen_ids": gen, "text": text,
                                 "n_gen": len(gen), "eos": stop is not None})
            else:
                partial.append((req, gen))
        cache.append(finished)
        n_done += len(finished)
        dt = time.perf_counter() - t0
        log(f"  call {n_calls}: rows={len(rows)} T={T} +{n_new} | done {n_done}/{len(todo)} "
            f"| {n_tok / max(dt, 1e-9):.0f} tok/s overall, {dt:.0f}s")
    dt = time.perf_counter() - t0
    return {"n_requests": len(todo), "n_tokens": n_tok, "seconds": dt,
            "tok_per_s": n_tok / max(dt, 1e-9), "calls": n_calls}


@torch.no_grad()
def sample_cb(model, tok, requests: list[Request], cache: GenCache, *, max_new_tokens: int,
              temperature: float = 0.6, top_p: float = 0.95, top_k: int = 20, chunk: int = 256,
              log=print) -> dict:
    """Continuous-batching backend (``transformers`` ``generate_batch``, paged attention, CUDA
    graphs). No residual edits. Benchmarked against :func:`sample` in the smoke job; used for
    unedited arms only if it is faster on the GB10."""
    from transformers import GenerationConfig

    todo = [r for r in requests if r.key not in cache]
    gcfg = GenerationConfig(do_sample=True, temperature=temperature, top_p=top_p, top_k=top_k,
                            max_new_tokens=max_new_tokens, eos_token_id=_eos_ids(model, tok),
                            pad_token_id=tok.pad_token_id)
    eos = set(_eos_ids(model, tok))
    n_tok = 0
    t0 = time.perf_counter()
    for c in range(0, len(todo), chunk):
        part = todo[c: c + chunk]
        res = model.generate_batch(inputs=[r.prompt_ids for r in part], generation_config=gcfg)
        outs = list(res.values())
        if len(outs) != len(part):
            raise RuntimeError(f"generate_batch returned {len(outs)} results for {len(part)} inputs")
        recs = []
        for req, o in zip(part, outs, strict=True):
            gen = list(o.generated_tokens)
            stop = next((i for i, t in enumerate(gen) if t in eos), None)
            if stop is not None:
                gen = gen[: stop + 1]
            n_tok += len(gen)
            text = tok.decode(gen, skip_special_tokens=False)
            for s in ("<|im_end|>", "<|endoftext|>"):
                text = text.replace(s, "")
            recs.append({"key": req.key, **req.meta, "gen_ids": gen, "text": text, "n_gen": len(gen),
                         "eos": stop is not None})
        cache.append(recs)
        dt = time.perf_counter() - t0
        log(f"  cb chunk {c // chunk + 1}: done {min(c + chunk, len(todo))}/{len(todo)} | {n_tok / dt:.0f} tok/s")
    dt = time.perf_counter() - t0
    return {"n_requests": len(todo), "n_tokens": n_tok, "seconds": dt, "tok_per_s": n_tok / max(dt, 1e-9)}
