"""Token files and the shuffled activation buffer.

Activations are generated on the fly (caching all 28 layers' MLP in/out for tens of millions
of tokens would need terabytes). Every arm reads the *same* deterministic token order, so
arms differ only in the transcoder. Small fixed evaluation sets are cached to disk with
``cache_activations``.
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch


# ----------------------------------------------------------------------------- token files

def prepare_tokens(texts, tokenizer, out_path, *, n_tokens, seq_len, sep_id=None, chunk=1000):
    """Concatenate texts (separated by ``sep_id``, default EOS) into a stream and cut it into
    rows of ``seq_len`` tokens; write ``[n_rows, seq_len]`` uint32 .npy plus a meta json.
    Memory: one preallocated uint32 array plus one chunk of tokenised texts."""
    sep_id = tokenizer.eos_token_id if sep_id is None else sep_id
    rows_needed = n_tokens // seq_len
    arr = np.empty((rows_needed, seq_len), dtype=np.uint32)
    buf: list[int] = []
    n_rows = n_docs = 0

    def flush(batch):
        nonlocal buf, n_rows, n_docs
        if hasattr(tokenizer, "__call__") and not isinstance(tokenizer, type) and hasattr(tokenizer, "batch_decode"):
            enc = tokenizer(batch, add_special_tokens=False)["input_ids"]
        else:
            enc = [tokenizer.encode(t, add_special_tokens=False) for t in batch]
        for e in enc:
            buf.extend(e)
            buf.append(sep_id)
            n_docs += 1
            while len(buf) >= seq_len and n_rows < rows_needed:
                arr[n_rows] = buf[:seq_len]
                buf = buf[seq_len:]
                n_rows += 1

    batch = []
    for text in texts:
        if not text.strip():
            continue
        batch.append(text)
        if len(batch) >= chunk:
            flush(batch)
            batch = []
            if n_rows >= rows_needed:
                break
    if batch and n_rows < rows_needed:
        flush(batch)
    arr = arr[:n_rows]
    tmp = out_path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, out_path)
    with open(out_path + ".json", "w") as f:
        json.dump({"n_rows": int(arr.shape[0]), "seq_len": seq_len, "n_docs": n_docs}, f)
    return arr.shape


class TokenFile:
    """Rows of a token .npy in a fixed seeded order; ``rows(start, n)`` is deterministic."""

    def __init__(self, path_or_array, order_seed=0):
        self.arr = np.load(path_or_array, mmap_mode="r") if isinstance(path_or_array, str) else path_or_array
        self.n_rows, self.seq_len = self.arr.shape
        self.order = np.random.default_rng(order_seed).permutation(self.n_rows)

    def rows(self, start, n):
        idx = self.order[np.arange(start, start + n) % self.n_rows]
        return torch.from_numpy(np.asarray(self.arr[np.sort(idx)], dtype=np.int64))


# ----------------------------------------------------------------------------- capture

class _Stop(Exception):
    pass


@torch.no_grad()
def capture_mlp(model, input_ids, layers):
    """HF forward with hooks on ``layers``' MLPs; stops after the last needed layer.
    Returns (x_in {l: [B,T,d]}, y_out {l: [B,T,d]})."""
    blocks = model.model.layers
    last = max(layers)
    xs, ys = {}, {}
    handles = []

    def mk(l):
        def hook(mod, inp, out):
            xs[l] = inp[0].detach()
            ys[l] = out.detach()
            if l == last:
                raise _Stop
        return hook

    for l in layers:
        handles.append(blocks[l].mlp.register_forward_hook(mk(l)))
    try:
        model.model(input_ids=input_ids, use_cache=False)
    except _Stop:
        pass
    finally:
        for h in handles:
            h.remove()
    return xs, ys


class ActivationBuffer:
    """Shuffled buffer of (MLP input, MLP output) pairs for a set of layers.

    Holds ``cap`` tokens per layer on ``device`` (bf16). When fewer than cap/2 unread tokens
    remain it generates cap/2 new tokens and reshuffles. ``seq_pos`` (rows consumed) is the
    resume point; resuming rebuilds the buffer from there (not bit-identical, same data).
    """

    def __init__(self, model, layers, tokens: TokenFile, *, cap_tokens, seqs_per_fwd, skip_first=1,
                 device="cuda", dtype=torch.bfloat16, seed=0, seq_pos=0):
        self.model, self.layers, self.tokens = model, list(layers), tokens
        self.cap, self.seqs_per_fwd, self.skip_first = cap_tokens, seqs_per_fwd, skip_first
        self.device, self.dtype = device, dtype
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        self.seq_pos = seq_pos
        d = model.config.hidden_size
        L = len(self.layers)
        self.x = torch.empty(L, 0, d, device=device, dtype=dtype)
        self.y = torch.empty(L, 0, d, device=device, dtype=dtype)
        self.ptr = 0
        self.tokens_per_row = tokens.seq_len - skip_first

    def _generate(self, n_tokens):
        xs, ys, got = [], [], 0
        mdev = next(self.model.parameters()).device
        while got < n_tokens:
            ids = self.tokens.rows(self.seq_pos, self.seqs_per_fwd).to(mdev)
            self.seq_pos += self.seqs_per_fwd
            cx, cy = capture_mlp(self.model, ids, self.layers)
            sf = self.skip_first
            xs.append(torch.stack([cx[l][:, sf:].reshape(-1, cx[l].shape[-1]) for l in self.layers]).to(self.device, self.dtype))
            ys.append(torch.stack([cy[l][:, sf:].reshape(-1, cy[l].shape[-1]) for l in self.layers]).to(self.device, self.dtype))
            got += xs[-1].shape[1]
        return torch.cat(xs, 1), torch.cat(ys, 1)

    def _refill(self, need=0):
        unread = self.x.shape[1] - self.ptr
        nx, ny = self._generate(max(self.cap, need) - unread)
        x = torch.cat([self.x[:, self.ptr:], nx], 1)
        y = torch.cat([self.y[:, self.ptr:], ny], 1)
        perm = torch.randperm(x.shape[1], generator=self.gen).to(x.device)
        self.x, self.y, self.ptr = x[:, perm], y[:, perm], 0

    def next(self, batch):
        if self.x.shape[1] - self.ptr < max(batch, self.cap // 2):
            self._refill(batch)
        sl = slice(self.ptr, self.ptr + batch)
        self.ptr += batch
        return self.x[:, sl], self.y[:, sl]

    def peek_all(self):
        """The current buffer contents (for statistics at init)."""
        if self.x.shape[1] == 0:
            self._refill()
        return self.x[:, self.ptr:], self.y[:, self.ptr:]


@torch.no_grad()
def cache_activations(model, tokens: TokenFile, layers, n_rows, out_path, *, batch=8, skip_first=1, start=0):
    """Dump MLP in/out for ``n_rows`` rows to a .pt file (bf16) for fixed evaluation."""
    xs = {l: [] for l in layers}
    ys = {l: [] for l in layers}
    mdev = next(model.parameters()).device
    for i in range(0, n_rows, batch):
        ids = tokens.rows(start + i, min(batch, n_rows - i)).to(mdev)
        cx, cy = capture_mlp(model, ids, layers)
        for l in layers:
            xs[l].append(cx[l][:, skip_first:].reshape(-1, cx[l].shape[-1]).bfloat16().cpu())
            ys[l].append(cy[l][:, skip_first:].reshape(-1, cy[l].shape[-1]).bfloat16().cpu())
    obj = {"x": {l: torch.cat(v) for l, v in xs.items()}, "y": {l: torch.cat(v) for l, v in ys.items()}}
    torch.save(obj, out_path)
    return obj
