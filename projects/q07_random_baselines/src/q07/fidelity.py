"""Replacement fidelity: per-layer FVU, single-layer splice KL / CE recovered against mean
ablation, and full replacement (every covered MLP replaced at once, no error terms).

Positions < skip_first (the attention sink) are excluded from every average, and position 0
always keeps its real MLP output (the transcoders never saw it in training).
"""

from __future__ import annotations

import torch

from q07.replacement import spliced_mlp_fn


def _kl_ce(clean_logits, logits, ids, skip):
    lp_c = clean_logits[:, skip:-1].float().log_softmax(-1)
    lp = logits[:, skip:-1].float().log_softmax(-1)
    kl = (lp_c.exp() * (lp_c - lp)).sum(-1)                         # [B, T']
    tgt = ids[:, skip + 1:]
    ce = -lp.gather(-1, tgt[..., None])[..., 0]
    return kl.sum().item(), ce.sum().item(), kl.numel()


@torch.no_grad()
def mean_mlp_out(replay, batches, layers):
    s, n = {l: 0.0 for l in layers}, 0
    for ids in batches:
        o = replay.run(ids, final="none")
        for l in layers:
            s[l] = s[l] + o.mlp_out[l][:, 1:].float().sum((0, 1))
        n += ids.shape[0] * (ids.shape[1] - 1)
    return {l: s[l] / n for l in layers}


@torch.no_grad()
def fidelity(replay, R, batches, *, skip_first=1, mean_out=None, single_layer=True, layers=None):
    """batches: list of [B, T] id tensors. Returns a dict of per-layer and full-model metrics."""
    layers = R.layers if layers is None else layers
    acc = {k: {l: 0.0 for l in layers} for k in ("sse", "sy", "sy2", "kl", "ce", "ce_abl")}
    full = {"kl": 0.0, "ce": 0.0}
    clean_ce, n_tok, n_pos = 0.0, 0, 0
    l0 = {l: 0.0 for l in layers}
    for ids in batches:
        clean = replay.run(ids)
        lp_c = clean.logits
        _, ce_c, n = _kl_ce(lp_c, lp_c, ids, skip_first)
        clean_ce += ce_c
        n_pos += n
        pos0 = {l: clean.mlp_out[l][:, 0] for l in R.layers}
        st = {}
        fn = spliced_mlp_fn(R, freeze_pos0=pos0, state=st)
        recon = {}
        for l in R.layers:  # clean-input features (sequential state for CLT)
            recon[l] = fn(l, clean.mlp_in[l])
            if l in l0:
                l0[l] += (st[l][:, skip_first:] != 0).sum().item()
        for l in layers:
            y = clean.mlp_out[l][:, skip_first:].float()
            yh = recon[l][:, skip_first:].float()
            acc["sse"][l] += (y - yh).pow(2).sum().item()
            acc["sy"][l] = acc["sy"][l] + y.sum((0, 1))
            acc["sy2"][l] += y.pow(2).sum().item()
        n_tok += ids.shape[0] * (ids.shape[1] - skip_first)
        if single_layer:
            for l in layers:
                r = recon[l]
                out = replay.run(ids, mlp_fn=lambda j, x, l=l, r=r: r.to(x.dtype) if j == l else None)
                kl, ce, _ = _kl_ce(lp_c, out.logits, ids, skip_first)
                acc["kl"][l] += kl
                acc["ce"][l] += ce
                if mean_out is not None:
                    m = mean_out[l]

                    def abl(j, x, l=l, m=m, p0=clean.mlp_out[l][:, :1]):
                        if j != l:
                            return None
                        y = m.to(x.dtype).expand_as(x).clone()
                        y[:, :1] = p0
                        return y
                    out = replay.run(ids, mlp_fn=abl)
                    _, ce_a, _ = _kl_ce(lp_c, out.logits, ids, skip_first)
                    acc["ce_abl"][l] += ce_a
        out = replay.run(ids, mlp_fn=spliced_mlp_fn(R, freeze_pos0=pos0))
        kl, ce, _ = _kl_ce(lp_c, out.logits, ids, skip_first)
        full["kl"] += kl
        full["ce"] += ce
    res = {"n_tokens": n_tok, "clean_ce": clean_ce / n_pos, "per_layer": {}}
    for l in layers:
        var = acc["sy2"][l] - (acc["sy"][l].pow(2).sum().item() / n_tok)
        r = {"fvu": acc["sse"][l] / max(var, 1e-12), "l0": l0[l] / n_tok}
        if single_layer:
            r["splice_kl"] = acc["kl"][l] / n_pos
            r["splice_ce"] = acc["ce"][l] / n_pos
            if mean_out is not None:
                ce_a = acc["ce_abl"][l] / n_pos
                r["ablate_ce"] = ce_a
                denom = ce_a - res["clean_ce"]
                r["ce_recovered"] = (ce_a - r["splice_ce"]) / denom if abs(denom) > 1e-9 else float("nan")
        res["per_layer"][l] = r
    res["full_kl"] = full["kl"] / n_pos
    res["full_ce"] = full["ce"] / n_pos
    pl = res["per_layer"].values()
    res["mean_fvu"] = sum(r["fvu"] for r in pl) / len(layers)
    if single_layer:
        res["mean_splice_kl"] = sum(r["splice_kl"] for r in pl) / len(layers)
    return res
