"""J-lens broadcast heads from the weights alone (after 2607.15495 section 4.3.2).

For head h at layer l, the OV map reads the normed residual after block l-1:
OV_h(u) = W_O[:, h] W_V[kv(h)] (w_ln * u). Its gain on a population of unit
directions is the mean ||OV_h(u)||, normalized by the head's mean gain on isotropic
random directions. Broadcast heads are the top fraction of heads in the readout
band by J-lens gain. (The paper's second metric, label preservation, is not
computed here.)
"""

from __future__ import annotations

import torch


@torch.no_grad()
def ov_gains(model, dirs, layers, token_ids, *, n_random=512, seed=0):
    """{layer: [H] gain ratio of J-lens vectors (from layer-1's lens) over random}."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out = {}
    for l in layers:
        src = l - 1
        if src not in dirs.lens.jacobians:
            continue
        att = model.layers[l].self_attn
        w_ln = model.layers[l].input_layernorm.weight.float()
        U = dirs.jlens(src, token_ids).float()
        R = torch.randn(n_random, model.d_model, generator=gen).to(U.device)
        R = R / R.norm(dim=-1, keepdim=True)
        H, Hkv, dh = att.config.num_attention_heads, att.config.num_key_value_heads, att.head_dim
        Wv = att.v_proj.weight.float().view(Hkv, dh, -1)
        Wo = att.o_proj.weight.float().view(-1, H, dh)
        rep = H // Hkv
        gains = []
        for X in (U, R):
            V = torch.einsum("kcd,nd->nkc", Wv, X * w_ln)  # [n, Hkv, dh]
            V = V.repeat_interleave(rep, dim=1)  # [n, H, dh]
            O = torch.einsum("ehc,nhc->nhe", Wo, V)  # [n, H, d]
            gains.append(O.norm(dim=-1).mean(0))
        out[l] = (gains[0] / gains[1]).cpu()
    return out


def broadcast_heads(gains: dict, frac=0.01):
    flat = [(float(g), l, h) for l, gs in gains.items() for h, g in enumerate(gs)]
    flat.sort(reverse=True)
    k = max(1, round(frac * len(flat)))
    return [(l, h, g) for g, l, h in flat[:k]]
