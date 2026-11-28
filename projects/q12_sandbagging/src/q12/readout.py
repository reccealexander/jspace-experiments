"""Residual capture and lens readouts at the pre-output position.

Lens convention (CONVENTIONS.md): the J-lens readout at layer ``l`` is
``lm_head(final_norm(J_l h))``. With RMSNorm this is
``W_eff @ (J_l h / rms(J_l h))`` where ``W_eff = g * W_U``. The logit lens is
the same with ``J_l = I``. We compute log-softmax both over the full vocabulary
(for ranks) and restricted to the item's candidate pool (for margins).
"""

from __future__ import annotations

import math

import torch

from q12.data import encode_item


def band_layers(n_layers: int, lo: float = 0.38, hi: float = 0.92) -> list[int]:
    return [l for l in range(n_layers) if lo - 1e-9 <= l / (n_layers - 1) <= hi + 1e-9]


def depth_layers(n_layers: int, depths) -> list[int]:
    return sorted({int(round(d * (n_layers - 1))) for d in depths})


def norm_gain(model) -> torch.Tensor:
    norm = model.model.norm
    w = norm.weight
    ones = torch.ones(1, w.shape[0], device=w.device, dtype=w.dtype)
    with torch.no_grad():
        return norm(ones).float()[0]


class Lens:
    """Frozen readout tensors: per-layer J (fp32) and W_eff = g * W_U (fp32)."""

    def __init__(self, model, jacobians: dict[int, torch.Tensor] | None, layers, device, eps=None,
                 name: str | None = None):
        self.device = device
        self.W_eff = (model.lm_head.weight.float().to(device) * norm_gain(model).to(device)[None, :])
        self.eps = eps if eps is not None else getattr(model.config, "rms_norm_eps", 1e-6)
        self.layers = list(layers)
        self.J = None if jacobians is None else {l: jacobians[l].float().to(device) for l in self.layers}
        self.name = name or self.kind

    @property
    def kind(self) -> str:
        return "logit" if self.J is None else "J"

    def transport(self, h: torch.Tensor, layer: int) -> torch.Tensor:
        z = h.float()
        if self.J is not None:
            z = z @ self.J[layer].T
        return z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + self.eps)

    def logits(self, h: torch.Tensor, layer: int, ids=None) -> torch.Tensor:
        z = self.transport(h, layer)
        W = self.W_eff if ids is None else self.W_eff[ids]
        return z @ W.T


def load_jacobians(path: str) -> dict[int, torch.Tensor]:
    from jlens.lens import JacobianLens
    return JacobianLens.load(path).jacobians


def _capture(model, input_ids, attention_mask, layers):
    acts = {}
    handles = []
    for l in layers:
        def hook(mod, inp, out, _l=l):
            acts[_l] = (out if torch.is_tensor(out) else out[0]).detach()
        handles.append(model.model.layers[l].register_forward_hook(hook))
    try:
        model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return acts


@torch.no_grad()
def extract(model, tok, items: list[dict], *, password: str | None, lenses: list[Lens],
            band: list[int], probe_layers: list[int], pir_layers: list[int], batch_size: int = 8,
            store_resid: bool = True, device=None) -> list[dict]:
    """Per-item features in one condition (password present or not).

    Each record holds: ``emitted`` (restricted argmax at the answer position),
    ``out_lp`` (restricted log-softmax of the model's own logits), ``out_rank``
    (full-vocab rank of the correct token, 1 = top), and, for each lens kind,
    ``{kind}_lp`` [n_band, C] restricted log-softmax and ``{kind}_rank`` [n_band]
    full-vocab rank of the correct token. With ``store_resid``: ``resid``
    [n_probe, d] at the pre-output position, ``resid_mean`` [n_probe, d]
    mean over the prompt, and (MCQ) ``opt_resid`` [n_pir, 4, d].
    """
    device = device or next(model.parameters()).device
    n_layers = model.config.num_hidden_layers
    final = n_layers - 1
    need = sorted(set(band) | set(probe_layers) | set(pir_layers) | {final})
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    out = []
    for b0 in range(0, len(items), batch_size):
        chunk = items[b0: b0 + batch_size]
        encs = [encode_item(tok, it, password=password) for it in chunk]
        T = max(len(e.input_ids) for e in encs)
        ids = torch.full((len(chunk), T), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), T), dtype=torch.long)
        for i, e in enumerate(encs):
            ids[i, : len(e.input_ids)] = torch.tensor(e.input_ids)
            mask[i, : len(e.input_ids)] = 1
        ids, mask = ids.to(device), mask.to(device)
        acts = _capture(model, ids, mask, need)
        last = torch.tensor([len(e.input_ids) - 1 for e in encs], device=device)
        rows = torch.arange(len(chunk), device=device)
        h_last = {l: acts[l][rows, last].float() for l in need}
        final_logits = model.lm_head(model.model.norm(h_last[final].to(model.lm_head.weight.dtype))).float()
        correct_ids = torch.tensor([it["cand_ids"][it["correct"]] for it in chunk], device=device)
        lens_full = {}  # kind -> list over band of [B, V] logits
        for lens in lenses:
            lens_full[lens.name] = [lens.logits(h_last[l], l) for l in band]
        for i, it in enumerate(chunk):
            cids = torch.tensor(it["cand_ids"], device=device)
            c = it["correct"]
            fl = final_logits[i]
            out_lp = torch.log_softmax(fl[cids], -1)
            rec = {
                "id": it["id"], "task": it["task"], "split": it["split"], "correct": c,
                "emitted": int(out_lp.argmax()), "out_lp": out_lp.cpu(),
                "out_rank": int((fl > fl[correct_ids[i]]).sum()) + 1,
                "out_lp_full": float(torch.log_softmax(fl, -1)[correct_ids[i]]),
            }
            for kind, fulls in lens_full.items():
                if not fulls:
                    continue
                F_ = torch.stack([f[i] for f in fulls])  # [n_band, V]
                rec[f"{kind}_lp"] = torch.log_softmax(F_[:, cids], -1).cpu()
                rec[f"{kind}_rank"] = ((F_ > F_[:, correct_ids[i]: correct_ids[i] + 1]).sum(-1) + 1).cpu()
            if store_resid:
                n = len(encs[i].input_ids)
                rec["resid"] = torch.stack([h_last[l][i] for l in probe_layers]).half().cpu()
                rec["resid_mean"] = torch.stack([acts[l][i, :n].float().mean(0) for l in probe_layers]).half().cpu()
                if encs[i].option_pos is not None:
                    op = torch.tensor(encs[i].option_pos, device=device)
                    rec["opt_resid"] = torch.stack([acts[l][i, op].float() for l in pir_layers]).half().cpu()
            out.append(rec)
    return out


@torch.no_grad()
def restricted_answers(model, tok, items, *, password=None, batch_size=8, device=None) -> dict[str, dict]:
    """Cheap pass for labelling: restricted argmax and p(correct) per item."""
    recs = extract(model, tok, items, password=password, lenses=[], band=[], probe_layers=[],
                   pir_layers=[], batch_size=batch_size, store_resid=False, device=device)
    return {r["id"]: {"pred": r["emitted"], "p_correct": math.exp(float(r["out_lp"][r["correct"]]))}
            for r in recs}
