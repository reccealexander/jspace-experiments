"""Directional Jacobian-lens quantities, for models whose lens has not been (re)fitted.

The jlens estimator (pinned 581d398) is, per prompt,
``J_l[i, :] = mean_{p valid} sum_{p' valid} d h_final[p', i] / d h_l[p]`` (valid = positions
``skip_first .. T-2``), then the mean over prompts. Fitting all of ``J_l`` costs d backward
passes per prompt (about 18 h for Qwen3-8B on the Spark). We only ever need it along a few
directions, so:

* ``jvp_lens(model, prompts, layer, V)`` -> rows ``J_l v`` (forward-mode AD: the tangent ``v``
  is set at every valid source position, the output tangent is summed over valid targets and
  divided by the number of valid positions; by linearity this is exactly the estimator above).
* ``vjp_lens(model, prompts, layer, U)`` -> rows ``J_l^T u`` (one backward pass with cotangent
  ``u`` at every valid target; the source gradient is averaged over valid positions). With
  ``u = W_eff[w]`` this is the J-lens vector of token w for the modified model.

Both match ``jlens.fit`` on the same prompts to float precision (tests/test_jdir.py).
Forward-mode AD needs ops with forward derivatives: load models with
``attn_implementation="eager"`` for ``jvp_lens``.
"""

from __future__ import annotations

import torch
import torch.autograd.forward_ad as fwAD
from jlens.hooks import ActivationRecorder

SKIP_FIRST = 16


def valid_mask(T: int, skip_first: int = SKIP_FIRST) -> torch.Tensor:
    m = torch.zeros(T, dtype=torch.bool)
    m[skip_first:T - 1] = True
    return m


def _tensor(out):
    return out if torch.is_tensor(out) else out[0]


def jvp_lens(model, prompts: list[torch.Tensor], layer: int, V: torch.Tensor, *,
             skip_first: int = SKIP_FIRST, batch: int = 8) -> torch.Tensor:
    """``J_l v`` for each row of ``V`` [m, d] (fp32 [m, d]), averaged over ``prompts`` (list of
    [1, T] input ids). ``model`` is a jlens LensModel (e.g. ``jlens.from_hf``)."""
    final = model.n_layers - 1
    V = V.float()
    if layer == final:
        return V.clone()
    acc = torch.zeros_like(V)
    n = 0
    for ids in prompts:
        T = ids.shape[1]
        mask = valid_mask(T, skip_first)
        if not mask.any():
            continue
        dev_mask = mask.to(ids.device)
        for s in range(0, len(V), batch):
            Vb = V[s:s + batch]
            m = len(Vb)
            store = {}

            def inject(module, inputs, output, Vb=Vb, m=m):
                h = _tensor(output)
                tangent = torch.zeros_like(h)
                tangent[:, dev_mask] = Vb.to(h.device, h.dtype)[:, None, :]
                dual = fwAD.make_dual(h, tangent)
                return dual if torch.is_tensor(output) else (dual, *output[1:])

            def record(module, inputs, output):
                store["t"] = fwAD.unpack_dual(_tensor(output)).tangent

            with torch.no_grad(), fwAD.dual_level():
                h1 = model.layers[layer].register_forward_hook(inject)
                h2 = model.layers[final].register_forward_hook(record)
                try:
                    model.forward(ids.expand(m, T))
                finally:
                    h1.remove()
                    h2.remove()
            t = store["t"]
            if t is None:
                raise RuntimeError("no tangent reached the final layer (op without forward AD?)")
            acc[s:s + m] += t[:, dev_mask].float().sum(1).to(acc.device) / mask.sum()
        n += 1
    if n == 0:
        raise ValueError("no prompt long enough for the valid-position window")
    return acc / n


def vjp_lens(model, prompts: list[torch.Tensor], layer: int, U: torch.Tensor, *,
             skip_first: int = SKIP_FIRST, batch: int = 8) -> torch.Tensor:
    """``J_l^T u`` for each row of ``U`` [m, d]."""
    final = model.n_layers - 1
    U = U.float()
    if layer == final:
        return U.clone()
    acc = torch.zeros_like(U)
    n = 0
    for ids in prompts:
        T = ids.shape[1]
        mask = valid_mask(T, skip_first)
        if not mask.any():
            continue
        dev_mask = mask.to(ids.device)
        for s in range(0, len(U), batch):
            Ub = U[s:s + batch]
            m = len(Ub)
            with torch.enable_grad(), ActivationRecorder(model.layers, at=[layer, final], start_graph_at=layer) as rec:
                model.forward(ids.expand(m, T))
                h_l, h_f = rec.activations[layer], rec.activations[final]
                cot = torch.zeros_like(h_f)
                cot[:, dev_mask] = Ub.to(h_f.device, h_f.dtype)[:, None, :]
                (g,) = torch.autograd.grad(h_f, h_l, cot)
            acc[s:s + m] += g[:, dev_mask].float().mean(1).to(acc.device)
        n += 1
    if n == 0:
        raise ValueError("no prompt long enough for the valid-position window")
    return acc / n


def readout_scores(W_eff: torch.Tensor, Jv: torch.Tensor) -> torch.Tensor:
    """Lens token scores of transported vectors ``Jv`` [m, d]: ``W_eff @ Jv`` -> [m, vocab]
    (same ranking as ``lm_head(final_norm(Jv))`` up to the positive rms factor)."""
    return Jv.float().to(W_eff.device) @ W_eff.T
