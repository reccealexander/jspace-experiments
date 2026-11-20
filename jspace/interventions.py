"""Residual-stream interventions at block outputs (the same point jlens records).

Each intervention is a function ``edit(layer, h) -> h`` applied to the block
output ``h`` [batch, seq, d] at the chosen layers; ``positions`` restricts it to
a subset of sequence positions.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager

import torch
from jlens.hooks import ActivationRecorder

Edit = Callable[[int, torch.Tensor], torch.Tensor]


@contextmanager
def residual_edits(model, edits: dict[int, Edit]):
    """Apply ``edits[layer](layer, h)`` to the output of each listed block."""

    def make_hook(layer: int, fn: Edit):
        def hook(module, inputs, output):
            if torch.is_tensor(output):
                return fn(layer, output)
            return (fn(layer, output[0]), *output[1:])

        return hook

    handles = [model.layers[l].register_forward_hook(make_hook(l, fn)) for l, fn in edits.items()]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def final_logits(model, input_ids, edits: dict[int, Edit] | None = None) -> torch.Tensor:
    """Model logits [seq, vocab] (fp32) under the given edits."""
    final = model.n_layers - 1
    with residual_edits(model, edits or {}), ActivationRecorder(model.layers, at=[final]) as rec:
        model.forward(input_ids)
    return model.unembed(rec.activations[final][0]).float()


@torch.no_grad()
def residuals(model, input_ids, layers: Sequence[int], edits: dict[int, Edit] | None = None):
    """Block outputs at ``layers`` (fp32): {layer: [seq, d]}."""
    with residual_edits(model, edits or {}), ActivationRecorder(model.layers, at=layers) as rec:
        model.forward(input_ids)
    return {l: rec.activations[l][0].float() for l in layers}


@torch.no_grad()
def residuals_batched(model, input_ids, layers: Sequence[int], edits: dict[int, Edit] | None = None):
    """Like :func:`residuals` but keeps the batch axis: {layer: [batch, seq, d]}."""
    with residual_edits(model, edits or {}), ActivationRecorder(model.layers, at=layers) as rec:
        model.forward(input_ids)
    return {l: rec.activations[l].float() for l in layers}


def _position_mask(h: torch.Tensor, positions: Iterable[int] | None) -> torch.Tensor:
    mask = torch.zeros(h.shape[-2], dtype=torch.bool, device=h.device)
    if positions is None:
        mask[:] = True
    else:
        mask[list(positions)] = True
    return mask


def steer(vectors: dict[int, torch.Tensor], scale: dict[int, float], alpha: float,
          positions=None) -> Edit:
    """``h <- h + alpha * scale[l] * v_l`` with ``v_l`` unit-normalized; ``scale``
    is typically the layer's mean residual norm (paper/repo convention)."""

    def edit(layer, h):
        v = vectors[layer]
        v = (v / v.norm()).to(h.dtype)
        m = _position_mask(h, positions)[:, None].to(h.dtype)
        return h + alpha * scale[layer] * m * v

    return edit


def swap(source: dict[int, torch.Tensor], target: dict[int, torch.Tensor], *,
         alpha: float = 1.0, positions=None) -> Edit:
    """Coordinate-swap patch (paper Methods): with ``V = [v_s v_t]`` and
    ``c = V^+ h``, set ``h <- h + alpha * V (sigma(c) - c)`` where ``sigma``
    swaps the two coordinates. The orthogonal complement of span(V) is unchanged."""

    def edit(layer, h):
        V = torch.stack([source[layer], target[layer]], dim=1).float()  # [d, 2]
        V_pinv = torch.linalg.pinv(V)  # [2, d]
        hf = h.float()
        c = hf @ V_pinv.T  # [..., 2]
        delta = (c.flip(-1) - c) @ V.T
        m = _position_mask(h, positions)[:, None].float()
        return (hf + alpha * m * delta).to(h.dtype)

    return edit


def swap_clamped(source: dict[int, torch.Tensor], target: dict[int, torch.Tensor],
                 clean: dict[int, torch.Tensor], *, alpha: float = 1.0, positions=None) -> Edit:
    """Clamped coordinate swap, safe to apply at many consecutive layers.

    With ``V = [v_s v_t]``, the two coordinates of the edited residual are set to
    the *clean-run* coordinates swapped: ``c* = c_clean + alpha (sigma(c_clean) -
    c_clean)``, i.e. ``h <- h + V (c* - V^+ h)``. Unlike :func:`swap`, re-applying
    it at the next layer does not undo (alpha=1) or compound (alpha>1) the
    previous layer's edit. ``clean[l]`` is the clean residual [seq, d] at layer l.
    """

    def edit(layer, h):
        V = torch.stack([source[layer], target[layer]], dim=1).float()  # [d, 2]
        V_pinv = torch.linalg.pinv(V)
        c_clean = clean[layer].float() @ V_pinv.T  # [seq, 2]
        c_star = c_clean + alpha * (c_clean.flip(-1) - c_clean)
        hf = h.float()
        delta = (c_star - hf @ V_pinv.T) @ V.T
        m = _position_mask(h, positions)[:, None].float()
        return (hf + m * delta).to(h.dtype)

    return edit


def project_out(h: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
    """Remove from each row of ``h`` [n, d] its projection onto the span of the
    per-row ``directions`` [n, k, d]."""
    Q, _ = torch.linalg.qr(directions.transpose(-1, -2))  # [n, d, k]
    coef = torch.einsum("ndk,nd->nk", Q, h)
    return h - torch.einsum("ndk,nk->nd", Q, coef)


def ablate_topk(lens_vectors, k: int, *, exclude: torch.Tensor | None = None,
                positions=None, token_mask: torch.Tensor | None = None) -> Edit:
    """J-space ablation: at each position, find the top-``k`` tokens by lens
    score and project the residual off the span of their unit lens vectors.

    ``exclude`` [seq, n_ex] holds per-position token ids never ablated (the
    paper excludes the clean top-10 output tokens). ``token_mask`` [vocab] bool
    restricts candidates (e.g. to word-like tokens)."""

    def edit(layer, h):
        hf = h[0].float()  # batch size 1
        scores = lens_vectors.scores(layer, hf)  # [seq, vocab]
        if token_mask is not None:
            scores = scores.masked_fill(~token_mask[None, :], float("-inf"))
        if exclude is not None:
            scores = scores.scatter(1, exclude.to(scores.device), float("-inf"))
        top = scores.topk(k, dim=-1).indices  # [seq, k]
        dirs = lens_vectors.unit(layer)[top]  # [seq, k, d]
        ablated = project_out(hf, dirs)
        m = _position_mask(h, positions)[:, None]
        out = torch.where(m, ablated, hf)
        return out[None].to(h.dtype)

    return edit
