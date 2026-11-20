"""J-lens vectors and token helpers.

Convention (see CONVENTIONS.md): the J-lens vector for token ``w`` at layer ``l``
is ``u_{w,l} = J_l^T (g * W_U[w])`` where ``g`` is the final RMSNorm gain. Since
the lens readout is ``W_U (g * Jh / rms(Jh))``, ranking tokens by ``u_{w,l} . h``
reproduces the lens's own token ranking exactly (the ``rms`` factor is a
positive per-position scalar).
"""

from __future__ import annotations

import torch
from jlens.hooks import ActivationRecorder
from jlens.lens import JacobianLens


def final_norm(model):
    return getattr(model, "_final_norm", None) or model.norm


def lm_head(model):
    return getattr(model, "_lm_head", None) or model.lm_head


def norm_gain(model) -> torch.Tensor:
    """Diagonal gain ``g`` of the final RMSNorm, read off as ``norm(1)`` (exact
    for RMSNorm up to the eps term; covers Gemma's ``(1 + w)`` parameterization)."""
    norm = final_norm(model)
    if isinstance(norm, torch.nn.LayerNorm):
        raise TypeError("norm_gain assumes an RMSNorm final norm, got LayerNorm")
    param = next(norm.parameters())
    ones = torch.ones(1, model.d_model, device=param.device, dtype=param.dtype)
    with torch.no_grad():
        return norm(ones).float()[0]


def effective_unembed(model) -> torch.Tensor:
    """``W_U * g``: [vocab, d_model] fp32 on the LM-head device."""
    return lm_head(model).weight.float() * norm_gain(model)[None, :]


class LensVectors:
    """Per-layer J-lens dictionaries, computed lazily and cached.

    ``raw(l)`` is ``W_eff @ J_l`` ([vocab, d]); ``unit(l)`` row-normalizes it.

    With ``center=True`` the vocabulary-mean row of ``W_eff`` is subtracted
    first. That shifts every token's lens score at a position by the same
    constant, so lens rankings and readouts are unchanged, but it removes the
    shared component that all lens vectors otherwise have in common.
    """

    def __init__(self, model, lens: JacobianLens, *, device="cuda", cache_layers: int = 4,
                 center: bool = False):
        self.model = model
        self.lens = lens
        self.device = device
        self.center = center
        W = effective_unembed(model).to(device)
        self.W_eff = W - W.mean(0, keepdim=True) if center else W
        self._J = {l: J.to(device) for l, J in lens.jacobians.items()}
        self._cache: dict[tuple[int, bool], torch.Tensor] = {}
        self._cache_layers = cache_layers

    def J(self, layer: int) -> torch.Tensor:
        return self._J[layer]

    def _get(self, layer: int, unit: bool) -> torch.Tensor:
        key = (layer, unit)
        if key not in self._cache:
            if len(self._cache) >= 2 * self._cache_layers:
                self._cache.pop(next(iter(self._cache)))
            U = self.W_eff @ self.J(layer)
            if unit:
                U = U / U.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            self._cache[key] = U
        return self._cache[key]

    def raw(self, layer: int) -> torch.Tensor:
        return self._get(layer, unit=False)

    def unit(self, layer: int) -> torch.Tensor:
        return self._get(layer, unit=True)

    def vectors(self, layer: int, token_ids, *, unit: bool = True) -> torch.Tensor:
        """Lens vectors for ``token_ids`` at ``layer`` without materializing the
        full dictionary: [n, d]."""
        ids = torch.as_tensor(token_ids, device=self.device)
        U = self.W_eff[ids] @ self.J(layer)
        return U / U.norm(dim=-1, keepdim=True) if unit else U

    def scores(self, layer: int, h: torch.Tensor) -> torch.Tensor:
        """Lens scores ``u_w . h`` for residuals ``h`` [..., d]: [..., vocab].
        Same ranking as the lens readout."""
        return (h.float() @ self.J(layer).T) @ self.W_eff.T


def token_variants(tok, word: str, *, cases: bool = True) -> list[int]:
    """Single-token ids for ``word`` with and without a leading space (and in
    lower/Capitalized case when ``cases``)."""
    forms = {word}
    if cases:
        forms |= {word.lower(), word.capitalize()}
    ids = set()
    for form in forms:
        for text in (" " + form, form):
            enc = tok.encode(text, add_special_tokens=False)
            if len(enc) == 1:
                ids.add(enc[0])
    return sorted(ids)


def first_token_ids(tok, word: str) -> list[int]:
    """First-token ids of ``word`` in all surface variants; used to score whether
    a next-token prediction starts the expected answer."""
    ids = set()
    for form in {word, word.lower(), word.capitalize()}:
        for text in (" " + form, form):
            enc = tok.encode(text, add_special_tokens=False)
            if enc:
                ids.add(enc[0])
    return sorted(ids)


def primary_token(tok, word: str) -> int | None:
    """Preferred single token for ``word``: `` word`` if single-token, else
    ``word``; ``None`` if neither is a single token."""
    for text in (" " + word, word):
        enc = tok.encode(text, add_special_tokens=False)
        if len(enc) == 1:
            return enc[0]
    return None


@torch.no_grad()
def mean_residual_norms(model, texts, layers, *, skip_first: int = 16, max_length: int = 128):
    """Mean residual L2 norm per layer over positions past the attention sinks."""
    sums = {l: 0.0 for l in layers}
    count = 0
    for text in texts:
        ids = model.encode(text, max_length=max_length)
        with ActivationRecorder(model.layers, at=layers) as rec:
            model.forward(ids)
        for l in layers:
            sums[l] += rec.activations[l][0, skip_first:-1].float().norm(dim=-1).sum().item()
        count += ids.shape[1] - 1 - skip_first
    return {l: sums[l] / count for l in layers}
