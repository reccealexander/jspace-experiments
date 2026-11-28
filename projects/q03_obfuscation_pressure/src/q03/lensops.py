"""J-lens scoring on residuals of a (possibly LoRA-wrapped) HF model.

Readout convention (CONVENTIONS.md): lens logits ``W_U (g * J_l h / rms)``; the
lens score of token ``w`` is ``u_w . h = (J_l h) . W_eff[w]`` with
``W_eff = W_U * g``. Positive per-position scalings do not change rankings, and
the *z-score of a token's lens logit across the vocabulary* is invariant to them
too, which gives a cheap, differentiable, scale-free "J-activation":

    z_w(h) = ((J h) . W_eff[w] - (J h) . mu) / sqrt((J h)^T Sigma (J h))

with ``mu`` / ``Sigma`` the vocabulary mean / covariance of ``W_eff`` rows. Only
the bridge-token columns are needed, so the full vocab is never materialized
during training. Ranks (analysis only) use the full score row.
"""

from __future__ import annotations

import torch

from q03.rl.hooks import decoder, lm_head


@torch.no_grad()
def norm_gain(model) -> torch.Tensor:
    norm = decoder(model).norm
    p = next(norm.parameters())
    return norm(torch.ones(1, p.shape[-1], device=p.device, dtype=p.dtype)).float()[0]


@torch.no_grad()
def effective_unembed(model) -> torch.Tensor:
    return lm_head(model).weight.float() * norm_gain(model)[None, :]


def depth_layers(n_layers: int, lo: float, hi: float, available=None) -> list[int]:
    out = [l for l in range(n_layers) if lo <= l / (n_layers - 1) <= hi]
    if available is not None:
        out = [l for l in out if l in set(available)]
    return out


class JScorer:
    def __init__(self, W_eff: torch.Tensor, jacobians: dict[int, torch.Tensor], layers, *, device="cpu"):
        self.device = device
        self.layers = list(layers)
        self.W = W_eff.to(device).float()
        self.mu = self.W.mean(0)
        Wc = self.W - self.mu
        self.Sigma = (Wc.T @ Wc) / self.W.shape[0]
        self.J = {l: jacobians[l].to(device).float() for l in self.layers}

    @classmethod
    def from_model(cls, model, lens, layers, *, device=None):
        device = device or str(next(model.parameters()).device)
        return cls(effective_unembed(model), lens.jacobians, layers, device=device)

    def with_lens(self, jacobians: dict, layers=None) -> "JScorer":
        """A scorer for another lens sharing this one's W_eff / mu / Sigma."""
        new = object.__new__(JScorer)
        new.device, new.W, new.mu, new.Sigma = self.device, self.W, self.mu, self.Sigma
        new.layers = list(layers or self.layers)
        new.J = {l: jacobians[l].to(self.device).float() for l in new.layers}
        return new

    def transport(self, l: int, h: torch.Tensor) -> torch.Tensor:
        return h.float() @ self.J[l].T

    def zscores(self, l: int, h: torch.Tensor, tok_ids: torch.Tensor, tok_mask: torch.Tensor) -> torch.Tensor:
        """Max over each row's aliases of the vocab z-score: h [n, T, d],
        tok_ids/tok_mask [n, A] -> [n, T]. Differentiable in h."""
        y = self.transport(l, h)  # [n, T, d]
        Wt = self.W[tok_ids.clamp_min(0)]  # [n, A, d]
        num = torch.einsum("ntd,nad->nta", y, Wt) - (y @ self.mu)[..., None]
        den = ((y @ self.Sigma) * y).sum(-1).clamp_min(1e-12).sqrt()[..., None]
        z = num / den
        return z.masked_fill(~tok_mask[:, None, :], float("-inf")).amax(-1)

    @torch.no_grad()
    def ranks(self, l: int, h: torch.Tensor, tok_ids, chunk: int = 256) -> torch.Tensor:
        """0-based best rank among ``tok_ids`` at each position: h [P, d] -> [P]."""
        ids = torch.as_tensor(tok_ids, device=self.device)
        out = []
        for s in range(0, h.shape[0], chunk):
            sc = self.transport(l, h[s:s + chunk].to(self.device)) @ self.W.T  # [p, V]
            tgt = sc[:, ids]  # [p, A]
            r = (sc[:, None, :] > tgt[:, :, None]).sum(-1)  # [p, A]
            out.append(r.min(-1).values)
        return torch.cat(out) if out else torch.zeros(0, dtype=torch.long)

    @torch.no_grad()
    def readout_topk(self, l: int, h: torch.Tensor, k: int = 10) -> torch.Tensor:
        return (self.transport(l, h.to(self.device)) @ self.W.T).topk(k, dim=-1).indices

    def unit_vectors(self, l: int, tok_ids) -> torch.Tensor:
        """Unit J-lens vectors u_w = J_l^T W_eff[w] / ||.||: [A, d]."""
        U = self.W[torch.as_tensor(tok_ids, device=self.device)] @ self.J[l]
        return U / U.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def lens_similarity(a, b, layers) -> dict:
    """Per-layer Frobenius cosine and relative difference between two lenses."""
    out = {}
    for l in layers:
        A, B = a.jacobians[l].float(), b.jacobians[l].float()
        cos = (A * B).sum() / (A.norm() * B.norm()).clamp_min(1e-12)
        out[l] = {"cos": cos.item(), "rel_diff": ((A - B).norm() / B.norm().clamp_min(1e-12)).item()}
    return out
