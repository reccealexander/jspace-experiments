"""Sparse non-negative decomposition onto the J-lens dictionary.

The paper defines the J-space as sparse *non-negative* combinations of J-lens
vectors (cones), but its distance ``d_F`` uses orthogonal projection onto the
*span* of the chosen atoms. We report both: the cone residual (NNLS on the
support) and the span residual (unconstrained least squares on the same
support), so the two definitions can be compared directly.

Solver: non-negative orthogonal matching pursuit (NN-OMP). Each step adds the
atom with the largest positive correlation with the current residual, then
refits all coefficients on the support with batched projected-gradient NNLS.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Decomposition:
    support: torch.Tensor  # [n, k] token ids (-1 where the pursuit stopped early)
    coef: torch.Tensor  # [n, k] non-negative coefficients (unit atoms)
    cone_residual: torch.Tensor  # [n] ||x - A c||, c >= 0
    span_residual: torch.Tensor  # [n] ||x - Pi_span(A) x||
    norm: torch.Tensor  # [n] ||x||

    @property
    def cone_fve(self) -> torch.Tensor:
        """Fraction of ||x||^2 explained by the cone fit."""
        return 1 - (self.cone_residual / self.norm) ** 2

    @property
    def span_fve(self) -> torch.Tensor:
        return 1 - (self.span_residual / self.norm) ** 2


def nnls_pg(A: torch.Tensor, x: torch.Tensor, n_iter: int = 300) -> torch.Tensor:
    """Batched NNLS ``min_c ||A c - x||, c >= 0`` by accelerated projected
    gradient. ``A`` [n, d, k], ``x`` [n, d] -> ``c`` [n, k]."""
    G = A.transpose(1, 2) @ A  # [n, k, k]
    b = (A.transpose(1, 2) @ x[..., None])[..., 0]  # [n, k]
    step = 1.0 / torch.linalg.eigvalsh(G)[:, -1].clamp_min(1e-8)  # [n]
    c = torch.zeros_like(b)
    y, t = c.clone(), 1.0
    for _ in range(n_iter):
        grad = (G @ y[..., None])[..., 0] - b
        c_next = (y - step[:, None] * grad).clamp_min(0)
        t_next = (1 + (1 + 4 * t * t) ** 0.5) / 2
        y = c_next + ((t - 1) / t_next) * (c_next - c)
        c, t = c_next, t_next
    return c


@torch.no_grad()
def nn_omp(x: torch.Tensor, D: torch.Tensor, k: int, *,
           token_mask: torch.Tensor | None = None, nnls_iter: int = 300) -> Decomposition:
    """Decompose rows of ``x`` [n, d] onto unit-norm dictionary ``D`` [vocab, d]
    with at most ``k`` atoms and non-negative coefficients."""
    x = x.float()
    n = x.shape[0]
    support = torch.full((n, k), -1, dtype=torch.long, device=x.device)
    coef = torch.zeros(n, k, device=x.device)
    active = torch.ones(n, dtype=torch.bool, device=x.device)
    r = x.clone()
    for step in range(k):
        corr = r @ D.T  # [n, vocab]
        if token_mask is not None:
            corr = corr.masked_fill(~token_mask[None, :], float("-inf"))
        if step > 0:
            prev = support[:, :step].clamp_min(0)
            corr = corr.scatter(1, prev, float("-inf"))
        best_val, best_id = corr.max(dim=-1)
        active &= best_val > 0
        if not active.any():
            break
        support[:, step] = torch.where(active, best_id, -1)
        A = D[support[:, : step + 1].clamp_min(0)].transpose(1, 2)  # [n, d, s]
        A = A * (support[:, None, : step + 1] >= 0)  # zero out inactive slots
        c = nnls_pg(A, x, n_iter=nnls_iter)
        coef[:, : step + 1] = c
        r = x - (A @ c[..., None])[..., 0]

    s = int((support >= 0).any(0).sum())
    A = D[support[:, :s].clamp_min(0)].transpose(1, 2) * (support[:, None, :s] >= 0)
    cone_res = (x - (A @ coef[:, :s, None])[..., 0]).norm(dim=-1)
    # pinv handles the rank-deficient rows where the pursuit stopped early
    span_coef = torch.linalg.pinv(A) @ x[..., None]
    span_res = (x - (A @ span_coef)[..., 0]).norm(dim=-1)
    return Decomposition(support=support, coef=coef, cone_residual=cone_res,
                         span_residual=span_res, norm=x.norm(dim=-1))
