"""Matrix-free symmetric eigensolvers: block Lanczos (block Krylov + Rayleigh-Ritz with full
reorthogonalization) and Hutchinson trace estimation.

``matvec`` maps Q [d, b] (fp64) to A Q [d, b] (fp64). A must be symmetric (it may be
indefinite: use ``which='LM'`` to rank by |lambda|, as in 2610.16084's Definition 1).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Eig:
    values: torch.Tensor      # [k] fp64, sorted by `which`
    vectors: torch.Tensor     # [d, k] fp64, orthonormal columns
    residuals: torch.Tensor   # [k] ||A x - lambda x|| / max(|lambda|, tiny)
    n_matvec: int
    krylov_dim: int
    ritz_all: torch.Tensor    # all Ritz values of the Krylov space (for diagnostics)


def _orth_against(W: torch.Tensor, Q: torch.Tensor | None) -> torch.Tensor:
    if Q is None or Q.shape[1] == 0:
        return W
    for _ in range(2):  # twice is enough (Kahan / Parlett)
        W = W - Q @ (Q.T @ W)
    return W


def block_lanczos(matvec, d: int, k: int, *, block: int = 16, iters: int = 4, which: str = "LA",
                  seed: int = 0, device="cpu", start: torch.Tensor | None = None, tol_rank: float = 1e-10) -> Eig:
    """Top-k eigenpairs of a symmetric operator from the block Krylov space
    span{Omega, A Omega, ..., A^(iters-1) Omega}, Omega [d, block] Gaussian.

    Every basis block's image A Q_i is stored, so the Rayleigh-Ritz matrix Q^T A Q is formed
    exactly with ``block * iters`` matvecs (no extra pass). which: 'LA' largest algebraic,
    'LM' largest magnitude, 'SA' smallest algebraic.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    Om = torch.randn(d, block, generator=g, dtype=torch.float64).to(device) if start is None \
        else start.to(device, torch.float64)
    Qi, _ = torch.linalg.qr(Om)
    Qs, AQs = [], []
    n_mv = 0
    for it in range(iters):
        W = matvec(Qi)
        n_mv += Qi.shape[1]
        Qs.append(Qi)
        AQs.append(W)
        if it == iters - 1:
            break
        Qcat = torch.cat(Qs, 1)
        W = _orth_against(W, Qcat)
        Qn, R = torch.linalg.qr(W)
        keep = R.diagonal().abs() > tol_rank * max(1.0, R.diagonal().abs().max().item())
        if keep.sum() == 0:
            break
        Qi = _orth_against(Qn[:, keep], Qcat)
        Qi, _ = torch.linalg.qr(Qi)
    Q = torch.cat(Qs, 1)
    AQ = torch.cat(AQs, 1)
    Tm = Q.T @ AQ
    Tm = 0.5 * (Tm + Tm.T)
    evals, S = torch.linalg.eigh(Tm)
    if which == "LA":
        order = torch.argsort(evals, descending=True)
    elif which == "SA":
        order = torch.argsort(evals)
    elif which == "LM":
        order = torch.argsort(evals.abs(), descending=True)
    else:
        raise ValueError(which)
    order = order[:k]
    lam = evals[order]
    X = Q @ S[:, order]
    AX = AQ @ S[:, order]
    res = (AX - X * lam[None]).norm(dim=0) / lam.abs().clamp_min(1e-300)
    return Eig(values=lam, vectors=X, residuals=res, n_matvec=n_mv, krylov_dim=Q.shape[1], ritz_all=evals)


def hutchinson_trace(matvec, d: int, n_probes: int = 32, *, block: int = 16, seed: int = 1,
                     device="cpu", deflate: torch.Tensor | None = None) -> tuple[float, float]:
    """Hutchinson estimate of tr(A) with Rademacher probes: (mean, standard error).
    With ``deflate`` (orthonormal E [d, k]) the probes are projected off span(E), estimating
    tr((I-EE^T) A (I-EE^T)) -- add sum(lambda_top) for a lower-variance Hutch++-style total."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    vals = []
    done = 0
    while done < n_probes:
        b = min(block, n_probes - done)
        Z = (torch.randint(0, 2, (d, b), generator=g, dtype=torch.float64) * 2 - 1).to(device)
        if deflate is not None:
            Z = Z - deflate @ (deflate.T @ Z)
        AZ = matvec(Z)
        vals.append((Z * AZ).sum(0))
        done += b
    v = torch.cat(vals)
    return v.mean().item(), (v.std(unbiased=True) / v.numel() ** 0.5).item() if v.numel() > 1 else float("nan")


def subspace_overlap(A: torch.Tensor, B: torch.Tensor) -> float:
    """Mean squared cosine of principal angles between span(A) and span(B) (orthonormal
    columns, equal width): ||A^T B||_F^2 / k. 1 = identical, k/d = random."""
    k = min(A.shape[1], B.shape[1])
    return ((A[:, :k].T @ B[:, :k]) ** 2).sum().item() / k
