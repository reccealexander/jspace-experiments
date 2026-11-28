"""J-space / non-J-space decompositions, controls, and norm-matched recomposition.

Two definitions of "the J-space part" of a vector are used, because the literature uses both:

* **cone** (the workspace paper, 2607.15495): the k-sparse non-negative combination of unit
  J-lens vectors found by pursuit (``jspace.nn_omp``); per-vector, nonlinear, k ~ 16-25.
* **subspace** (Viswanath, LessWrong 2026-07): the span of the top-r eigenvectors of the
  J-lens dictionary Gram matrix ``M = sum_w u_w u_w^T`` (unit lens vectors over a token set);
  global, linear, swept over r.

Controls with the same r: a Haar-random subspace, the top-r PCA subspace of the activations
(variance-matched in the other direction), and the logit-lens subspace (``J = I``).

Activations carry a large shared mean (massive-activation dimensions hold 41-72% of the norm
in Qwen3, Phase 1c), so splits are applied to the *centered* activation ``x - mu`` and the
pieces are recomposed as ``mu + s * c`` (``recompose``). ``norm_matched`` sets ``s`` so the
deviation has the norm of the original deviation; ``energy`` keeps ``s = 1``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


# --------------------------------------------------------------------------- #
# token sets
# --------------------------------------------------------------------------- #


def word_token_mask(tok, vocab_size: int | None = None, *, min_len: int = 2, cjk: bool = True) -> torch.Tensor:
    """Bool [vocab]: tokens that decode to an alphabetic word (optional leading space), at least
    ``min_len`` letters, or (``cjk``) one or more CJK characters (Qwen lenses read out Chinese)."""
    n = vocab_size or len(tok)
    mask = torch.zeros(n, dtype=torch.bool)
    for i in range(min(n, len(tok))):
        s = tok.decode([i]).strip()
        if not s:
            continue
        if s.isascii() and s.isalpha() and len(s) >= min_len:
            mask[i] = True
        elif cjk and all("一" <= ch <= "鿿" for ch in s):
            mask[i] = True
    return mask


# --------------------------------------------------------------------------- #
# subspace definition
# --------------------------------------------------------------------------- #


@torch.no_grad()
def lens_gram(lv, layer: int, token_mask: torch.Tensor | None = None, *, unit: bool = True,
              chunk: int = 8192) -> torch.Tensor:
    """``M = sum_w u_w u_w^T`` [d, d] fp32 over the J-lens dictionary at ``layer``
    (``lv``: jspace.LensVectors). ``unit`` uses unit lens vectors (the dictionary the paper
    decomposes against); otherwise raw ``W_eff J`` rows."""
    ids = torch.arange(lv.W_eff.shape[0], device=lv.W_eff.device)
    if token_mask is not None:
        ids = ids[token_mask.to(ids.device)]
    J = lv.J(layer)
    d = J.shape[0]
    M = torch.zeros(d, d, device=J.device)
    for s in range(0, len(ids), chunk):
        U = lv.W_eff[ids[s:s + chunk]] @ J
        if unit:
            U = U / U.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        M += U.T @ U
    return M


@torch.no_grad()
def logit_gram(W_eff: torch.Tensor, token_mask=None, *, unit=True, chunk=8192) -> torch.Tensor:
    """Gram matrix of the logit-lens dictionary (``J = I``), the control subspace."""
    W = W_eff if token_mask is None else W_eff[token_mask.to(W_eff.device)]
    d = W.shape[1]
    M = torch.zeros(d, d, device=W.device)
    for s in range(0, len(W), chunk):
        U = W[s:s + chunk].float()
        if unit:
            U = U / U.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        M += U.T @ U
    return M


@dataclass
class Subspace:
    """Eigen-decomposition of a PSD Gram matrix, eigenvalues descending."""

    evals: torch.Tensor  # [d]
    evecs: torch.Tensor  # [d, d], columns

    @classmethod
    def from_gram(cls, M: torch.Tensor) -> Subspace:
        ev, U = torch.linalg.eigh(M.double())
        order = ev.flip(0).clamp_min(0)
        return cls(order.float(), U.flip(1).float())

    @classmethod
    def from_acts(cls, X: torch.Tensor) -> Subspace:
        """PCA subspace of (centered) activations."""
        Xc = X.float() - X.float().mean(0)
        return cls.from_gram(Xc.T @ Xc)

    @property
    def energy(self) -> torch.Tensor:
        """Cumulative eigenvalue fraction: energy[r-1] = share captured by the top-r basis."""
        return self.evals.cumsum(0) / self.evals.sum()

    def rank_at(self, frac: float) -> int:
        return int((self.energy < frac).sum().item()) + 1

    def basis(self, r: int) -> torch.Tensor:
        return self.evecs[:, :r]

    def effective_rank(self) -> float:
        p = self.evals / self.evals.sum()
        p = p[p > 0]
        return float(torch.exp(-(p * p.log()).sum()))


def random_basis(d: int, r: int, *, seed: int = 0, device="cpu") -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(d, r, generator=g))
    return Q.to(device)


def project(x: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    Q = Q.to(x.device, torch.float32)
    return (x.float() @ Q) @ Q.T


def energy_fraction(x: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    """||P_Q x||^2 / ||x||^2 per row."""
    return project(x, Q).norm(dim=-1) ** 2 / x.float().norm(dim=-1).clamp_min(1e-12) ** 2


def direction_in(Q: torch.Tensor, *, seed: int = 0) -> torch.Tensor:
    """Random unit vector inside span(Q)."""
    g = torch.Generator().manual_seed(seed)
    c = torch.randn(Q.shape[1], generator=g).to(Q.device)
    v = Q.float() @ c
    return v / v.norm()


def direction_out(Q: torch.Tensor, *, seed: int = 0) -> torch.Tensor:
    """Random unit vector in the orthogonal complement of span(Q)."""
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(Q.shape[0], generator=g).to(Q.device)
    v = v - project(v[None], Q)[0]
    return v / v.norm()


# --------------------------------------------------------------------------- #
# splits
# --------------------------------------------------------------------------- #


def split_subspace(x: torch.Tensor, Q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    xj = project(x, Q)
    return xj, x.float() - xj


@torch.no_grad()
def split_cone(x: torch.Tensor, D: torch.Tensor, k: int, *, token_mask=None, nnls_iter=300):
    """Paper split: x_J = k-sparse non-negative combination of unit dictionary rows ``D``
    [vocab, d] (NN-OMP), x_perp = x - x_J. Returns (x_J, x_perp, Decomposition)."""
    from jspace import nn_omp

    dec = nn_omp(x.float(), D, k, token_mask=token_mask, nnls_iter=nnls_iter)
    sup = dec.support.clamp_min(0)
    atoms = D[sup] * (dec.support >= 0)[..., None]  # [n, k, d]
    xj = torch.einsum("nk,nkd->nd", dec.coef, atoms.float())
    return xj, x.float() - xj, dec


def recompose(c: torch.Tensor, mean: torch.Tensor | None, *, mode: str = "norm_matched",
              ref_norm: torch.Tensor | None = None) -> torch.Tensor:
    """Build an activation from a component of a centered activation.

    mode="norm_matched": mean + c * ref_norm / |c| (ref_norm: the original deviation's norm)
    mode="energy":       mean + c
    mode="raw":          c (no mean; the injection / NLA sees the bare component)
    """
    c = c.float()
    if mode == "norm_matched":
        if ref_norm is None:
            raise ValueError("norm_matched needs ref_norm")
        c = c * (ref_norm.float()[..., None] / c.norm(dim=-1, keepdim=True).clamp_min(1e-12))
    elif mode not in ("energy", "raw"):
        raise ValueError(mode)
    if mode == "raw" or mean is None:
        return c
    return mean.float().to(c.device) + c


def decompose(X: torch.Tensor, mean: torch.Tensor | None, splitters: dict, *, mode="norm_matched") -> dict:
    """Apply each splitter to the centered activations and recompose both parts.

    ``splitters``: {name: fn(Xc) -> (part_J, part_perp)}. Returns
    {f"{name}/J": acts, f"{name}/perp": acts, "full": X} plus energy fractions under
    {f"{name}/J_energy"}."""
    X = X.float()
    Xc = X - mean.float().to(X.device) if mean is not None else X
    ref = Xc.norm(dim=-1)
    out = {"full": X}
    for name, fn in splitters.items():
        xj, xp = fn(Xc)
        out[f"{name}/J"] = recompose(xj, mean, mode=mode, ref_norm=ref)
        out[f"{name}/perp"] = recompose(xp, mean, mode=mode, ref_norm=ref)
        out[f"{name}/J_energy"] = (xj.norm(dim=-1) ** 2 / ref.clamp_min(1e-12) ** 2)
    return out


# --------------------------------------------------------------------------- #
# subspace-resolved reconstruction quality
# --------------------------------------------------------------------------- #


def subspace_fve(X_hat: torch.Tensor, X: torch.Tensor, Q: torch.Tensor | None = None,
                 pool_mean: torch.Tensor | None = None) -> float:
    """FVE of reconstructions restricted to span(Q), on sqrt(d)-normalized vectors:
    ``1 - sum ||P(x_hat - x)||^2 / sum ||P(x - m)||^2`` with m the pool mean of the normalized
    X. With Q=None this is the usual pooled FVE. Rows with NaN reconstructions are dropped."""
    import math

    from q02.verbalizer import normalize_to

    ok = torch.isfinite(X_hat).all(-1)
    s = math.sqrt(X.shape[-1])
    Xn, Hn = normalize_to(X[ok], s), normalize_to(X_hat[ok], s)
    m = Xn.mean(0) if pool_mean is None else pool_mean.float()
    E, V = Hn - Xn, Xn - m
    if Q is not None:
        E, V = project(E, Q), project(V, Q)
    return float(1 - (E ** 2).sum() / (V ** 2).sum().clamp_min(1e-12))
