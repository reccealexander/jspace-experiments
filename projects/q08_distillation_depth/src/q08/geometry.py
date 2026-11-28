"""Per-layer geometry: J-lens-vector CKA (the Phase 2 metric), Procrustes alignment
(2611.33304 protocol) and residual-stream CKA.

The Phase 2 code is reused, not edited: ``centered_gram``, ``cka`` and
``token_set`` come from ``scripts/compare_models.py``, and ``center`` and
``cka_sub`` (half-sampling CIs) from ``scripts/geometry_bootstrap.py``. They are
imported via ``repo_scripts()``.

J-lens vectors for token set ``S`` at layer ``l``: ``U_l = W_eff[S] @ J_l`` with
``W_eff = g * W_U`` (CONVENTIONS.md). Rows are unit-normalised for the CKA metric
and centred for Procrustes.
"""

from __future__ import annotations

import os
import sys

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))


def repo_scripts():
    """Import the Phase 2 modules from ``<repo>/scripts`` (read-only reuse)."""
    p = os.path.join(REPO, "scripts")
    if p not in sys.path:
        sys.path.insert(0, p)
    import compare_models
    import geometry_bootstrap
    return compare_models, geometry_bootstrap


def w_eff_of(model) -> torch.Tensor:
    """``g * W_U`` [vocab, d] fp32 from a loaded Qwen3 ``*ForCausalLM`` (the
    Qwen3 RMSNorm gain is its weight)."""
    lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    return lm.lm_head.weight.float() * lm.model.norm.weight.float()[None, :]


def lens_vectors(WS: torch.Tensor, J: torch.Tensor, unit: bool = True) -> torch.Tensor:
    U = WS.float() @ J.float().to(WS.device)
    return U / U.norm(dim=-1, keepdim=True).clamp_min(1e-12) if unit else U


def unit_gram(WS, J):
    """Uncentred Gram of unit J-lens vectors (``geometry_bootstrap.unit_grams``)."""
    U = lens_vectors(WS, J)
    return U @ U.T


def cka_grams(K1, K2, idx=None):
    """Linear CKA of two uncentred Grams on token subset ``idx``. This is the Phase 2
    metric, computed by ``geometry_bootstrap.cka_sub``."""
    _, gb = repo_scripts()
    if idx is None:
        idx = torch.arange(K1.shape[0], device=K1.device)
    return gb.cka_sub(K1, K2, idx)


def half_sample_ci(K1, K2, B=100, seed=0, Ks_ref=None):
    """Point and 95% half-sampling interval for CKA(K1, K2), using the same rule as
    ``geometry_bootstrap.summarize``. With ``Ks_ref=(K3, K4)`` it returns the paired
    difference ``CKA(K1,K2) - CKA(K3,K4)`` instead."""
    _, gb = repo_scripts()
    n = K1.shape[0]
    g = torch.Generator().manual_seed(seed)

    def val(idx):
        v = gb.cka_sub(K1, K2, idx)
        return v - gb.cka_sub(*Ks_ref, idx) if Ks_ref is not None else v

    full = val(torch.arange(n, device=K1.device))
    if B == 0:
        return {"point": full}
    draws = [val(torch.randperm(n, generator=g)[: n // 2].to(K1.device)) for _ in range(B)]
    return gb.summarize(draws, full)


# ---- Procrustes (2611.33304): centred vectors, semi-orthogonal R from the thin SVD -------------

def procrustes_fit(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """``R = U V^T`` from ``svd(X^T Y)``. It minimises ``||X R - Y||_F`` subject to
    ``R R^T = I`` (or ``R^T R = I`` when ``d_x > d_y``). X, Y must already be
    centred and scaled."""
    U, _, Vh = torch.linalg.svd(X.double().T @ Y.double(), full_matrices=False)
    return (U @ Vh).to(X.dtype)


def procrustes_eval(X: torch.Tensor, Y: torch.Tensor, fit_idx, test_idx) -> dict:
    """Fit on ``fit_idx`` rows and score on held-out ``test_idx`` rows. Both sides are
    centred with the fit-set mean and divided by the fit-set Frobenius norm per row
    (so the overall scale does not matter). The scores:
    ``r2 = 1 - ||X R - Y||^2 / ||Y||^2`` on held-out rows; ``cos`` = mean row-wise
    cosine; and, for equal widths, ``r2_identity`` (with R = I). Then
    ``r2 - r2_identity`` is the part of the change that is a pure rotation."""
    X, Y = X.float(), Y.float()
    mx, my = X[fit_idx].mean(0), Y[fit_idx].mean(0)
    Xc, Yc = X - mx, Y - my
    sx = Xc[fit_idx].norm() / len(fit_idx) ** 0.5
    sy = Yc[fit_idx].norm() / len(fit_idx) ** 0.5
    Xc, Yc = Xc / sx, Yc / sy
    R = procrustes_fit(Xc[fit_idx], Yc[fit_idx])
    P, T = Xc[test_idx] @ R, Yc[test_idx]

    def r2(A):
        return (1 - (A - T).pow(2).sum() / T.pow(2).sum()).item()

    out = {"r2": r2(P), "cos": torch.nn.functional.cosine_similarity(P, T, dim=-1).mean().item(),
           "r2_fit": (1 - (Xc[fit_idx] @ R - Yc[fit_idx]).pow(2).sum() / Yc[fit_idx].pow(2).sum()).item()}
    if X.shape[1] == Y.shape[1]:
        out["r2_identity"] = r2(Xc[test_idx])
    return out


# ---- residual-stream CKA ---------------------------------------------------------------------

def standardized_cka(A: torch.Tensor, B: torch.Tensor) -> float:
    """Linear CKA between activations ``A`` [n, d1] and ``B`` [n, d2] (same n rows,
    the same positions), after per-dimension standardisation (CONVENTIONS.md:
    massive-activation dimensions dominate raw CKA). Uses the feature-space form
    ``||A^T B||^2 / (||A^T A|| ||B^T B||)``."""
    A, B = A.double(), B.double()
    A = (A - A.mean(0)) / A.std(0).clamp_min(1e-6)
    B = (B - B.mean(0)) / B.std(0).clamp_min(1e-6)
    num = (A.T @ B).pow(2).sum()
    return (num / ((A.T @ A).norm() * (B.T @ B).norm())).item()


def matched_layer(l_student: int, n_student: int, n_teacher: int, teacher_layers=None) -> int:
    """Teacher layer at the same relative depth ``l / (n_layers - 1)``."""
    layers = teacher_layers if teacher_layers is not None else range(n_teacher)
    d = l_student / (n_student - 1)
    return min(layers, key=lambda t: abs(t / (n_teacher - 1) - d))
