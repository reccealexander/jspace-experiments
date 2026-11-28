"""Sharp-energy and linearity metrics.

Sharp energy (2610.16084, Def. 2): eps_k(v) = ||P_{S_k} v||^2 / ||v||^2 with S_k the top-k
eigenvectors (by |lambda|). Chance level for a random direction is k/d.

Linearity (Phase 1c): for the perturbation h + eps * s * v (s = ||h||),
    logit-relative error   r1 = ||C(z_eps - z0 - eps g1)|| / ||C z_eps||         (Phase 1c)
    response-relative      q1 = ||C(z_eps - z0 - eps g1)|| / ||C(z_eps - z0)||   (new)
At small eps both are dominated by eps^2/2 g2, so r1 ~ eps^2 ||C g2|| / (2 ||C z0||) grows with
the *gain* ||C g1|| as well as with curvature, whereas q1 ~ eps * kappa / 2 with the
dimensionless curvature kappa(v) = ||C g2|| / ||C g1|| (per unit eps, i.e. in units of ||h||).
"""

from __future__ import annotations

import math

import torch

EPS_GRID = [0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 4.0]  # Phase 1c
KS = (1, 5, 15, 50)


def centered(z: torch.Tensor) -> torch.Tensor:
    return z - z.mean(-1, keepdim=True)


def sharp_energy(V: torch.Tensor, E: torch.Tensor, ks=KS) -> dict[int, torch.Tensor]:
    """V [B, d] directions (any norm), E [d, K] orthonormal eigenvectors sorted by sharpness.
    Returns {k: [B]} energy fractions for k <= K."""
    Vn = V.double() / V.double().norm(dim=-1, keepdim=True)
    c2 = (Vn @ E.double().to(Vn.device)) ** 2  # [B, K]
    cum = c2.cumsum(-1)
    return {k: cum[:, k - 1] for k in ks if k <= E.shape[1]}


def curvature_share(V: torch.Tensor, E: torch.Tensor, lam: torch.Tensor, rayleigh: torch.Tensor,
                    ks=KS) -> dict[int, torch.Tensor]:
    """Share of v's own curvature v^T A v that comes from the top-k eigenpairs:
    sum_{i<=k} lam_i (e_i.v)^2 / v^T A v   (v unit). Can exceed 1 for indefinite A."""
    Vn = V.double() / V.double().norm(dim=-1, keepdim=True)
    c2 = (Vn @ E.double().to(Vn.device)) ** 2
    cum = (c2 * lam.double().to(Vn.device)[None]).cumsum(-1)
    return {k: cum[:, k - 1] / rayleigh.double().to(Vn.device) for k in ks if k <= E.shape[1]}


def remove_subspace(V: torch.Tensor, E: torch.Tensor, k: int, renorm: bool = False) -> torch.Tensor:
    """Sharp removal (2610.16084 Eq. 6): v - P_{S_k} v. Optionally renormalize to ||v||."""
    Ek = E[:, :k].to(V.device, V.dtype)
    out = V - (V @ Ek) @ Ek.T
    if renorm:
        out = out * (V.norm(dim=-1, keepdim=True) / out.norm(dim=-1, keepdim=True).clamp_min(1e-30))
    return out


def project_subspace(V: torch.Tensor, E: torch.Tensor, k: int) -> torch.Tensor:
    Ek = E[:, :k].to(V.device, V.dtype)
    out = (V @ Ek) @ Ek.T
    return out * (V.norm(dim=-1, keepdim=True) / out.norm(dim=-1, keepdim=True).clamp_min(1e-30))


def taylor_errors(z0: torch.Tensor, z_eps: torch.Tensor, g1: torch.Tensor, g2: torch.Tensor,
                  eps: torch.Tensor) -> dict[str, torch.Tensor]:
    """z0 [V], z_eps [E, V], g1/g2 [V], eps [E] -> per-eps error curves [E]."""
    e = eps[:, None].to(z_eps)
    dz = z_eps - z0[None]
    p1 = e * g1[None]
    p2 = p1 + 0.5 * e ** 2 * g2[None]
    num1 = centered(dz - p1).norm(dim=-1)
    num2 = centered(dz - p2).norm(dim=-1)
    den_logit = centered(z_eps).norm(dim=-1).clamp_min(1e-12)
    den_resp = centered(dz).norm(dim=-1).clamp_min(1e-12)
    return {"r1": num1 / den_logit, "r2": num2 / den_logit, "q1": num1 / den_resp, "q2": num2 / den_resp,
            "dz_norm": centered(dz).norm(dim=-1)}


def radius(errs, tol: float, grid=EPS_GRID) -> float:
    """Smallest grid eps at which the error reaches ``tol`` (inf if never) -- Phase 1c."""
    for e, r in zip(grid, errs, strict=True):
        if r >= tol:
            return e
    return math.inf


def kappa(g1: torch.Tensor, g2: torch.Tensor) -> torch.Tensor:
    """Dimensionless curvature ||C g2|| / ||C g1|| (q1 ~ eps * kappa / 2 at small eps)."""
    return centered(g2).norm(dim=-1) / centered(g1).norm(dim=-1).clamp_min(1e-30)
