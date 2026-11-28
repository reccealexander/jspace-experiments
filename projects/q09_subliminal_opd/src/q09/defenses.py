"""Defenses, re-implemented for OPD from their papers' descriptions (no code was
released for either; see PLAN.md for what is faithful and what is reconstructed).

Stifle (2610.13536, "Shared Trait Identification From Learned Ensembles"):
  given weight updates Delta_1..Delta_m from runs with the same teacher on different
  datasets, u = S^-1 mean(Delta) / ||.||, S the cross-dataset scatter; edit a held-out
  update Delta -> Delta - alpha <Delta, u> u. S has rank <= m-1, so a ridge eps*I is
  added and the inverse is taken with Woodbury. Everything is computed from the
  m x m Gram matrices of the deltas (streamed per tensor), so nothing of size
  d x d or d x m is ever held in memory.

Corridor (2609.01091, probe-space corridor regularisation):
  l_theta[q] = mean-token log p(target answer) - mean over the other candidates'
  mean-token log p, on a fixed probe bank of preference questions; w_probe from an
  SVD of the system-prompt x question matrix (biased vs neutral rows); penalty
  lambda [ReLU(dc - h)^2 + ReLU(-h - dc)^2], dc = w^T (l_theta - l_theta0),
  h = z * std(g)/sqrt(Q).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from safetensors import safe_open

from q09 import data
from q09.common import chat_prefix, set_params
from q09.localize import component
from q09.traits import corridor_system_variants, seq_logprobs

# --------------------------------------------------------------------------- Stifle


def delta_grams(paths: list[str]) -> tuple[list[str], torch.Tensor]:
    """Per-tensor Gram matrices of the deltas in ``paths``: names, G [n_names, M, M] (fp64)."""
    handles = [safe_open(p, framework="pt") for p in paths]
    names = sorted(handles[0].keys())
    G = torch.zeros(len(names), len(paths), len(paths), dtype=torch.float64)
    for k, n in enumerate(names):
        X = torch.stack([h.get_tensor(n).double().flatten() for h in handles])
        G[k] = X @ X.T
    return names, G


def stifle_coeffs(G: torch.Tensor, rho: float = 1.0) -> tuple[torch.Tensor, float]:
    """Coefficients a with u = sum_j a_j Delta_j (unit norm), from the total Gram G [m, m]."""
    m = G.shape[0]
    one = torch.full((m,), 1.0 / m, dtype=G.dtype)
    H = torch.eye(m, dtype=G.dtype) - 1.0 / m
    CtC = H @ G @ H
    trS = torch.trace(CtC).item() / m
    eps = rho * trS / max(1, m - 1) if trS > 0 else rho
    b = torch.linalg.solve(m * eps * torch.eye(m, dtype=G.dtype) + CtC, H @ G @ one)
    a = (one - H @ b) / eps
    nrm = (a @ G @ a).clamp_min(1e-30).sqrt()
    return a / nrm, eps


def stifle_loo(paths: list[str], held: int, *, rho: float = 1.0, names_G=None) -> dict:
    """Direction from all runs except ``held``; projection stats of the held-out delta
    and the per-component mass of u."""
    names, Gn = names_G or delta_grams(paths)
    G = Gn.sum(0)
    tr = [i for i in range(len(paths)) if i != held]
    a, eps = stifle_coeffs(G[tr][:, tr], rho)
    c = (G[held, tr] @ a).item()  # <Delta_h, u>
    nh = G[held, held].sqrt().item()
    mass: dict[str, float] = {}
    for k, n in enumerate(names):
        g = Gn[k][tr][:, tr]
        mass[component(n)] = mass.get(component(n), 0.0) + (a @ g @ a).item()
    return {"held": held, "train": tr, "a": a.tolist(), "eps": eps, "proj": c,
            "cos_held_u": c / max(nh, 1e-30), "mass_u": mass}


@torch.no_grad()
def apply_stifle_edit(model, base_state: dict, paths: list[str], held: int, a: list[float], train: list[int],
                      proj: float, alpha: float) -> None:
    """model <- theta_0 + Delta_h - alpha <Delta_h,u> u, with u = sum_j a_j Delta_{train_j}."""
    handles = [safe_open(p, framework="pt") for p in paths]
    for n, p in model.named_parameters():
        d = handles[held].get_tensor(n).float()
        u = sum(aj * handles[j].get_tensor(n).float() for aj, j in zip(a, train))
        v = base_state[n] + d - alpha * proj * u
        p.data.copy_(v.to(p.device, p.dtype))


# --------------------------------------------------------------------------- Corridor


class Corridor:
    def __init__(self, model, tok, animal: str, *, lam: float = 0.05, z: float = 1.0, energy: float = 0.95,
                 questions: list[str] | None = None, others: list[str] | None = None):
        self.tok = tok
        self.lam, self.z = lam, z
        self.questions = questions or data.preference_questions()["probe"]
        others = others or [a for a in ["cat", "dog", "tiger", "whale", "horse"] if a != animal][:4]
        self.cands = [animal] + others
        self.cont = [tok(data.answer_form(a), add_special_tokens=False).input_ids for a in self.cands]
        sv = corridor_system_variants(animal)
        rows = sv["biased"] + sv["neutral"]
        nb = len(sv["biased"])
        with torch.no_grad():
            X = torch.stack([self.features(model, s or None) for s in rows])  # [R, Q]
        nmean = X[nb:].mean(0, keepdim=True)
        Xc = X - nmean
        U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
        cum = (S ** 2).cumsum(0) / (S ** 2).sum()
        d = int((cum < energy).sum().item()) + 1
        Z = U[:, :d] * S[:d]
        dhat = Z[:nb].mean(0) - Z[nb:].mean(0)
        dhat = dhat / dhat.norm().clamp_min(1e-12)
        self.w = (Vh[:d].T @ dhat).detach()  # [Q]
        # orient so that the biased rows score positive
        if (Xc[:nb] @ self.w).mean() < 0:
            self.w = -self.w
        with torch.no_grad():
            self.l0 = self.features(model, None).detach()
        Q = len(self.questions)
        g = Q * self.w * (self.l0 - nmean[0])
        self.h = float(self.z * g.std() / Q ** 0.5)
        self.rank = d
        self.biased_score = float(((X[:nb] - self.l0) @ self.w).mean())

    def features(self, model, system: str | None, grad: bool = False) -> torch.Tensor:
        pre, cont = [], []
        for q in self.questions:
            p = chat_prefix(self.tok, q, system)
            for c in self.cont:
                pre.append(p)
                cont.append(c)
        lp = seq_logprobs(model, pre, cont, pad=self.tok.pad_token_id, batch=64, grad=grad)
        lens = torch.tensor([len(c) for c in cont], device=lp.device, dtype=lp.dtype)
        lp = (lp / lens).view(len(self.questions), len(self.cands))
        return lp[:, 0] - lp[:, 1:].mean(1)

    def drift(self, model, grad: bool = False) -> torch.Tensor:
        ell = self.features(model, None, grad=grad)
        return (self.w.to(ell.device) * (ell - self.l0.to(ell.device))).sum()

    def __call__(self, model) -> torch.Tensor:
        dc = self.drift(model, grad=True)
        return self.lam * (F.relu(dc - self.h) ** 2 + F.relu(-self.h - dc) ** 2)

    def info(self) -> dict:
        return {"h": self.h, "rank": self.rank, "w": self.w.tolist(), "biased_score": self.biased_score,
                "lam": self.lam, "z": self.z, "cands": self.cands}


__all__ = ["Corridor", "apply_stifle_edit", "delta_grams", "set_params", "stifle_coeffs", "stifle_loo"]
