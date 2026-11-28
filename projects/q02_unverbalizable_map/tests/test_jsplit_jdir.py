import math

import jspace
import torch
from conftest import PROMPTS

from q02 import jsplit as JS
from q02.jdir import jvp_lens, vjp_lens
from q02.verbalizer import fve


def test_subspace_split_and_energy():
    torch.manual_seed(0)
    A = torch.randn(200, 32)
    S = JS.Subspace.from_gram(A.T @ A)
    assert (S.evals[:-1] >= S.evals[1:] - 1e-4).all()
    assert torch.all(S.energy[1:] >= S.energy[:-1] - 1e-6) and abs(float(S.energy[-1]) - 1) < 1e-5
    r = S.rank_at(0.9)
    assert float(S.energy[r - 1]) >= 0.9 and (r == 1 or float(S.energy[r - 2]) < 0.9)
    Q = S.basis(8)
    x = torch.randn(5, 32)
    xj, xp = JS.split_subspace(x, Q)
    assert torch.allclose(xj + xp, x, atol=1e-5)
    assert (xp @ Q).abs().max() < 1e-4
    vi, vo = JS.direction_in(Q), JS.direction_out(Q)
    assert abs(float(JS.energy_fraction(vi[None], Q)) - 1) < 1e-4 and float(JS.energy_fraction(vo[None], Q)) < 1e-6


def test_cone_split_reconstructs(tiny):
    lv = jspace.LensVectors(tiny["lm"], tiny["lens"], device="cpu")
    D = lv.unit(1)
    x = torch.randn(4, 64)
    xj, xp, dec = JS.split_cone(x, D, 5)
    assert torch.allclose(xj + xp, x, atol=1e-5)
    assert (dec.coef >= 0).all()
    assert torch.allclose(xp.norm(dim=-1), dec.cone_residual, atol=1e-3)


def test_recompose_and_decompose():
    torch.manual_seed(1)
    X = torch.randn(6, 16) + 5
    mu = X.mean(0)
    Q = JS.random_basis(16, 4)
    out = JS.decompose(X, mu, {"s": lambda Xc: JS.split_subspace(Xc, Q)})
    ref = (X - mu).norm(dim=-1)
    for part in ("s/J", "s/perp"):
        assert torch.allclose((out[part] - mu).norm(dim=-1), ref, atol=1e-4)
    e = JS.decompose(X, mu, {"s": lambda Xc: JS.split_subspace(Xc, Q)}, mode="energy")
    assert torch.allclose(e["s/J"] + e["s/perp"] - mu, X, atol=1e-4)


def test_lens_gram_matches_explicit(tiny):
    lv = jspace.LensVectors(tiny["lm"], tiny["lens"], device="cpu")
    mask = torch.zeros(lv.W_eff.shape[0], dtype=torch.bool)
    mask[torch.randperm(len(mask))[:300]] = True
    M = JS.lens_gram(lv, 2, mask, chunk=64)
    U = lv.unit(2)[mask]
    assert torch.allclose(M, U.T @ U, atol=1e-3)


def test_subspace_fve_consistent_with_pooled_fve():
    torch.manual_seed(2)
    X = torch.randn(50, 16) + 2
    Xh = X + 0.3 * torch.randn_like(X)
    full = JS.subspace_fve(Xh, X)
    n = lambda v: v * (4 / v.norm(dim=-1, keepdim=True))
    base = float(((n(X) - n(X).mean(0)) ** 2).mean())
    assert abs(full - float(fve(Xh, X, base).mean())) < 1e-4
    assert abs(JS.subspace_fve(X, X) - 1) < 1e-6
    Q = JS.random_basis(16, 5)
    Qc = torch.linalg.qr(torch.cat([Q, torch.randn(16, 11)], 1))[0][:, 5:]
    a, b = JS.subspace_fve(Xh, X, Q), JS.subspace_fve(Xh, X, Qc)
    assert min(a, b) - 1e-6 <= full <= max(a, b) + 1e-6  # pooled FVE is a weighted mean of the two


def test_jvp_vjp_match_fitted_lens(tiny):
    lm, lens = tiny["lm"], tiny["lens"]
    prompts = [lm.encode(p, max_length=128) for p in PROMPTS]
    V = torch.randn(3, 64)
    for layer in (0, 2):
        J = lens.jacobians[layer]
        Jv = jvp_lens(lm, prompts, layer, V, batch=2)
        assert torch.allclose(Jv, V @ J.T, rtol=1e-3, atol=1e-4 * float(J.abs().max()))
        JTu = vjp_lens(lm, prompts, layer, V, batch=2)
        assert torch.allclose(JTu, V @ J, rtol=1e-3, atol=1e-4 * float(J.abs().max()))
    assert torch.equal(jvp_lens(lm, prompts, lm.n_layers - 1, V), V)
