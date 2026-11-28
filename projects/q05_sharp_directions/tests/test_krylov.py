"""Eigensolver and trace estimator, against dense eigendecompositions."""

import torch

from q05.krylov import block_lanczos, hutchinson_trace, subspace_overlap
from q05.probe import SiteProbe, operator


def _sym(d, spectrum, seed=0):
    g = torch.Generator().manual_seed(seed)
    U, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    return (U * spectrum[None]) @ U.T


def test_full_krylov_space_is_exact():
    d = 24
    lam = torch.linspace(-3, 5, d, dtype=torch.float64)
    A = _sym(d, lam)
    eig = block_lanczos(lambda Q: A @ Q, d, k=6, block=6, iters=4, which="LM")
    ref = lam[torch.argsort(lam.abs(), descending=True)][:6]
    assert torch.allclose(eig.values, ref, atol=1e-10)
    assert eig.residuals.max() < 1e-9


def test_top_k_of_decaying_spectrum_with_small_krylov():
    d = 400
    lam = torch.tensor([0.8 ** i for i in range(d)], dtype=torch.float64) * 100
    A = _sym(d, lam, seed=1)
    eig = block_lanczos(lambda Q: A @ Q, d, k=15, block=16, iters=5, which="LA")
    assert torch.allclose(eig.values, lam[:15], rtol=1e-6)
    w, U = torch.linalg.eigh(A)
    top = U[:, torch.argsort(w, descending=True)[:15]]
    assert subspace_overlap(eig.vectors, top) > 1 - 1e-6


def test_indefinite_ranked_by_magnitude():
    d = 200
    lam = torch.cat([torch.tensor([-50.0, 40.0, -30.0, 20.0]), 0.01 * torch.randn(d - 4)]).double()
    A = _sym(d, lam, seed=2)
    eig = block_lanczos(lambda Q: A @ Q, d, k=4, block=8, iters=4, which="LM")
    assert torch.allclose(eig.values, torch.tensor([-50.0, 40.0, -30.0, 20.0], dtype=torch.float64), rtol=1e-6)


def test_hutchinson_trace_and_deflation():
    d = 64
    lam = torch.linspace(0, 2, d, dtype=torch.float64)
    A = _sym(d, lam, seed=3)
    tr, se = hutchinson_trace(lambda Q: A @ Q, d, n_probes=2000, block=100)
    assert abs(tr - lam.sum().item()) < 4 * se + 1e-9
    E = torch.linalg.eigh(A)[1][:, -5:]
    trd, sed = hutchinson_trace(lambda Q: A @ Q, d, n_probes=2000, block=100, deflate=E)
    assert abs(trd - lam[:-5].sum().item()) < 4 * sed + 1e-9


def test_lanczos_on_tiny_model_hessian_is_exact(tiny, ids):
    """Exact-eigenvalue check: Krylov space = full space on the tiny model's CE Hessian,
    Fisher and residual operators, against the dense matrices."""
    from torch.autograd.functional import hessian, jacobian
    _, _, model = tiny
    d = model.d_model
    probe = SiteProbe(model, ids, 1, [ids.shape[1] - 1])

    def z(x):
        return probe.run(x[None])[0]

    x0 = torch.zeros(d, dtype=torch.float64)
    z0 = z(x0).detach()
    y = int(z0.argmax())
    H = hessian(lambda x: -torch.log_softmax(z(x), -1)[y], x0)
    J = jacobian(z, x0)
    p = torch.softmax(z0, -1)
    F = J.T @ (torch.diag(p) - torch.outer(p, p)) @ J
    for name, A, which in [("H", H, "LM"), ("F", F, "LA"), ("R", H - F, "LM")]:
        eig = block_lanczos(operator(probe, name, y, chunk=8), d, k=8, block=8, iters=4, which=which)
        w = torch.linalg.eigvalsh(A)
        ref = w[torch.argsort(w.abs() if which == "LM" else w, descending=True)][:8]
        assert torch.allclose(eig.values, ref, rtol=1e-7, atol=1e-9), name
