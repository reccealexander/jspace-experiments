"""Exactness of the probe's derivatives against dense autograd on a tiny Qwen3 (fp64)."""

import pytest
import torch
from torch.autograd.functional import hessian, jacobian

from q05.probe import SiteProbe, apply_op, operator

LAYER, POS = 0, 4


@pytest.fixture(scope="module")
def dense(tiny, ids):
    _, _, model = tiny
    probe = SiteProbe(model, ids, LAYER, [POS])
    d = model.d_model

    def z(x):
        return probe.run(x[None])[0]

    x0 = torch.zeros(d, dtype=torch.float64)
    J = jacobian(z, x0)                                     # [V, d]
    z0 = z(x0).detach()
    p = torch.softmax(z0, -1)
    y = int(z0.argmax())
    Hce = hessian(lambda x: -torch.log_softmax(z(x), -1)[y], x0)
    Dp = torch.diag(p) - torch.outer(p, p)
    Vn = J.shape[0]
    C = torch.eye(Vn, dtype=J.dtype) - 1.0 / Vn
    F = J.T @ Dp @ J
    G = J.T @ C @ J
    R = Hce - F
    def g2_ref(v):  # d/dx (J(x) v) . v, dense
        return jacobian(lambda x: jacobian(z, x, create_graph=True, vectorize=True) @ v, x0, vectorize=True) @ v

    return dict(probe=probe, J=J, F=F, G=G, H=Hce, R=R, g2_ref=g2_ref, y=y, d=d, p=p)


def test_jvp_matches_dense_jacobian(dense):
    V = torch.randn(5, dense["d"], dtype=torch.float64)
    jv = dense["probe"].jvp(V)[0]
    assert torch.allclose(jv, V @ dense["J"].T, rtol=1e-9, atol=1e-10)


def test_gn_matvecs_match_dense(dense):
    V = torch.randn(4, dense["d"], dtype=torch.float64)
    out = dense["probe"].gn_matvec(V, ("fisher", "uniform"))
    assert torch.allclose(out["fisher"][0], V @ dense["F"], rtol=1e-8, atol=1e-10)
    assert torch.allclose(out["uniform"][0], V @ dense["G"], rtol=1e-8, atol=1e-10)
    # v^T G v is exactly the squared centered gain ||C J v||^2 (the Phase 1c quantity)
    jv = out["jv"][0]
    gain2 = ((jv - jv.mean(-1, keepdim=True)) ** 2).sum(-1)
    assert torch.allclose((out["uniform"][0] * V).sum(-1), gain2, rtol=1e-9)


def test_hvp_matches_dense_hessian_and_split(dense):
    V = torch.randn(3, dense["d"], dtype=torch.float64)
    pr, y = dense["probe"], dense["y"]
    assert torch.allclose(pr.hvp(V, "ce", y)[0], V @ dense["H"], rtol=1e-8, atol=1e-10)
    assert torch.allclose(pr.hvp(V, "residual", y)[0], V @ dense["R"], rtol=1e-7, atol=1e-9)
    # Gauss-Newton + residual = full Hessian (2610.16084 Prop. 1)
    assert torch.allclose(apply_op(pr, "F", V)[0] + apply_op(pr, "R", V, y)[0], apply_op(pr, "H", V, y)[0],
                          rtol=1e-8, atol=1e-10)


def test_hvp_matches_finite_difference_of_exact_gradients(dense):
    pr, y = dense["probe"], dense["y"]
    v = torch.randn(1, dense["d"], dtype=torch.float64)
    v = v / v.norm()
    hv = pr.hvp(v, "ce", y)[0, 0]
    for delta in [1e-3, 1e-4]:
        gp = pr_grad_at(pr, delta * v, y)
        gm = pr_grad_at(pr, -delta * v, y)
        fd = (gp - gm) / (2 * delta)
        assert (fd - hv).norm() / hv.norm() < 1e-5


def pr_grad_at(pr, x0, y):
    x = x0.clone().requires_grad_(True)
    loss = -torch.log_softmax(pr.run(x), -1)[0, y]
    (g,) = torch.autograd.grad(loss, x)
    return g[0]


def test_g2_exact_and_fd_match_dense(dense):
    V = torch.randn(3, dense["d"], dtype=torch.float64)
    ref = torch.stack([dense["g2_ref"](v) for v in V])
    pr = dense["probe"]
    assert torch.allclose(pr.g2_exact(V)[0], ref, rtol=1e-8, atol=1e-9)
    fd = pr.g2_fd(V, delta=1e-4)[0]
    assert (fd - ref).norm() / ref.norm() < 1e-5


def test_operator_closure_and_prompt_average(tiny):
    _, _, model = tiny
    g = torch.Generator().manual_seed(5)
    ids2 = torch.randint(1, 97, (2, 7), generator=g)
    probe2 = SiteProbe(model, ids2, 1, list(range(1, 7)))
    Q = torch.randn(model.d_model, 3, dtype=torch.float64)
    mv = operator(probe2, "F", chunk=2)(Q)
    singles = [operator(SiteProbe(model, ids2[i:i + 1], 1, list(range(1, 7))), "F", chunk=3)(Q) for i in range(2)]
    assert torch.allclose(mv, 0.5 * (singles[0] + singles[1]), rtol=1e-9, atol=1e-11)
    # list-of-probes averaging (unequal lengths path) agrees with the batched path
    mv_list = operator([SiteProbe(model, ids2[i:i + 1], 1, list(range(1, 7))) for i in range(2)], "F")(Q)
    assert torch.allclose(mv, mv_list, rtol=1e-9, atol=1e-11)


def test_base_offset_shifts_evaluation_point(tiny, ids):
    _, _, model = tiny
    d = model.d_model
    b = 0.3 * torch.randn(d, dtype=torch.float64)
    p_base = SiteProbe(model, ids, LAYER, [POS], base=b)
    p0 = SiteProbe(model, ids, LAYER, [POS])
    V = torch.randn(2, d, dtype=torch.float64)
    assert torch.allclose(p_base.jvp(V), p0.jvp(V, at=b[None].expand(2, -1)), rtol=1e-9)
