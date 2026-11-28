"""Metrics, direction families, SAE loader, freezing, Phase 1c helpers."""

import math

import torch

from q05 import data, directions, metrics
from q05.freeze import frozen
from q05.probe import SiteProbe
from q05.sae import TopKSAE


def test_sharp_energy_basics():
    d, k = 50, 5
    E, _ = torch.linalg.qr(torch.randn(d, 20, dtype=torch.float64))
    se = metrics.sharp_energy(E.T[:k], E, ks=(1, 5, 15))
    assert torch.allclose(se[5], torch.ones(k, dtype=torch.float64))
    g = torch.Generator().manual_seed(0)
    R = torch.randn(4000, d, generator=g, dtype=torch.float64)
    assert abs(metrics.sharp_energy(R, E, ks=(15,))[15].mean().item() - 15 / d) < 0.01
    v = torch.randn(3, d, dtype=torch.float64)
    rm = metrics.remove_subspace(v, E, 15)
    assert torch.allclose(rm @ E[:, :15], torch.zeros(3, 15, dtype=torch.float64), atol=1e-12)
    # Prop. 2(i): cos(v, v_clean) = sqrt(1 - eps)
    eps = metrics.sharp_energy(v, E, ks=(15,))[15]
    cos = torch.nn.functional.cosine_similarity(v, rm)
    assert torch.allclose(cos, (1 - eps).sqrt())


def test_curvature_share_sums_to_one_in_eigenbasis():
    d = 30
    E, _ = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))
    lam = torch.linspace(3, 0.1, d, dtype=torch.float64)
    A = (E * lam) @ E.T
    v = torch.randn(2, d, dtype=torch.float64)
    v = v / v.norm(dim=-1, keepdim=True)
    ray = (v @ A * v).sum(-1)
    cs = metrics.curvature_share(v, E, lam, ray, ks=(30,))
    assert torch.allclose(cs[30], torch.ones(2, dtype=torch.float64))


def test_taylor_errors_quadratic_map():
    Vn = 40
    g = torch.Generator().manual_seed(1)
    a, b = torch.randn(Vn, generator=g, dtype=torch.float64), torch.randn(Vn, generator=g, dtype=torch.float64)
    z0 = torch.randn(Vn, generator=g, dtype=torch.float64)
    eps = torch.tensor(metrics.EPS_GRID, dtype=torch.float64)
    z = z0[None] + eps[:, None] * a + 0.5 * eps[:, None] ** 2 * b
    te = metrics.taylor_errors(z0, z, a, b, eps)
    assert te["r2"].max() < 1e-12 and te["q2"].max() < 1e-12
    # q1 ~ eps * kappa / 2 at small eps
    kap = metrics.kappa(a, b).item()
    assert abs(te["q1"][0].item() / (0.005 * kap / 2) - 1) < 0.02
    assert metrics.radius([0.0] * 11 + [1.0], 0.1) == 4.0
    assert math.isinf(metrics.radius([0.0] * 12, 0.1))


def test_random_sigma_and_iso():
    d = 16
    g = torch.Generator().manual_seed(0)
    L = torch.randn(d, d, generator=g, dtype=torch.float64)
    S = L @ L.T
    w, U = torch.linalg.eigh(S)
    sq = (U * w.sqrt()) @ U.T
    V = directions.random_sigma(sq, 20000, torch.Generator().manual_seed(1))
    assert torch.allclose(V.norm(dim=-1), torch.ones(20000), atol=1e-5)
    # top principal axis gets more energy than the bottom one
    e_top = ((V.double() @ U[:, -1]) ** 2).mean()
    e_bot = ((V.double() @ U[:, 0]) ** 2).mean()
    assert e_top > e_bot
    iso = directions.random_iso(d, 3, torch.Generator().manual_seed(2), "cpu")
    assert torch.allclose(iso.norm(dim=-1), torch.ones(3))


def test_replay_random_iso_is_deterministic_and_ordered():
    a = data.replay_random_iso([10, 12], [1, 2], 8, "cpu")
    b = data.replay_random_iso([10, 12], [1, 2], 8, "cpu")
    assert set(a) == {(0, 5, 1), (0, 5, 2), (0, 9, 1), (0, 9, 2), (1, 6, 1), (1, 6, 2), (1, 11, 1), (1, 11, 2)}
    assert all(torch.equal(a[k], b[k]) for k in a)
    gen = torch.Generator().manual_seed(0)
    first = torch.randn(8, generator=gen)
    assert torch.allclose(a[(0, 5, 1)], first / first.norm())


def test_sae_loader_roundtrip(tmp_path):
    d, m, k = 8, 32, 4
    g = torch.Generator().manual_seed(0)
    sd = {"W_enc": torch.randn(m, d, generator=g), "b_enc": torch.zeros(m),
          "W_dec": torch.randn(d, m, generator=g), "b_dec": torch.zeros(d)}
    p = tmp_path / "layer3.sae.pt"
    torch.save(sd, p)
    sae = TopKSAE.load(str(p), k)
    h = torch.randn(5, d, generator=g)
    a = sae.encode(h)
    assert ((a != 0).sum(-1) <= k).all()
    D = sae.directions([0, 3])
    assert torch.allclose(D[1], sd["W_dec"][:, 3] / sd["W_dec"][:, 3].norm())
    idx, vals = sae.top_active(h[0], 2)
    assert len(idx) <= 2 and (vals > 0).all()
    assert sae.fve(h) <= 1.0


def test_freeze_all_makes_map_linear(tiny, ids):
    hf, _, model = tiny
    probe = SiteProbe(model, ids, 0, [ids.shape[1] - 1])
    V = torch.randn(2, model.d_model, dtype=torch.float64)
    z_ref = probe.logits()
    g2_ref = probe.g2_exact(V)
    with frozen(hf, ("norm", "attn", "mlp")):
        assert torch.allclose(probe.logits(), z_ref)           # values unchanged
        g2 = probe.g2_exact(V)
    assert g2.abs().max() < 1e-10 * g2_ref.abs().max()
    for part in ["norm", "attn", "mlp"]:
        with frozen(hf, (part,)):
            g2p = probe.g2_exact(V)
        assert not torch.allclose(g2p, g2_ref)                 # each class contributes curvature
    assert torch.allclose(probe.g2_exact(V), g2_ref)          # restored


def test_concept_and_behaviour_caa(tiny):
    _, _, model = tiny
    caa = directions.concept_caa(model, ["cat", "dog", "fish"], ["I like {X}", "A {X}"], [0, 1])
    assert set(caa) == {"cat", "dog", "fish"}
    assert abs(caa["cat"][1]["caa"].norm().item() - 1) < 1e-6
    v = directions.behaviour_caa(model, ["good day", "nice"], ["bad day", "awful"], [1])
    assert v[1].shape == (model.d_model,)
