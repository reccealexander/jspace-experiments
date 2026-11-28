import torch

from q08 import geometry as G


def test_procrustes_recovers_rotation_and_semi_orthogonal_map():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(400, 16, generator=g)
    Q, _ = torch.linalg.qr(torch.randn(16, 16, generator=g))
    Y = 3.0 * X @ Q + 0.5  # rotated, scaled, shifted
    fit, test = torch.arange(300), torch.arange(300, 400)
    r = G.procrustes_eval(X, Y, fit, test)
    assert r["r2"] > 0.999 and r["cos"] > 0.999 and r["r2_identity"] < 0.5
    # into a wider space via a semi-orthogonal embedding
    E, _ = torch.linalg.qr(torch.randn(40, 16, generator=g))  # 40x16 orthonormal columns
    Yw = X @ E.T
    assert G.procrustes_eval(X, Yw, fit, test)["r2"] > 0.999
    # unrelated targets do not fit on held-out rows
    assert G.procrustes_eval(X, torch.randn(400, 16, generator=g), fit, test)["r2"] < 0.2


def test_standardized_cka_properties():
    g = torch.Generator().manual_seed(1)
    A = torch.randn(500, 12, generator=g)
    assert abs(G.standardized_cka(A, A) - 1) < 1e-9
    assert abs(G.standardized_cka(A, A * torch.rand(12, generator=g) * 10 + 3) - 1) < 1e-9
    assert G.standardized_cka(A, torch.randn(500, 30, generator=g)) < 0.1


def test_cka_grams_matches_phase2_code():
    cm, _ = G.repo_scripts()
    g = torch.Generator().manual_seed(2)
    WS, J1, J2 = torch.randn(50, 8, generator=g), torch.randn(8, 8, generator=g), torch.randn(8, 8, generator=g)
    K1, K2 = G.unit_gram(WS, J1), G.unit_gram(WS, J2)
    U1, U2 = G.lens_vectors(WS, J1), G.lens_vectors(WS, J2)
    ref = cm.cka(cm.centered_gram(U1), cm.centered_gram(U2))
    assert abs(G.cka_grams(K1, K2) - ref) < 1e-5
    ci = G.half_sample_ci(K1, K2, B=20)
    assert ci["lo"] <= ci["point"] <= ci["hi"]
    d = G.half_sample_ci(K1, K2, B=0, Ks_ref=(K1, K2))
    assert abs(d["point"]) < 1e-12


def test_matched_layer():
    assert G.matched_layer(0, 28, 36) == 0 and G.matched_layer(27, 28, 36) == 35
    assert G.matched_layer(13, 28, 36) == 17  # 13/27=0.481 -> 0.486*35
    assert G.matched_layer(26, 28, 36, teacher_layers=range(35)) == 34
