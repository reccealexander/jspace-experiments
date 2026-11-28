"""Correctness of the cross-position second derivatives on tiny random Qwen3 models (CPU, fp64)."""

import pytest
import torch
from tiny import tiny_hf

from q01.attribution import attribute
from q01.interact import (finite_interaction, first_derivative, mixed_partial, mixed_partial_cd,
                          route_decomposition, scalar_rev_rev)
from q01.model import Pert, Q3
from q01.tape import ROUTES, TAPE

T = 9


@pytest.fixture(scope="module")
def setup():
    hf = tiny_hf(torch.float64)
    m = Q3(hf, None)
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, 97, (1, T), generator=g)
    z0, rec = m.record_clean(ids, layers=[0, 1])
    d = m.d_model

    def unit():
        v = torch.randn(d, generator=g, dtype=torch.float64)
        return v / v.norm()

    s = rec[0][2].norm().item()
    pairs = {
        "cross": (Pert(0, 2, s * unit()), Pert(0, 5, s * unit())),
        "same": (Pert(0, 4, s * unit()), Pert(0, 4, s * unit())),
        "cross_layers": (Pert(0, 1, s * unit()), Pert(1, 6, s * unit())),
        "cross_final": (Pert(0, 3, s * unit()), Pert(0, T - 1, s * unit())),
    }
    return m, ids, z0, pairs


def fd_mixed(m, ids, pa, pb, h=1e-4):
    """Central finite difference of the logits, fp64 (the patched attention runs the
    softmax in fp64, so FD is accurate here, unlike HF eager on real models)."""
    TAPE.set_nonlinear(None)
    with torch.no_grad():
        z = m.run(ids, [pa, pb], [torch.tensor([h, h, -h, -h], dtype=torch.float64),
                                  torch.tensor([h, -h, h, -h], dtype=torch.float64)])
    return (z[0] - z[1] - z[2] + z[3]) / (4 * h * h)


def relerr(a, b):
    return ((a - b).norm() / b.norm()).item()


def test_patched_forward_matches_hf():
    hf = tiny_hf(torch.float32, seed=3)
    ids = torch.randint(0, 97, (1, T))
    with torch.no_grad():
        ref = hf(ids).logits[0, -1]
    m = Q3(hf, None)
    with torch.no_grad():
        z = m.run(ids)
    assert torch.allclose(z, ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("kind", ["cross", "same", "cross_layers", "cross_final"])
def test_mixed_partial_vs_finite_difference(setup, kind):
    m, ids, _, pairs = setup
    pa, pb = pairs[kind]
    I = mixed_partial(m, ids, pa, pb)
    fd = fd_mixed(m, ids, pa, pb)
    assert I.norm() > 1e-6  # non-degenerate
    assert relerr(I, fd) < 1e-5


@pytest.mark.parametrize("kind", ["cross", "same"])
def test_estimators_agree(setup, kind):
    m, ids, _, pairs = setup
    pa, pb = pairs[kind]
    I = mixed_partial(m, ids, pa, pb)
    cd = mixed_partial_cd(m, ids, pa, pb, delta=1e-4)
    assert relerr(cd, I) < 1e-6
    c = torch.randn(I.shape[0], dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    ex = scalar_rev_rev(m, ids, pa, pb, c)
    assert abs(ex - (c @ I).item()) < 1e-9 * max(1.0, abs(ex))


def test_first_derivatives(setup):
    m, ids, _, pairs = setup
    pa, pb = pairs["cross"]
    _, ga, gb = mixed_partial(m, ids, pa, pb, with_first=True)
    h = 1e-6
    with torch.no_grad():
        z = m.run(ids, [pa], [torch.tensor([h, -h], dtype=torch.float64)])
    assert relerr(ga, (z[0] - z[1]) / (2 * h)) < 1e-6
    assert relerr(gb, first_derivative(m, ids, pb)) < 1e-12


def test_route_additivity(setup):
    m, ids, _, pairs = setup
    for kind in ("cross", "same", "cross_layers"):
        pa, pb = pairs[kind]
        I = mixed_partial(m, ids, pa, pb)
        dec = route_decomposition(m, ids, pa, pb)
        assert set(dec) == set(ROUTES)
        assert relerr(sum(dec.values()), I) < 1e-9
        assert all(v.norm() > 0 for v in dec.values())


def test_all_linear_is_affine(setup):
    m, ids, z0, pairs = setup
    pa, pb = pairs["cross"]
    I = mixed_partial(m, ids, pa, pb, nonlinear=[])
    assert I.abs().max() < 1e-10
    TAPE.set_nonlinear([])
    try:
        with torch.no_grad():
            z = m.run(ids)
        g_lin = first_derivative(m, ids, pa)
    finally:
        TAPE.set_nonlinear(None)
    assert torch.allclose(z, z0, atol=1e-10)  # tangent plane passes through the clean point
    assert relerr(g_lin, first_derivative(m, ids, pa)) < 1e-10  # same first derivative


def test_frozen_pattern_clean_point(setup):
    m, ids, z0, pairs = setup
    TAPE.frozen_pattern = True
    try:
        with torch.no_grad():
            z = m.run(ids)
    finally:
        TAPE.frozen_pattern = False
    assert torch.allclose(z, z0, atol=1e-10)
    pa, pb = pairs["cross"]
    If = mixed_partial(m, ids, pa, pb, frozen_pattern=True)
    assert relerr(If, mixed_partial(m, ids, pa, pb)) > 1e-3  # it does change the interaction


def test_attribution_sums_to_exact(setup):
    m, ids, _, pairs = setup
    c = torch.randn(97, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
    for kind in ("cross", "same", "cross_layers", "cross_final"):
        pa, pb = pairs[kind]
        att = attribute(m, ids, pa, pb, c, positions={"A": pa.pos, "B": pb.pos})
        ex = scalar_rev_rev(m, ids, pa, pb, c)
        assert abs(att["total"] - ex) < 1e-8 * max(1.0, abs(ex)), kind
        # per-group terms equal the route decomposition projected on c
        dec = route_decomposition(m, ids, pa, pb)
        g = att["by_group"]
        assert abs(g["qknorm"] + g["score"] + g["softmax"] - (c @ dec["attn_qk"]).item()) < 1e-8
        assert abs(g["pv"] - (c @ dec["attn_pv"]).item()) < 1e-8
        assert abs(g["mlp"] - (c @ dec["mlp"]).item()) < 1e-8
        assert abs(g["norm"] + g["final"] - (c @ dec["norm"]).item()) < 1e-8
        # per-head and per-position splits are consistent with the layer totals
        for grp in ("score", "softmax", "pv"):
            assert abs(att["heads"][grp].sum().item() - g[grp]) < 1e-9
            assert abs(sum(att["by_pos"][grp].values()) - g[grp]) < 1e-9
        assert abs(sum(att["by_pos"]["mlp"].values()) - g["mlp"]) < 1e-9


def test_cross_position_needs_a_path(setup):
    """A perturbation after the last block at a non-readout position never reaches the
    readout, so its interaction with anything is exactly zero."""
    m, ids, _, pairs = setup
    pa, pb = pairs["cross"]
    last = m.n_layers - 1
    I = mixed_partial(m, ids, Pert(last, 2, pa.vec), pb)
    assert I.abs().max() == 0


def test_finite_interaction_scales_as_second_order(setup):
    m, ids, _, pairs = setup
    pa, pb = pairs["cross"]
    I = mixed_partial(m, ids, pa, pb)
    fi = finite_interaction(m, ids, pa, pb, [1e-3, 2e-3])
    assert relerr(fi[0] / 1e-6, I) < 1e-2
    ratio = (fi[1].norm() / fi[0].norm()).item()
    assert 3.9 < ratio < 4.1
