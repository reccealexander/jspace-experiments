"""Tests for jspace on jlens's tiny CPU decoder (with an RMSNorm final norm)."""

import importlib.util
import os

import jlens
import pytest
import torch

import jspace

_TINY = os.path.join(os.path.dirname(__file__), "..", "external", "jacobian-lens", "tests", "tiny.py")
_spec = importlib.util.spec_from_file_location("jlens_tiny", _TINY)
_tiny = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tiny)
TinyDecoder = _tiny.TinyDecoder

PROMPTS = ["the quick brown fox jumps over the lazy dog " * 2, "pack my box with five dozen liquor jugs " * 2]


@pytest.fixture(scope="module")
def setup():
    model = TinyDecoder(n_layers=4, d_model=8, vocab_size=32)
    model.norm = torch.nn.RMSNorm(8)
    with torch.no_grad():
        model.norm.weight.uniform_(0.5, 1.5)
    for p in model.parameters():
        p.requires_grad_(False)
    lens = jlens.fit(model, PROMPTS)
    return model, lens, jspace.LensVectors(model, lens, device="cpu")


def test_scores_match_lens_ranking(setup):
    model, lens, lv = setup
    h = torch.randn(5, 8)
    for layer in lens.source_layers:
        readout = model.unembed(lens.transport(h, layer))
        scores = lv.scores(layer, h)
        assert torch.equal(readout.argsort(-1), scores.argsort(-1))


def test_vectors_match_dictionary(setup):
    _, _, lv = setup
    ids = [3, 7, 11]
    assert torch.allclose(lv.vectors(1, ids), lv.unit(1)[ids], atol=1e-6)


def test_swap_exchanges_coordinates(setup):
    _, _, lv = setup
    v_s, v_t = lv.vectors(1, [3])[0], lv.vectors(1, [7])[0]
    edit = jspace.swap({1: v_s}, {1: v_t})
    h = torch.randn(1, 4, 8)
    out = edit(1, h)
    V = torch.stack([v_s, v_t], 1)
    c_before, c_after = h @ torch.linalg.pinv(V).T, out @ torch.linalg.pinv(V).T
    assert torch.allclose(c_after, c_before.flip(-1), atol=1e-5)
    P = V @ torch.linalg.pinv(V)  # projector onto span(V)
    assert torch.allclose(out - out @ P.T, h - h @ P.T, atol=1e-5)


def test_swap_respects_positions(setup):
    _, _, lv = setup
    edit = jspace.swap({1: lv.vectors(1, [3])[0]}, {1: lv.vectors(1, [7])[0]}, positions=[2])
    h = torch.randn(1, 4, 8)
    out = edit(1, h)
    assert torch.equal(out[0, [0, 1, 3]], h[0, [0, 1, 3]])
    assert not torch.allclose(out[0, 2], h[0, 2])


def test_swap_clamped_is_idempotent_and_matches_swap_on_clean(setup):
    _, _, lv = setup
    src, tgt = {1: lv.vectors(1, [3])[0]}, {1: lv.vectors(1, [7])[0]}
    h = torch.randn(1, 4, 8)
    for alpha in [1.0, 2.0]:
        clamped = jspace.swap_clamped(src, tgt, {1: h[0]}, alpha=alpha)
        once = clamped(1, h)
        # on the clean residual it equals the plain swap
        assert torch.allclose(once, jspace.swap(src, tgt, alpha=alpha)(1, h), atol=1e-5)
        # re-applying does not move it further (the plain swap would undo/compound)
        assert torch.allclose(clamped(1, once), once, atol=1e-5)


def test_project_out_is_orthogonal():
    h = torch.randn(6, 8)
    dirs = torch.randn(6, 3, 8)
    out = jspace.project_out(h, dirs)
    assert torch.allclose(torch.einsum("nkd,nd->nk", dirs, out), torch.zeros(6, 3), atol=1e-5)


def test_ablate_topk_removes_top_tokens(setup):
    _, _, lv = setup
    h = torch.randn(1, 4, 8)
    edit = jspace.ablate_topk(lv, k=2)
    out = edit(1, h)[0]
    top = lv.scores(1, h[0]).topk(2, dim=-1).indices
    dots = torch.einsum("nkd,nd->nk", lv.unit(1)[top], out)
    assert dots.abs().max() < 1e-4


def test_edits_hook_changes_output(setup):
    model, _, _ = setup
    ids = model.encode(PROMPTS[0])
    clean = jspace.final_logits(model, ids)
    same = jspace.final_logits(model, ids, {1: lambda layer, h: h})
    assert torch.equal(clean, same)
    shifted = jspace.final_logits(model, ids, {1: lambda layer, h: h + 1.0})
    assert not torch.allclose(clean, shifted)


def test_nn_omp_recovers_sparse_nonneg_combination():
    torch.manual_seed(0)
    D = torch.randn(200, 64)
    D = D / D.norm(dim=-1, keepdim=True)
    true_ids = torch.tensor([[5, 50, 120], [7, 8, 9]])
    coefs = torch.tensor([[2.0, 1.0, 0.5], [1.5, 1.5, 1.0]])
    x = torch.einsum("nk,nkd->nd", coefs, D[true_ids])
    dec = jspace.nn_omp(x, D, k=5)
    for i in range(2):
        found = set(dec.support[i][dec.coef[i] > 1e-3].tolist())
        assert set(true_ids[i].tolist()) <= found
    assert (dec.cone_residual / dec.norm).max() < 1e-2
    assert (dec.span_residual <= dec.cone_residual + 1e-5).all()
    assert (dec.coef >= 0).all()


def test_nnls_pg_matches_unconstrained_when_positive():
    torch.manual_seed(1)
    A = torch.randn(3, 20, 4)
    c_true = torch.rand(3, 4) + 0.5
    x = (A @ c_true[..., None])[..., 0]
    c = jspace.nnls_pg(A, x, n_iter=2000)
    assert torch.allclose(c, c_true, atol=1e-3)
