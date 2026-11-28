import jlens
import numpy as np
import pytest
import torch

import jspace
from conftest import TEXTS
from q04 import lora as L
from q04.analysis import Analyzer, ablate_subspace, ablate_topk_lite, batched_forward, loco_accuracy, orthonormal
from q04.lensfit import drift_metrics, fit_lens, freeze_decision, token_vectors
from q04.tasks import TaskFamily, encode


@pytest.fixture
def setup(tok, tiny):
    L.inject_lora(tiny, r=4, alpha=8)
    model = jlens.from_hf(tiny, tok)
    lens, even, odd = fit_lens(model, TEXTS[:2], list(range(model.n_layers - 1)), dim_batch=8, log=lambda *a: None)
    return tiny, model, lens, even, odd


def test_ablate_lite_matches_jspace(tok, setup):
    _, model, lens, _, _ = setup
    lv = jspace.LensVectors(model, lens, device="cpu")
    ids = torch.tensor([encode(tok, "Fact: The capital of the country where the Eiffel Tower is located is")])
    excl = jspace.final_logits(model, ids).topk(10, dim=-1).indices
    pos = list(range(1, ids.shape[1]))
    h = torch.randn(1, ids.shape[1], model.d_model)
    a = ablate_topk_lite(lv, 5, excl, pos)(2, h)
    b = jspace.ablate_topk(lv, 5, exclude=excl, positions=pos)(2, h)
    assert torch.allclose(a, b, atol=1e-4)


def test_ablate_subspace_removes_projection():
    d = 16
    Q = {0: orthonormal(torch.randn(3, d))}
    h = torch.randn(1, 5, d)
    out = ablate_subspace(Q, [1, 2, 3, 4])(0, h)
    assert torch.allclose(out[0, 0], h[0, 0])
    assert (out[0, 1:] @ Q[0]).abs().max() < 1e-5


def test_batched_forward_matches_single(tok, setup):
    _, model, _, _, _ = setup
    seqs = [encode(tok, t) for t in ["Fact: The capital of France is", "Fact: The capital of the country whose capital is Rome is"]]
    out = list(batched_forward(model, seqs, [2], tok.pad_token_id, batch_size=8))
    _, acts, logits, lengths = out[0]
    for b, s in enumerate(seqs):
        single = jspace.final_logits(model, torch.tensor([s]))[-1]
        assert torch.allclose(logits[b], single, atol=1e-4)
        res = jspace.residuals(model, torch.tensor([s]), [2])[2]
        assert torch.allclose(acts[2][b, : len(s)], res, atol=1e-4)


def test_loco_accuracy_separable_vs_random():
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(5), 40)
    groups = np.tile(np.arange(4), 50)
    centers = rng.normal(size=(5, 20)) * 5
    X = centers[labels] + rng.normal(size=(200, 20))
    assert loco_accuracy(X, labels, groups) > 0.95
    assert loco_accuracy(rng.normal(size=(200, 20)), labels, groups) < 0.45


def test_token_vectors_match_full_fit(setup):
    """The cheap VJP refit reproduces W_eff[ids] @ J of jlens's own estimator."""
    _, model, lens, _, _ = setup
    W = jspace.effective_unembed(model)
    ids = [5, 17, 99, 1234, 40000]
    layers = [2, 3, 4]
    vecs, n = token_vectors(model, TEXTS[:2], layers, W[ids], batch=2)
    assert n == 2
    for l in layers:
        ref = W[ids] @ lens.jacobians[l]
        assert torch.allclose(vecs[l], ref, rtol=1e-3, atol=1e-5 * ref.abs().max().item())


def test_drift_metrics_and_decision(setup, tok):
    _, model, lens, even, odd = setup
    W = jspace.effective_unembed(model)
    same = drift_metrics(lens, lens, W, [1, 2, 3])
    assert abs(same["matrix_cos_mean"] - 1) < 1e-6 and same["rel_frob_mean"] < 1e-6
    noise = drift_metrics(even, odd, W, [1, 2, 3])
    assert noise["matrix_cos_mean"] < 1.0
    assert freeze_decision(0.5, 0.52, 0.99)["freeze_ok"]
    assert not freeze_decision(0.5, 0.40, 0.99)["freeze_ok"]
    assert not freeze_decision(0.5, 0.50, 0.90)["freeze_ok"]


def test_analyzer_end_to_end(tok, setup):
    hf, model, lens, _, _ = setup
    fam = TaskFamily(tok)
    cfg = {"max_per_set": 4, "max_trials_per_set": 4, "max_probe_items": 160, "n_targets": 1,
           "debug_all_items": True, "batch_size": 8}
    an = Analyzer(model, tok, lens, fam, cfg, device="cpu", wiki_texts=TEXTS[:1], refit_prompts=TEXTS[:2])
    assert an.swap_layers and set(an.swap_layers) <= set(an.band_layers)
    _, top1 = an.wiki()
    res, _ = an.run(base_top1=top1)
    s = res["summary"]
    assert set(s["acc"]) >= {"cap_practiced", "cap_template", "cap_heldout", "onehop"}
    sw = s["swap"]["cap_practiced"]
    assert sw["n"] == 4
    assert {"j_a1", "j_a2", "jrefit_a2", "logit_a2", "ctrl_a2", "j_final_a2", "ortho_a2"} <= set(sw)
    # refitting on the lens's own prompts at the unchanged base reproduces the frozen vectors
    assert s["refit_vec_cos_frozen_mean"] > 0.999
    assert sw["jrefit_a2"]["success"][0] == sw["j_a2"]["success"][0]
    ab = s["ablation"]["cap_practiced"]
    assert {"abl_j10_win", "abl_j10_band", "abl_rand10_win", "abl_country_win"} <= set(ab)
    assert abs(s["wiki"]["top1_agree_base"] - 1.0) < 1e-9  # same model as the base
    assert any(k.endswith("/outside_j") for k in s["probes"])
    # vectorized J-presence equals a direct per-item computation
    r0 = res["clean"]["cap_practiced"][0]
    it0 = an.sets["cap_practiced"][0]
    res0 = jspace.residuals(model, an.ids(it0), an.band_layers)
    cid0 = fam.countries[it0.country]["token_id"]
    for i, l in enumerate(an.band_layers):
        sc = an.lv.scores(l, res0[l][-1])
        assert abs(r0["bridge_rr"]["final"][i] - 1.0 / (int((sc > sc[cid0]).sum()) + 1)) < 1e-6
    # a swap at alpha=0 equivalent: clamped swap with source == target leaves logits unchanged
    it = an.sets["cap_practiced"][0]
    ids = an.ids(it)
    clean = jspace.residuals(model, ids, list(range(model.n_layers)))
    cid = fam.countries[it.country]["token_id"]
    v = an._vecs(an.swap_layers, cid, "jlens")
    w = an._vecs(an.swap_layers, fam.countries["Japan"]["token_id"], "jlens")
    edit0 = jspace.swap_clamped(v, w, clean, alpha=0.0, positions=list(range(1, ids.shape[1])))
    out0 = jspace.final_logits(model, ids, {l: edit0 for l in an.swap_layers})
    assert torch.allclose(out0, jspace.final_logits(model, ids), atol=1e-4)
