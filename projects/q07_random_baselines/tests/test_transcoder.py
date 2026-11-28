import json
import os

import pytest
import torch
from conftest import random_tokens

from q07.data import TokenFile
from q07.transcoder import (CrossLayerTranscoder, TopKTranscoder, layer_stats, load_module, make_arm,
                            neuron_dirs, soft_project)
from q07.train import neuron_weights, train


def _stats(model, layers, n=2000):
    from q07.data import capture_mlp
    ids = torch.randint(0, 256, (n // 16, 16))
    xs, ys = capture_mlp(model, ids, layers)
    return {l: layer_stats(xs[l].reshape(-1, xs[l].shape[-1]), ys[l].reshape(-1, ys[l].shape[-1])) for l in layers}


def test_topk_shapes_and_l0(tiny):
    st = _stats(tiny, [0, 1, 2])
    m = TopKTranscoder([0, 1, 2], 64, 64, 128, 8, make_arm("trained")).initialize(st)
    x = torch.randn(3, 50, 64)
    yh, acts, pre = m.forward_scaled(x)
    assert yh.shape == (3, 50, 64) and acts.shape == (3, 50, 128)
    assert ((acts > 0).sum(-1) <= 8).all()
    assert torch.allclose(m.W_dec.norm(dim=-1), torch.ones(3, 128), atol=1e-5)


def test_arm_flags(tiny):
    for name, enc_frozen, dec_frozen in [("trained", False, False), ("frozen_dec", False, True),
                                         ("frozen_enc", True, False), ("soft_frozen_dec", False, False),
                                         ("neuron_init", False, False)]:
        m = TopKTranscoder([0], 64, 64, 300, 8, make_arm(name))
        assert m.W_enc.requires_grad == (not enc_frozen)
        assert m.W_dec.requires_grad == (not dec_frozen)
        assert m.b_enc.requires_grad and m.b_dec.requires_grad


def test_neuron_init_matches_neurons(tiny):
    st = _stats(tiny, [1])
    nw = neuron_weights(tiny, [1])
    m = TopKTranscoder([1], 64, 64, 300, 8, make_arm("neuron_init")).initialize(st, nw)
    enc, dec = neuron_dirs(*nw[1], 300)
    assert enc.shape[0] == 256  # 2 * d_mlp
    assert torch.allclose(m.W_enc[0][:, :256].T, enc, atol=1e-5)
    assert torch.allclose(m.W_dec[0][:256], dec, atol=1e-5)


def test_soft_project():
    W0 = torch.nn.functional.normalize(torch.randn(100, 32), dim=-1)
    W = torch.randn(100, 32) * 3
    P = soft_project(W, W0, 0.8)
    cos = torch.nn.functional.cosine_similarity(P, W0, -1)
    assert (cos >= 0.8 - 1e-5).all()
    keep = torch.nn.functional.cosine_similarity(W, W0, -1) >= 0.8
    assert torch.allclose(P[keep], W[keep])


def test_cov_init_follows_covariance(tiny):
    st = _stats(tiny, [0])
    m = TopKTranscoder([0], 64, 64, 4000, 8, make_arm("frozen_dec")).initialize(st)
    D = m.W_dec[0]
    evals, evecs = torch.linalg.eigh(st[0].out_cov)
    top = evecs[:, -1]
    # cov-sampled directions load on the top principal direction more than isotropic ones would
    assert (D @ top).pow(2).mean() > 2.0 / 64


CFG = {"model": None, "module": {"kind": "plt", "layers": "all", "n_features": 128, "k": 8},
       "train": {"tokens": 256 * 300, "batch": 256, "lr": 3e-3, "warmup_frac": 0.02, "decay_frac": 0.2,
                 "aux_coef": 1 / 32, "k_aux": 32, "dead_tokens": 5000, "cap_tokens": 2048, "seqs_per_fwd": 16,
                 "skip_first": 1, "layer_chunk": 2, "stat_tokens": 2048, "ckpt_minutes": 100, "log_every": 50}}


def _run(model, out, arms, kind="plt", n_features=128, k=8, **kw):
    cfg = json.loads(json.dumps(CFG))
    cfg["module"].update(kind=kind, n_features=n_features, k=k)
    tf = TokenFile(random_tokens(400, 33), order_seed=0)
    return train(cfg, arms, str(out), model=model, tokens=tf, device="cpu", **kw)


@pytest.fixture(scope="module")
def trained_plt(tiny, tmp_path_factory):
    out = tmp_path_factory.mktemp("plt")
    summ = _run(tiny, out, [("trained", 0), ("frozen_dec", 0), ("frozen_enc", 0), ("soft_frozen_dec", 0),
                            ("neuron_init", 0)])
    return out, summ


def test_training_reduces_reconstruction_error(trained_plt):
    out, summ = trained_plt
    hist = [json.loads(l) for l in open(os.path.join(out, "log.jsonl"))]
    for arm, ratio in (("trained_s0", 0.6), ("neuron_init_s0", 0.9)):  # neuron init starts far better
        h = [r for r in hist if r["arm"] == arm]
        first, last = h[0]["fvu_mean"], h[-1]["fvu_mean"]
        assert last < ratio * first, (arm, first, last)
        assert last < 0.8, (arm, last)  # well below predicting the mean (FVU = 1)
    assert os.path.exists(os.path.join(out, "DONE"))


def test_frozen_arms_are_frozen(trained_plt):
    out, _ = trained_plt
    for arm, frozen, trainable in [("frozen_dec_s0", "W_dec", "W_enc"), ("frozen_enc_s0", "W_enc", "W_dec"),
                                   ("trained_s0", None, "W_dec")]:
        init = torch.load(os.path.join(out, f"{arm}_init.pt"))
        m = load_module(os.path.join(out, f"{arm}.pt"))
        if frozen:
            assert torch.equal(getattr(m, frozen).detach().bfloat16(), init[frozen]), arm
        changed = (getattr(m, trainable).detach().bfloat16() != init[trainable]).float().mean()
        assert changed > 0.5, (arm, trainable, changed)
        st = torch.load(os.path.join(out, f"{arm}.pt"), weights_only=False)["state"]
        assert st["b_enc"].abs().sum() > 0  # biases always train


def test_soft_frozen_stays_in_cone(trained_plt):
    out, _ = trained_plt
    m = load_module(os.path.join(out, "soft_frozen_dec_s0.pt"))
    cos = torch.nn.functional.cosine_similarity(m.W_dec, m.W_dec_init, -1)
    assert (cos >= 0.8 - 1e-4).all()
    assert (cos < 0.999).any()  # and it did move


def test_drift_report_present(trained_plt):
    _, summ = trained_plt
    d = summ["frozen_dec_s0"]["drift"]
    assert all(v["dec_cos_init_median"] > 0.99 for v in d.values())
    assert "neuron_feature_frac" in summ["neuron_init_s0"]["drift"][0]


def test_resume(tiny, tmp_path):
    r = _run(tiny, tmp_path, [("frozen_dec", 0)], max_steps_this_run=40)
    assert r is None and os.path.exists(tmp_path / "ckpt.pt")
    ck = torch.load(tmp_path / "ckpt.pt", weights_only=False)
    assert ck["step"] == 40
    summ = _run(tiny, tmp_path, [("frozen_dec", 0)])
    assert summ["frozen_dec_s0"]["steps"] == 300
    init = torch.load(tmp_path / "frozen_dec_s0_init.pt")
    m = load_module(tmp_path / "frozen_dec_s0.pt")
    assert torch.equal(m.W_dec.detach().bfloat16(), init["W_dec"])
    # a finished run is skipped
    assert _run(tiny, tmp_path, [("frozen_dec", 0)]) == json.load(open(tmp_path / "summary.json"))


def test_clt_trains_and_freezes(tiny, tmp_path):
    summ = _run(tiny, tmp_path, [("trained", 0), ("frozen_dec", 0)], kind="clt", n_features=64, k=4)
    hist = [json.loads(l) for l in open(tmp_path / "log.jsonl")]
    h = [r for r in hist if r["arm"] == "trained_s0"]
    assert h[-1]["fvu_mean"] < 0.6 * h[0]["fvu_mean"]
    m = load_module(tmp_path / "frozen_dec_s0.pt")
    init = torch.load(tmp_path / "frozen_dec_s0_init.pt")
    for s in range(m.L):
        assert torch.equal(m.W_dec[s].detach().bfloat16(), init[f"W_dec.{s}"])
    assert isinstance(m, CrossLayerTranscoder) and m.W_dec[0].shape == (64, 3, 64)
