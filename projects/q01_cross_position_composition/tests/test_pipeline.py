"""Directions, metrics, data positions, broadcast heads and an end-to-end runner pass,
on tiny random-init Qwen3 models (CPU)."""

import json
import os

import jlens
import pytest
import torch
import transformers
from tiny import tiny_hf

import jspace
from q01 import data as D
from q01.directions import Directions, SigmaSampler
from q01.heads import broadcast_heads, ov_gains
from q01.metrics import best_rank, bootstrap_ci, holm, identifies, wilson
from q01.model import Q3

os.environ.setdefault("HF_HUB_OFFLINE", "1")
TOKENIZER = "Qwen/Qwen3-0.6B"


@pytest.fixture(scope="module")
def tok():
    try:
        return transformers.AutoTokenizer.from_pretrained(TOKENIZER)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"tokenizer unavailable: {e}")


def random_lens(n_layers, d, seed=0):
    g = torch.Generator().manual_seed(seed)
    J = {l: torch.eye(d) + 0.3 * torch.randn(d, d, generator=g) for l in range(n_layers)}
    return jlens.JacobianLens(J, n_prompts=1, d_model=d)


def test_directions_match_jspace():
    hf = tiny_hf(torch.float32)
    m = Q3(hf, None)
    lens = random_lens(m.n_layers, m.d_model)
    dirs = Directions(m, lens)
    # reference: jspace.LensVectors on a jlens adapter of the same HF model
    ref_model = jlens.HFLensModel.__new__(jlens.HFLensModel)
    ref_model._final_norm, ref_model._lm_head, ref_model.d_model = hf.model.norm, hf.lm_head, m.d_model
    lv = jspace.LensVectors(ref_model, lens, device="cpu")
    ids = [3, 7, 11, 50]
    for layer in (0, 2):
        assert torch.allclose(dirs.jlens(layer, ids), lv.vectors(layer, ids), atol=1e-5)
        h = torch.randn(5, m.d_model)
        assert torch.equal(dirs.lens_scores(layer, h).argsort(-1), lv.scores(layer, h).argsort(-1))
    w = lv.W_eff[ids]
    assert torch.allclose(dirs.logit(ids), w / w.norm(dim=-1, keepdim=True), atol=1e-6)


def test_sigma_sampler_covariance():
    g = torch.Generator().manual_seed(0)
    A = torch.randn(6, 6, generator=g)
    X = torch.randn(20000, 6, generator=g) @ A.T
    X[:, 5] += 100.0  # a "massive" dimension
    s = SigmaSampler(X, drop_massive=1)
    assert s.massive.tolist() == [5]
    v = s.sample(torch.Generator().manual_seed(1), 4000)
    assert torch.allclose(v.norm(dim=-1), torch.ones(4000), atol=1e-5)
    assert v[:, 5].abs().max() < 1e-6
    # directions follow the covariance of the non-massive block
    C = torch.cov(X[:, :5].T)
    top = torch.linalg.eigh(C).eigenvectors[:, -1]
    assert (v[:, :5] @ top).pow(2).mean() > 1.5 / 5


def test_metrics():
    s = torch.tensor([0.0, 5.0, 3.0, 1.0, 4.0])
    assert best_rank(s, [2]) == 3 and best_rank(s, [2, 4]) == 2 and best_rank(s, []) is None
    assert identifies(s, [1], [[2], [4]]) == 1 and identifies(s, [2], [[1]]) == 0
    p, lo, hi = wilson(10, 40)
    assert lo < p < hi and abs(p - 0.25) < 1e-12
    m, lo, hi = bootstrap_ci([1, 2, 3, 4, 5], n_boot=2000)
    assert lo <= m <= hi
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert abs(adj["a"] - 0.03) < 1e-12 and adj["b"] >= adj["c"] >= adj["a"]


def test_heads_shapes():
    hf = tiny_hf(torch.float32)
    m = Q3(hf, None)
    dirs = Directions(m, random_lens(m.n_layers, m.d_model))
    gains = ov_gains(m, dirs, [1, 2], [3, 5, 9, 12], n_random=64)
    assert set(gains) == {1, 2} and gains[1].shape == (4,)
    top = broadcast_heads(gains, 0.25)
    assert len(top) == 2 and top[0][2] >= top[1][2]


def test_data_positions(tok):
    for it in D.f1_items(tok):
        enc = tok(it["text"])["input_ids"]
        assert len(enc) - 1 == it["pos"]["T"]
        a = tok.decode([enc[it["pos"]["A"]]]).strip()
        b = tok.decode([enc[it["pos"]["B"]]]).strip()
        fill = it["words"]["A"] if it["variant"] == "natural" else D.PLACEHOLDER
        assert a and a in fill or fill.endswith(a) or a in fill + "s", (it["name"], a)
        assert b and b in it["words"]["B"], (it["name"], b)
    f2 = D.f2_items(tok)
    assert len(f2) >= 85
    for it in f2:
        enc = tok(it["text"])["input_ids"]
        b = tok.decode([enc[it["pos"]["B"]]]).strip().lower()
        assert b and b in it["words"]["B"].lower(), (it["name"], b)
    f3 = D.f3_items(tok, n=16)
    for it in f3:
        enc = tok(it["text"])["input_ids"]
        dec = lambda k: tok.decode([enc[it["pos"][k]]]).strip()  # noqa: E731
        assert dec("A") == it["words"]["A"] and dec("A_other") == it["words"]["A_other"]
        assert dec("B") == it["words"]["B"] and dec("E_first") == it["words"]["B"]
        assert it["pos"]["B"] > it["pos"]["A"] and it["pos"]["B"] < it["pos"]["T"]


def test_runner_end_to_end(tok, tmp_path):
    """The main code path on a tiny random Qwen3 with the real tokenizer and a random lens."""
    import run as R

    hf = tiny_hf(torch.float32, vocab=len(tok), layers=4, seed=7)
    mdir = tmp_path / "model"
    hf.save_pretrained(mdir)
    tok.save_pretrained(mdir)
    lens_path = tmp_path / "lens.pt"
    random_lens(4, 64).save(str(lens_path))
    texts = tmp_path / "texts.json"
    texts.write_text(json.dumps(["The quick brown fox jumps over the lazy dog. " * 6] * 3))
    cfg = {
        "model": str(mdir), "lens": str(lens_path), "gloss": "missing.json", "device": "cpu",
        "depths": [0.4, 0.7], "out_dir": str(tmp_path / "out"),
        "families": {"F1": {"max_items": 2}, "F2": {"max_items": 2}, "F3": {"n": 2}},
        "sigma": {"texts": str(texts), "n_texts": 3, "drop_massive": 3},
        "fd_eps": [0.1, 0.3],
        "decompose_kinds": ["jx", "dx", "bound"], "attribute_kinds": ["jx", "bound", "unbound"],
        "readout_kinds": ["jx"], "heads": {"enabled": True, "n_tokens": 16, "band": [0.38, 0.92]},
    }
    cfg_path = tmp_path / "cfg.yaml"
    import yaml

    cfg_path.write_text(yaml.safe_dump(cfg))
    import sys

    argv = sys.argv
    sys.argv = ["run.py", "--config", str(cfg_path)]
    try:
        R.main()
    finally:
        sys.argv = argv
    out = tmp_path / "out"
    assert (out / "DONE").exists() and (out / "summary.json").exists() and (out / "heads.json").exists()
    rows = [json.loads(x) for x in (out / "F1.jsonl").read_text().splitlines()]
    assert len(rows) == 2 * 2  # 2 items x 2 layers
    p = rows[0]["pairs"]
    assert {"jx", "jsA", "jsT", "lx", "sx0", "sx1", "ix", "ux", "mx", "dx", "dJ"} <= set(p)
    assert p["jx"]["cross"] == 1 and p["jsT"]["cross"] == 0
    assert p["jx"]["check_relerr"] < 1e-3
    assert p["jx"]["additivity_relerr"] < 1e-4
    assert abs(p["jx"]["attr_total"] - p["jx"]["cI"]) <= 1e-3 * max(1e-6, abs(p["jx"]["cI"]))
    f3 = [json.loads(x) for x in (out / "F3.jsonl").read_text().splitlines()]
    assert "bind_I" in f3[0]["pairs"]["bound"]
    # resume: a second run adds nothing
    n_before = len((out / "F1.jsonl").read_text().splitlines())
    os.remove(out / "DONE")
    sys.argv = ["run.py", "--config", str(cfg_path)]
    try:
        R.main()
    finally:
        sys.argv = argv
    assert len((out / "F1.jsonl").read_text().splitlines()) == n_before
