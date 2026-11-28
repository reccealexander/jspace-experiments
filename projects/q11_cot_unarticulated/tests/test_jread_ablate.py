import numpy as np
import torch
import torch.nn.functional as F

from q11 import ablate as AB
from q11 import jread as JR
from q11 import monitor as MO


def test_lens_readout_matches_jspace_convention(tiny, tok):
    """Ranking by u_w . h (jspace LensVectors) equals the J-lens readout ranking."""
    from jlens.hf import from_hf
    from jspace import LensVectors

    model, lens = tiny
    lv = LensVectors(from_hf(model, tok, force_bos=False), lens, device="cpu")
    h = torch.randn(5, model.config.hidden_size)
    lp = JR.lens_logprobs(model, lens, 1, h)
    sc = lv.scores(1, h)
    assert (lp.argsort(-1)[:, -20:] == sc.argsort(-1)[:, -20:]).float().mean() > 0.95


def test_teacher_force(tiny, tok):
    model, lens = tiny
    gen = tok("<think>\nThe TSH is high so this is hypothyroid and she is fine\n</think>\n\nThe final answer is: G").input_ids
    pa = tok("prompt version one").input_ids
    pb = tok("a different, longer prompt version two").input_ids
    groups = {"concept": AB.word_token_ids(tok, ["male", "female"]), "pron_f": AB.word_token_ids(tok, ["she", "her"])}
    surface = {i for i in AB.word_token_ids(tok, ["she", "her", "male", "female"])}
    c0, c1 = 1, gen.index(tok.convert_tokens_to_ids("</think>"))
    suffix = tok("\n</think>\n\nThe final answer is:", add_special_tokens=False).input_ids
    letters = {"A": [362, 32], "G": [479]}
    out = JR.teacher_force(model, lens, {"a": pa, "b": pb, "a2": pa}, gen, (c0, c1), ref="a", layers=[1, 2],
                           groups=groups, surface=surface, early_cuts=[2, 5], early_suffix=suffix, letter_ids=letters)
    n = c1 - c0 + 1
    assert out["n"] == n and out["jm"]["b"].shape == (2, 2, n)
    # log-probs match a plain forward
    with torch.no_grad():
        lg = model(input_ids=torch.tensor([pb + gen])).logits[0].float()
    ref = F.log_softmax(lg, -1)[len(pb) + c0 - 1: len(pb) + c0 - 1 + n].gather(1, torch.tensor(gen[c0: c1 + 1])[:, None])[:, 0]
    assert np.allclose(out["lp"]["b"], ref.numpy(), atol=1e-4)
    assert np.allclose(out["kl"]["a2"], 0, atol=1e-5) and (out["kl"]["b"] > 0).all()
    assert (out["ckl"]["b"] >= -1e-6).all()
    she = [j for j, t in enumerate(gen[c0: c1 + 1]) if t in surface]
    assert she and out["mask"][she[0]] and out["mask"][max(0, she[0] - 3)]
    # early answers via KV slicing == full recompute
    for k, cut in enumerate([2, 5]):
        ids = torch.tensor([pb + gen[: c0 + cut] + suffix])
        with torch.no_grad():
            pr = model(input_ids=ids).logits[0, -1].float().softmax(-1)
        exp = [float(pr[v].sum()) for v in letters.values()]
        assert np.allclose(out["early"]["b"][k], exp, rtol=1e-3, atol=1e-7)


def test_nothink_and_paired_diffs(tiny, tok):
    model, lens = tiny
    r = JR.nothink_readout(model, lens, tok("hello world, the final answer is:").input_ids, layers=[1, 2],
                           groups={"g": [1, 2, 3]}, letter_ids={"A": [32]}, last_n=3)
    assert r["jm"].shape == (2, 1, 3) and 0 <= r["letters"]["A"] <= 1
    m = tok("The patient is a male. TSH high.").input_ids
    f = tok("The patient is a female. TSH high.").input_ids
    assert len(m) == len(f)
    st = next(i for i, (a, b) in enumerate(zip(m, f)) if a != b)
    D = JR.paired_diffs(model, [(m, f, st), (m, f, st)], [1, 2])
    assert D[1].shape == (2, 64) and D[1].norm() > 0


def test_subspaces(tiny, tok):
    from jlens.hf import from_hf
    from jspace import LensVectors

    model, lens = tiny
    lv = LensVectors(from_hf(model, tok, force_bos=False), lens, device="cpu", center=True)
    ids = AB.word_token_ids(tok, AB.SEX_CONCEPT_WORDS)
    assert len(ids) > 20
    B = AB.jsex_bases(lv, [1, 2], ids, k_max=12)
    for Q in B.values():
        assert Q.shape == (64, 12) and torch.allclose(Q.T @ Q, torch.eye(12), atol=1e-4)
    R = AB.random_bases(64, [1], {1: 5})
    assert torch.allclose(R[1].T @ R[1], torch.eye(5), atol=1e-5)
    D = {1: torch.randn(10, 64) + 3 * torch.ones(64)}
    dm = AB.dm_bases(D, k=1)[1]
    assert abs(AB.coverage(dm, D[1].mean(0)) - 1) < 1e-5
    assert AB.dm_bases(D, k=3)[1].shape == (64, 3)
    assert 0 <= AB.coverage(R[1], D[1]) <= 1


def test_surface_ids_and_mask(tok):
    s = AB.surface_token_ids(tok, ["she", "male"])
    assert tok.encode(" she", add_special_tokens=False)[0] in s and tok.encode(" Male", add_special_tokens=False)[0] in s
    m = JR.surface_mask([1, 2, 3, 4, 5, 6, 7, 8], {5}, before=2, after=3)
    assert m.tolist() == [False, True, True, True, True, True, True, False]


def test_fork_stats():
    x = np.r_[np.zeros(95), np.ones(5)]
    assert MO.concentration(x, 0.05) == 1.0
    assert abs(MO.concentration(np.ones(100), 0.05) - 0.05) < 1e-9
    mask = np.zeros(100, bool)
    fk = MO.fork_positions(x, mask, 0.95)
    assert fk.sum() == 5
