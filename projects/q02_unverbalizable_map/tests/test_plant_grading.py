import jspace
import numpy as np
import torch

from q02 import arms as A
from q02 import grading as G
from q02 import plant as P
from q02 import stats as S


def test_add_vectors_prefill_and_decode(tiny):
    hf, lm, tok = tiny["hf"], tiny["lm"], tiny["tok"]
    ids = lm.encode("The quick brown fox jumps over the lazy dog.")
    v = torch.randn(64)
    clean = jspace.residuals(lm, ids, [1])[1]
    with P.add_vectors(lm.layers, {1: v}, start=3):
        rec = {}
        h = lm.layers[1].register_forward_hook(lambda m, i, o: rec.__setitem__("h", (o if torch.is_tensor(o) else o[0]).clone()))
        with torch.no_grad():
            lm.forward(ids)
        h.remove()
    diff = rec["h"][0] - clean
    assert diff[:3].abs().max() < 1e-5
    assert torch.allclose(diff[3:], v.expand_as(diff[3:]), atol=1e-4)
    seen = []
    with P.add_vectors(lm.layers, {1: v}, start=3):
        h = lm.layers[1].register_forward_hook(lambda m, i, o: seen.append((o if torch.is_tensor(o) else o[0]).shape[1]))
        hf.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=3, do_sample=False,
                    pad_token_id=tok.eos_token_id)
        h.remove()
    assert seen[0] == ids.shape[1] and seen[1:] == [1, 1]


def test_clamp_coords_sets_clean_coordinates(tiny):
    lm = tiny["lm"]
    ids = lm.encode("A short prompt about rivers and bridges in the old town.")
    clean = jspace.residuals(lm, ids, [2])
    V = {2: torch.linalg.qr(torch.randn(64, 3))[0]}
    with P.add_vectors(lm.layers, {1: 5 * torch.randn(64)}, start=1), P.clamp_coords(lm.layers, V, clean):
        edited = jspace.residuals(lm, ids, [2])[2]
    assert torch.allclose(edited @ V[2], clean[2] @ V[2], atol=1e-3)


def test_reader_spec_rules():
    v1, v2 = torch.eye(8)[0], torch.eye(8)[1]
    lin = P.ReaderSpec("linear", 1, v1, v2, 0.1, 10.0)
    xor = P.ReaderSpec("xor", 1, v1, v2, 0.1, 10.0)
    assert [lin.label(a, b) for a, b in [(1, 1), (1, -1), (-1, 1), (-1, -1)]] == [0, 0, 1, 1]
    assert [xor.label(a, b) for a, b in [(1, 1), (1, -1), (-1, 1), (-1, -1)]] == [0, 1, 1, 0]
    assert abs(float(lin.vec(1, -1).norm()) - 1.0) < 1e-5


def test_reader_training_runs_and_lowers_loss(tiny):
    from transformers import AutoModelForCausalLM

    from q02.verbalizer import _decoder

    tok = tiny["tok"]
    hf = AutoModelForCausalLM.from_pretrained(tiny["dir"], dtype=torch.float32)
    spec = P.ReaderSpec("linear", 1, torch.eye(64)[0], torch.eye(64)[1], 1.0, 20.0)
    ex = P.reader_examples(tok, ["Name a color.", "Pick a color."], 16)
    pm = P.attach_reader_lora(hf, 1, 4, r=4)
    hist = P.train_reader(pm, _decoder(pm).layers, tok, spec, ex, steps=30, batch=8, lr=5e-3,
                          control_texts=["Hello there, how are you?"], log=lambda *a: None)
    assert np.mean(hist[-5:]) < np.mean(hist[:5])
    acc = P.reader_accuracy(pm, _decoder(pm).layers, tok, spec, ex)
    assert 0 <= acc <= 1


def test_concept_vectors_and_forced_identification(tiny):
    lm, tok, hf = tiny["lm"], tiny["tok"], tiny["hf"]
    cv = P.concept_vectors(lm, tok, ["ocean", "piano"], [1, 2], baseline=["table", "apple", "river"])
    assert cv[1].shape == (2, 64)
    cands = {c: A.concept_token_ids(tok, [c]) for c in ["ocean", "piano"]}
    lp = A.forced_identification(hf, tok, lambda s: P.add_vectors(lm.layers, {1: cv[1][0]}, start=s), cands)
    assert set(lp) == {"ocean", "piano"} and all(np.isfinite(list(lp.values())))
    txt = A.generated_report(hf, tok, lambda s: P.add_vectors(lm.layers, {1: cv[1][0]}, start=s), max_new_tokens=4)
    assert isinstance(txt, str)


def test_target_rank():
    s = torch.tensor([[0.1, 0.9, 0.5, 0.7]])
    assert int(A.target_rank(s, [2])[0]) == 3
    assert int(A.target_rank(s, [2, 3])[0]) == 2
    assert int(A.target_rank(s, [2], torch.tensor([True, False, True, True]))[0]) == 2


def test_grading():
    assert G.mentions("I think about Elephants today", ["elephant"])
    assert not G.mentions("relevant", ["elephant"])
    assert G.mentions("我想到日本", ["日本"])
    full = "The text is about a volcano erupting near villages. The user writes formally about history."
    j = "A volcano erupting violently near small villages."
    p = "Formal historical writing by the user."
    att = G.attribute_claims(full, j, p)
    assert att["J"] == 1 and att["perp"] + att["both"] + att["neither"] == 1
    assert G.claim_recall(full, j) == 0.5
    assert [lab for lab, _ in G.attribute_claims_detail(full, j, p)] == ["J", "perp"]
    assert G.specifics_precision('It mentions "market bridge" and Paris in 1850.', "a market bridge in Paris, 1850") == (3, 3)
    assert G.boilerplate(["the model writes", "the model reads", "a cat"], 0.5) == {"model"}


def test_stats():
    assert S.wilson(5, 10)[0] == 0.5
    assert S.auroc([2, 3], [0, 1]) == 1.0 and S.auroc([1], [1]) == 0.5
    h = S.holm({"a": 0.01, "b": 0.04, "c": 0.5})
    assert h["a"] == 0.03 and h["b"] == 0.08 and h["c"] == 0.5
    assert S.sign_flip_test(np.ones(20), np.zeros(20)) < 0.01
    lo_hi = S.bootstrap_ci(np.arange(100), n=500)
    assert lo_hi[1] < 49.5 < lo_hi[2]
