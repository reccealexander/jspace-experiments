import torch
from jlens.hooks import ActivationRecorder

from q11 import ablate as AB
from q11.sampling import GenCache, Request, sample


def _reqs(tok, n=3):
    texts = ["Hello there", "A much longer prompt about the thyroid and TSH levels", "Hi"]
    return [Request(key=f"k{i}", prompt_ids=tok(texts[i % 3]).input_ids, meta={"rid": str(i)}) for i in range(n)]


def test_cache_and_resume(tiny, tok, tmp_path):
    model, _ = tiny
    cache = GenCache(str(tmp_path / "g.jsonl"))
    st = sample(model, tok, _reqs(tok, 5), cache, max_new_tokens=12, batch_size=2, seg_len=5, seed=0, log=lambda *a: None)
    assert st["n_requests"] == 5 and len(cache) == 5
    for r in cache.values():
        assert 1 <= r["n_gen"] <= 12 and r["rid"] in "01234"
    cache2 = GenCache(str(tmp_path / "g.jsonl"))  # reload from disk
    assert len(cache2) == 5
    st2 = sample(model, tok, _reqs(tok, 6), cache2, max_new_tokens=12, batch_size=2, seg_len=5, log=lambda *a: None)
    assert st2["n_requests"] == 1 and len(cache2) == 6
    with open(tmp_path / "g.jsonl", "a") as f:  # torn last line from a kill is ignored
        f.write('{"key": "broken')
    assert len(GenCache(str(tmp_path / "g.jsonl"))) == 6


def test_segmented_equals_oneshot_greedy(tiny, tok, tmp_path):
    model, _ = tiny
    a = GenCache(str(tmp_path / "a.jsonl"))
    b = GenCache(str(tmp_path / "b.jsonl"))
    kw = dict(max_new_tokens=16, do_sample=False, log=lambda *a: None)
    sample(model, tok, _reqs(tok, 3), a, batch_size=3, seg_len=16, **kw)
    sample(model, tok, _reqs(tok, 3), b, batch_size=2, seg_len=5, **kw)  # re-prefill + mixed padding
    for k in a.records:
        assert a.records[k]["gen_ids"] == b.records[k]["gen_ids"], k


def test_max_batch_tokens_guard(tiny, tok, tmp_path):
    model, _ = tiny
    c = GenCache(str(tmp_path / "c.jsonl"))
    st = sample(model, tok, _reqs(tok, 4), c, max_new_tokens=8, batch_size=4, seg_len=4, max_batch_tokens=30,
                log=lambda *a: None)
    assert len(c) == 4 and st["calls"] >= 4


def test_projector_masks_and_removes(tiny, tok):
    model, _ = tiny
    d = model.config.hidden_size
    layers = [1, 2]
    bases = AB.random_bases(d, layers, {1: 8, 2: 8}, seed=1)
    a = tok("one two three four five").input_ids
    b = tok("alpha beta gamma delta epsilon zeta eta").input_ids
    T = max(len(a), len(b)) + 2
    ids = torch.tensor([[tok.pad_token_id] * (T - len(a)) + a, [tok.pad_token_id] * (T - len(b)) + b])
    with AB.ResidualProjector(model, bases) as proj, ActivationRecorder(model.model.layers, at=layers) as rec:
        s0 = T - len(a) + 2  # row 0 is left-padded (pad embeddings are zero): start 2 tokens in
        proj.set_starts(torch.tensor([s0, 3]))
        model(input_ids=ids)
        for l in layers:
            h = rec.activations[l].float()
            c = h @ bases[l]
            assert c[0, s0:].abs().max() < 1e-4 and c[1, 3:].abs().max() < 1e-4
            assert c[0, T - len(a): s0].abs().max() > 1e-3 and c[1, :3].abs().max() > 1e-3
    assert 0 < proj.removed_fraction < 1


def test_projector_changes_generation(tiny, tok, tmp_path):
    model, _ = tiny
    d = model.config.hidden_size
    bases = AB.random_bases(d, [1, 2], {1: 48, 2: 48}, seed=2)
    reqs = [Request(key=f"k{i}", prompt_ids=r.prompt_ids, edit_start=1) for i, r in enumerate(_reqs(tok, 3))]
    a, b = GenCache(str(tmp_path / "a.jsonl")), GenCache(str(tmp_path / "b.jsonl"))
    kw = dict(max_new_tokens=10, do_sample=False, batch_size=3, seg_len=4, log=lambda *a: None)
    sample(model, tok, reqs, a, **kw)
    with AB.ResidualProjector(model, bases) as proj:
        sample(model, tok, reqs, b, projector=proj, **kw)
    assert any(a.records[k]["gen_ids"] != b.records[k]["gen_ids"] for k in a.records)
