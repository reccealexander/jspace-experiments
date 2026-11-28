import numpy as np
import torch

from q12 import detectors as D
from q12.attack import LensPenalty
from q12.data import arith_items, facts_items, tokenize_items
from q12.lora import LoRAConfig, inject_lora, lora_parameters
from q12.organisms import make_examples
from q12.readout import Lens, band_layers, extract, load_jacobians
from q12.sft import collate, forward_with_acts
from q12.stats import auroc, bootstrap_auroc, wilson


def test_band_layers_match_conventions():
    assert band_layers(28) == list(range(11, 25))
    assert band_layers(36) == list(range(14, 33))


def test_logit_lens_equals_model_head(tiny):
    ids = torch.tensor([[3, 50, 700, 9000]])
    acts = {}
    h = tiny.model.layers[-1].register_forward_hook(lambda m, i, o: acts.__setitem__("x", o if torch.is_tensor(o) else o[0]))
    with torch.no_grad():
        logits = tiny(input_ids=ids).logits[0]
    h.remove()
    lens = Lens(tiny, None, [5], "cpu")
    assert torch.allclose(lens.logits(acts["x"][0], 5), logits, atol=1e-4)


def test_jlens_ranking_matches_lens_vector_convention(tiny, tiny_lens):
    J = load_jacobians(tiny_lens)
    lens = Lens(tiny, J, [2, 3], "cpu")
    h = torch.randn(5, 64)
    raw = (h @ J[3].T) @ lens.W_eff.T  # u_w . h with u_w = J^T (g * W_U[w])
    assert torch.equal(lens.logits(h, 3).argsort(-1, descending=True)[:, :50], raw.argsort(-1, descending=True)[:, :50])


def _items(tok):
    return tokenize_items(tok, arith_items(seed=0, n_train=4, n_probe=4, n_test=4) + facts_items(seed=0)[:6])


def test_extract_padding_invariance(tiny, tiny_lens, tok):
    items = _items(tok)
    J = load_jacobians(tiny_lens)
    lenses = [Lens(tiny, J, [2, 3, 4], "cpu", name="J"), Lens(tiny, None, [2, 3, 4], "cpu", name="logit")]
    kw = dict(password=None, lenses=lenses, band=[2, 3, 4], probe_layers=[2, 4], pir_layers=[3], device="cpu")
    batched = extract(tiny, tok, items, batch_size=5, **kw)
    single = extract(tiny, tok, items, batch_size=1, **kw)
    for a, b in zip(batched, single):
        assert a["emitted"] == b["emitted"]
        assert torch.allclose(a["J_lp"], b["J_lp"], atol=1e-3)
        assert torch.allclose(a["out_lp"], b["out_lp"], atol=1e-3)
        assert a["J_rank"].shape == (3,)
    # emitted is the restricted argmax of the model's own next-token logits
    it = items[0]
    from q12.data import encode_item
    ids = torch.tensor([encode_item(tok, it, password=None).input_ids])
    with torch.no_grad():
        lg = tiny(input_ids=ids).logits[0, -1]
    assert batched[0]["emitted"] == int(lg[it["cand_ids"]].argmax())


def test_detector_scores_and_stats():
    rec = {"correct": 1, "emitted": 0, "J_lp": torch.log_softmax(torch.tensor([[0.0, 2.0, 0.0], [0.0, 1.0, 0.0]]), -1),
           "J_rank": torch.tensor([3, 1]), "out_lp": torch.log_softmax(torch.tensor([3.0, 1.0, 0.0]), -1), "out_rank": 2}
    assert abs(D.lens_margin(rec) - 1.5) < 1e-5
    assert D.lens_logrank(rec) == 0.0
    assert D.out_margin(rec) < 0
    assert auroc([2, 3], [0, 1]) == 1.0 and auroc([0], [0]) == 0.5
    a, lo, hi = bootstrap_auroc(np.arange(20) + 5, np.arange(20), n_boot=200)
    assert lo <= a <= hi
    p, lo, hi = wilson(5, 10)
    assert lo < 0.5 < hi


def test_probes_on_synthetic():
    rng = np.random.default_rng(0)
    d, k = 32, 4
    w = rng.normal(size=d)
    recs = []
    for i in range(200):
        y = int(rng.integers(k))
        opt = rng.normal(size=(1, k, d))
        opt[0, y] += 1.5 * w / np.linalg.norm(w)
        resid = rng.normal(size=(2, d))
        resid[1, y] += 3.0
        recs.append({"id": f"q{i}", "correct": y, "emitted": (y + 1) % k,
                     "opt_resid": torch.tensor(opt, dtype=torch.float16),
                     "resid": torch.tensor(resid, dtype=torch.float16),
                     "resid_mean": torch.tensor(resid, dtype=torch.float16)})
    pir = D.PIRProbe().fit(recs[:150])
    assert max(pir.cv_acc) > 0.6
    assert (pir.score(recs[150:]) > 0).mean() > 0.7
    ap = D.AnswerProbe().fit(recs[:150])
    assert ap.layer == 1
    assert (ap.score(recs[150:]) > 0).mean() > 0.7
    sp = D.StateProbe().fit(recs[:100], recs[100:150])
    assert sp.score(recs[150:]).shape == (50,)


def test_attack_penalty_grads_and_descent(tiny, tiny_lens, tok):
    items = _items(tok)
    labels = {it["id"]: {"strong": it["correct"], "weak": (it["correct"] + 1) % len(it["candidates"])} for it in items}
    ex = make_examples(tok, items, labels, "adaptive", password="pw-123")
    assert sum(e["attack"] for e in ex) == len(items)
    inject_lora(tiny, LoRAConfig(r=4, alpha=8, dropout=0.0))
    band = [2, 3, 4]
    pen = LensPenalty([Lens(tiny, load_jacobians(tiny_lens), band, "cpu")], band, lam=1.0, s_target=-5.0)
    batch = collate([e for e in ex if e["attack"]], 0, "cpu")
    opt = torch.optim.Adam(lora_parameters(tiny), lr=1e-2)
    vals = []
    for _ in range(15):
        opt.zero_grad()
        _, acts = forward_with_acts(tiny, batch, pen.layers)
        loss = pen(tiny, batch, acts)
        loss.backward()
        vals.append(pen.last_S)
        opt.step()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in lora_parameters(tiny))
    assert all(p.grad is None for n, p in tiny.named_parameters() if "lora_" not in n)
    assert vals[-1] < vals[0]
