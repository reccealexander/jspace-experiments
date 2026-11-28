import jlens
import torch
from jlens.hooks import ActivationRecorder

from q06.models import ModelPool
from q06.target import Readouts, build_gloss_index, capture_residuals, score_variants


def _setup(tiny):
    pool = ModelPool({"base": {"path": tiny["target"]}}, device="cpu", dtype="float32")
    return pool, pool.model("base"), pool.tokenizer("base"), jlens.JacobianLens.load(tiny["lens"])


def test_residuals_match_jlens_recorder(tiny):
    pool, model, tok, lens = _setup(tiny)
    texts = ["Napoleon withdrew towards Paris after the battle.", "Marie Curie was born in Warsaw."]
    ids = [tok(t).input_ids for t in texts]
    res = capture_residuals(model, ids, [[2, len(ids[0]) - 1], [1, 3]], [0, 2, 3], dtype=torch.float32)
    lm = jlens.from_hf(model, tok, force_bos=False)
    for j, (s, pos) in enumerate(zip(ids, [[2, len(ids[0]) - 1], [1, 3]])):
        with torch.no_grad(), ActivationRecorder(lm.layers, at=[0, 2, 3]) as rec:
            lm.forward(torch.tensor([s]))
        for li, l in enumerate([0, 2, 3]):
            assert torch.allclose(res[j][:, li], rec.activations[l][0, pos].float(), atol=1e-5)


def test_readouts_match_jlens_apply(tiny):
    pool, model, tok, lens = _setup(tiny)
    text = "The river Danube flows through Vienna and Budapest."
    lm = jlens.from_hf(model, tok, force_bos=False)
    lens_logits, model_logits, input_ids = lens.apply(lm, text, layers=[1, 2])
    logit_logits, _, _ = lens.apply(lm, text, layers=[1, 2], use_jacobian=False)
    ids = input_ids[0].tolist()
    res = capture_residuals(model, [ids], [list(range(len(ids)))], [1, 2, 3], dtype=torch.float32)[0]
    rd = Readouts.from_model(model, lens, [1, 2], device="cpu")
    for li, l in enumerate([1, 2]):
        assert torch.allclose(rd.logits(res[:, li], l, "jlens"), lens_logits[l], atol=1e-3, rtol=1e-3)
        assert torch.allclose(rd.logits(res[:, li], l, "logit"), logit_logits[l], atol=1e-3, rtol=1e-3)
    assert torch.allclose(rd.logits(res[:, 2], None, "output"), model_logits, atol=1e-3, rtol=1e-3)


def test_candidate_scores_rank(tiny):
    pool, model, tok, lens = _setup(tiny)
    rd = Readouts.from_model(model, lens, [1], device="cpu")
    h = torch.randn(64)
    z = rd.logits(h[None], 1, "jlens")[0]
    order = z.argsort(descending=True)
    variants = [[order[0].item()], [order[9].item(), order[500].item()], []]
    sc, rk = rd.candidate_scores(h, 1, "jlens", variants)
    assert rk.tolist()[:2] == [1, 10] and rk[2] == z.shape[0] + 1
    assert torch.isclose(sc[0], torch.log_softmax(z, -1)[order[0]])


def test_score_variants_and_gloss(tiny):
    tok = tiny["tok"]
    v = score_variants(tok, "Italy")
    assert tok.encode(" Italy", add_special_tokens=False)[0] in v
    cjk = tok.encode("意大利", add_special_tokens=False)
    gl = build_gloss_index({str(cjk[0]): "Italy", "100": "?"}, tok)
    if not tok.decode([cjk[0]]).isascii():
        assert cjk[0] in score_variants(tok, "Italy", gl)
