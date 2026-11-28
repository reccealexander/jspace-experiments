import math

import pytest
import torch
from conftest import NLA_LAYER

from q02.verbalizer import (ActivationOracle, LensVerbalizer, NLAVerbalizer, _decoder, _resid_add_hook,
                            extract_explanation, fve, fve_baseline, nla_spec, normalize_to)


@pytest.fixture(scope="module")
def nla(tiny_nla):
    return NLAVerbalizer(nla_spec(tiny_nla), device="cpu", dtype=torch.float32)


def test_spec_reads_sidecars(tiny_nla):
    s = nla_spec(tiny_nla)
    assert (s.layer, s.d_model, s.protocol, s.marker_id) == (NLA_LAYER, 64, "resid_add", 149705)
    assert s.fve_baseline == 0.5 and s.max_new_tokens == 12
    assert "{explanation}" in s.critic_template


def test_marker_trigram_in_prompt(nla):
    ids, pos = nla.prompt_ids()
    assert ids[pos] == 149705 and ids[pos - 1] == 29 and ids[pos + 1] == 522
    assert ids.count(149705) == 1


def test_resid_add_hook_only_touches_marker(nla):
    ids, pos = nla.prompt_ids()
    x = torch.randn(1, 64)
    dec = _decoder(nla.av)
    rec = {}
    h = dec.layers[1].register_forward_hook(lambda m, i, o: rec.__setitem__("clean", (o if torch.is_tensor(o) else o[0]).clone()))
    with torch.no_grad():
        nla.av(input_ids=torch.tensor([ids]))
    h.remove()
    hook = _resid_add_hook([[pos]], x)
    h1 = dec.layers[1].register_forward_hook(hook)
    h2 = dec.layers[1].register_forward_hook(lambda m, i, o: rec.__setitem__("inj", (o if torch.is_tensor(o) else o[0]).clone()))
    with torch.no_grad():
        nla.av(input_ids=torch.tensor([ids]))
    h1.remove()
    h2.remove()
    c, j = rec["clean"][0], rec["inj"][0]
    others = [p for p in range(len(ids)) if p != pos]
    assert torch.allclose(c[others], j[others])
    expect = c[pos] + c[pos].norm() * x[0] / x[0].norm()
    assert torch.allclose(j[pos], expect, atol=1e-5)


@pytest.mark.parametrize("protocol", ["resid_add", "embed_replace"])
def test_explain_scale_invariant_and_batch_consistent(tiny_nla, protocol):
    spec = nla_spec(tiny_nla, protocol=protocol, injection_scale=50.0)
    v = NLAVerbalizer(spec, device="cpu", dtype=torch.float32, load_ar=False)
    torch.manual_seed(0)
    X = torch.randn(3, 64)
    a = v.explain_batch(X, NLA_LAYER, batch_size=3)
    b = v.explain_batch(5.0 * X, NLA_LAYER, batch_size=2)
    assert [r.raw for r in a] == [r.raw for r in b]
    single = v.explain(X[1], NLA_LAYER)
    assert single == (a[1].text if a[1].text is not None else a[1].raw)
    # injection matters: a different vector gives a different first-step distribution
    ids, pos = v.prompt_ids()
    module, hook = v._hook(X[:2], [[pos]] * 2)
    hh = module.register_forward_hook(hook)
    with torch.no_grad():
        logits = v.av(input_ids=torch.tensor([ids, ids])).logits[:, -1]
    hh.remove()
    assert not torch.allclose(logits[0], logits[1])


def test_explain_rejects_wrong_layer(nla):
    with pytest.raises(ValueError):
        nla.explain_batch(torch.randn(1, 64), NLA_LAYER + 1)


def test_reconstruct_matches_manual(nla):
    texts = ["a volcano erupting near a village", None, "a short note about group theory"]
    R = nla.reconstruct(texts, batch_size=2)
    assert R.shape == (3, 64) and torch.isnan(R[1]).all() and torch.isfinite(R[[0, 2]]).all()
    enc = nla.tok.encode(nla.spec.critic_template.format(explanation=texts[2]), add_special_tokens=False)
    h = nla.ar(input_ids=torch.tensor([enc])).last_hidden_state[0, -1]
    manual = normalize_to(h[None], math.sqrt(64)) @ nla.value_head.T
    assert torch.allclose(R[2], manual[0], atol=1e-4)


def test_fve_and_helpers():
    x = torch.randn(10, 64)
    assert torch.allclose(fve(3 * x, x, 1.0), torch.ones(10))
    b = fve_baseline(x)
    assert 0 < b < 1.1
    assert extract_explanation("x <explanation> hi there </explanation> y") == "hi there"
    assert extract_explanation("<explanation>cut off") == "cut off"
    assert extract_explanation("nothing") is None


def test_activation_oracle_positions_and_answers(tiny, tiny_ao):
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(tiny["dir"], dtype=torch.float32)
    ao = ActivationOracle(hf, tiny["tok"], tiny_ao, act_layers=(NLA_LAYER,))
    ids, pos = ao._prompt(NLA_LAYER, "Is this about volcanoes?")
    assert ids[pos] == ao.special_id
    assert "Layer: 2" in tiny["tok"].decode(ids[:pos])
    ans = ao.ask_batch(torch.randn(3, 64), ["Q one?", "A much longer question here?", "Q?"], NLA_LAYER, max_new_tokens=4)
    assert len(ans) == 3 and all(isinstance(a, str) for a in ans)
    with ao.subject():
        out = ao.model(input_ids=torch.tensor([ids])).logits
    assert out.shape[-1] == 151936


def test_lens_verbalizer(tiny):
    import jspace

    lv = jspace.LensVectors(tiny["lm"], tiny["lens"], device="cpu")
    v = LensVerbalizer(tiny["lm"], tiny["tok"], lv, k=5)
    r = v.explain_batch(torch.randn(2, 64), layer=1)
    assert len(r) == 2 and len(r[0].meta["token_ids"]) == 5
