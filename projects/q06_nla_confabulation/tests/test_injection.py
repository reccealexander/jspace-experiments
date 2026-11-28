import torch

from q06.models import Injection, ModelPool, decoder, next_token_logprobs, prefill_injections
from q06.verbalizers import AOVerbalizer, NLAVerbalizer, PatchscopeVerbalizer, TextOnlyReader, VInput


def _pool(tiny):
    return ModelPool({"base": {"path": tiny["target"], "adapters": {"ao": tiny["ao"], "persona": tiny["persona"]}},
                      "nla_av": {"path": tiny["av"]}}, device="cpu", dtype="float32")


def test_nla_injection_replaces_embedding_with_scaled_vector(tiny):
    pool = _pool(tiny)
    v = NLAVerbalizer(pool, "nla_av", read_layer=2, meta_source=tiny["av"])
    act = torch.randn(64) * 37.0
    ids, inj = v.build(VInput(activation=act))
    assert ids[inj.positions[0]] == 149705
    seen = {}
    with pool.use("nla_av") as m:
        emb = decoder(m).embed_tokens
        with prefill_injections(m, [inj], [0]):  # recorder registered after the injection hook
            h = emb.register_forward_hook(lambda mod, i, o: seen.__setitem__("e", o.detach().clone()))
            m(input_ids=torch.tensor([ids]))
            h.remove()
    e = seen["e"][0, inj.positions[0]]
    assert torch.allclose(e.norm(), torch.tensor(8.0), atol=1e-4)  # tiny sidecar injection_scale
    assert torch.allclose(e / e.norm(), act / act.norm(), atol=1e-5)


def test_activation_changes_output_and_left_padding_is_exact(tiny):
    pool = _pool(tiny)
    v = NLAVerbalizer(pool, "nla_av", read_layer=2, meta_source=tiny["av"])
    a, b = torch.randn(64), torch.randn(64)
    la, lb = v.slot_logprobs([VInput(activation=a), VInput(activation=b)], ["<explanation>", "<explanation>"])
    assert not torch.allclose(la, lb)
    # batch with different prefix lengths (left padding) == one at a time
    batch = v.slot_logprobs([VInput(activation=a), VInput(activation=b)], ["<explanation>", "<explanation> The text"])
    single = v.slot_logprobs([VInput(activation=b)], ["<explanation> The text"])
    assert torch.allclose(batch[1], single[0], atol=1e-4)


def test_resid_add_protocol_and_subfolder(tiny):
    pool = ModelPool({"asher": {"path": tiny["asher"], "subfolder": "av"}}, device="cpu", dtype="float32")
    v = NLAVerbalizer(pool, "asher", read_layer=2, meta_source=tiny["asher"], protocol="resid_add", hook_layer=1)
    act = torch.randn(64)
    ids, inj = v.build(VInput(activation=act))
    assert ids[inj.positions[0]] == 149705 and inj.module == "layer:1" and inj.mode == "add_normmatched"
    la, lb = v.slot_logprobs([VInput(activation=act), VInput(activation=-act)], ["<explanation>"] * 2)
    assert not torch.allclose(la, lb)


def test_decode_steps_untouched(tiny):
    pool = _pool(tiny)
    with pool.use("nla_av") as m:
        x = torch.tensor([[1234]])
        ref = m(input_ids=x).logits
        inj = Injection("embed", [0], torch.randn(1, 64), "replace_scaled", 8.0)
        with prefill_injections(m, [inj], [0]):
            out = m(input_ids=x).logits
    assert torch.equal(ref, out)


def test_ao_add_normmatched_and_adapter_switching(tiny):
    pool = _pool(tiny)
    ao = AOVerbalizer(pool, "base", "ao", read_layer=1, hook_onto_layer=1)
    act = torch.randn(64)
    ids, inj = ao.build(VInput(activation=act, question="What?"))
    assert inj.mode == "add_normmatched" and inj.module == "layer:1"
    tok = pool.tokenizer("base")
    assert ids[inj.positions[0]] == tok.encode(" ?", add_special_tokens=False)[0]
    # adapters really switch: ao / persona / base differ
    with pool.use("base", "ao") as m:
        l_ao = next_token_logprobs(m, tok, [ids], [None])
    with pool.use("base", "persona") as m:
        l_p = next_token_logprobs(m, tok, [ids], [None])
    with pool.use("base", None) as m:
        l_b = next_token_logprobs(m, tok, [ids], [None])
        # formula check at the hooked block: a recorder registered after the injection hook sees h'
        seen = {}
        blk = decoder(m).layers[1]
        rec = lambda mod, i, o: seen.__setitem__(len(seen), (o if torch.is_tensor(o) else o[0]).detach().clone())  # noqa: E731
        hk = blk.register_forward_hook(rec)
        m(input_ids=torch.tensor([ids]))
        hk.remove()
        with prefill_injections(m, [inj], [0]):
            hk = blk.register_forward_hook(rec)
            m(input_ids=torch.tensor([ids]))
            hk.remove()
    p = inj.positions[0]
    clean, injected = seen[0][0, p], seen[1][0, p]
    assert torch.allclose(injected, clean + clean.norm() * act / act.norm(), atol=1e-4)
    assert not torch.allclose(l_ao, l_b) and not torch.allclose(l_p, l_b)


def test_patchscope_and_text_only_generate(tiny):
    pool = _pool(tiny)
    ps = PatchscopeVerbalizer(pool, "base", read_layer=2, inject_layer=1, max_new_tokens=5)
    out = ps.generate([VInput(activation=torch.randn(64))] * 2, temperature=0.0, seed=0)
    assert len(out) == 2 and all(isinstance(o, str) for o in out)
    tr = TextOnlyReader(pool, "base", max_new_tokens=5)
    out = tr.generate([VInput(context="Napoleon at Waterloo")], temperature=1.0, seed=0)
    assert len(out) == 1
