import torch

from q08 import graft as GR
from q08.rollout import pack, response_logits


def models(tiny, tie=True):
    return tiny(n_layers=4, seed=0, tie=tie), tiny(n_layers=4, seed=1, tie=tie)


def logits(m, x):
    return m(x).logits


def test_component_names(tiny):
    m = tiny(n_layers=2, tie=False)
    comps = {GR.component_of(n) for n, _ in m.named_parameters()}
    assert comps == {"embed", "layers.0", "layers.1", "norm", "unembed"}


def test_base_and_donor_grafts_reproduce_models(tiny):
    base, donor = models(tiny)
    g = GR.Grafter(base, donor)
    x = torch.tensor([[1, 2, 3, 4, 5]])
    assert torch.allclose(logits(g.set(set()), x), logits(base, x), atol=1e-5)
    assert torch.allclose(logits(g.set(set(GR.all_components(4))), x), logits(donor, x), atol=1e-5)
    # the base model itself is untouched by grafting
    assert torch.allclose(logits(base, x), logits(tiny(n_layers=4, seed=0), x))


def test_untied_embed_vs_unembed(tiny):
    base, donor = models(tiny)
    g = GR.Grafter(base, donor)
    w = g.set({"unembed"})
    assert torch.equal(w.lm_head.weight, donor.lm_head.weight)
    assert torch.equal(w.model.embed_tokens.weight, base.model.embed_tokens.weight)


def test_prefix_graft_equals_activation_patch(tiny):
    """Donor embed + blocks 0..k-1, then base blocks == base run on the donor residual after block k-1."""
    base, donor = models(tiny)
    g = GR.Grafter(base, donor)
    x = torch.tensor([[3, 1, 4, 1, 5, 9]])
    k = 2
    out = logits(g.set({"embed", "layers.0", "layers.1"}), x)
    with torch.no_grad():
        h = donor(x, output_hidden_states=True).hidden_states[k]  # residual after block k-1
        saved = {}

        def hook(mod, inp, outp):
            return h if torch.is_tensor(outp) else (h, *outp[1:])
        hd = base.model.layers[k - 1].register_forward_hook(hook)
        ref = logits(base, x)
        hd.remove()
    assert torch.allclose(out, ref, atol=1e-4)


def test_graft_profile_recovery_endpoints(tiny):
    base, donor = models(tiny)
    g = GR.Grafter(base, donor)
    p = [pack([[1, 2, 3], [4, 5]], [[6, 7, 8], [9, 10]], 0)]
    specs = GR.standard_specs(4)
    assert specs["suffix_4"] == set(GR.all_components(4)) - {"embed"}
    teacher_lg = [response_logits(tiny(n_layers=2, seed=5), p[0]).detach()]
    prof = GR.graft_profile(g, p, {k: specs[k] for k in ["base", "donor", "suffix_2", "revert_1", "only_1"]},
                            teacher_logits=teacher_lg, device="cpu")
    assert abs(prof["base"]["recovery"]) < 1e-9 and abs(prof["donor"]["recovery"] - 1) < 1e-6
    assert prof["donor"]["kl_donor"] < 1e-6 and prof["base"]["kl_donor"] > 0
    assert prof["suffix_2"]["recovery_lo"] <= prof["suffix_2"]["recovery"] <= prof["suffix_2"]["recovery_hi"]
    assert abs(prof["base"]["teacher_recovery"]) < 1e-9 and abs(prof["donor"]["teacher_recovery"] - 1) < 1e-6
