import jlens
import torch

from q08 import measures as M
from q08.rollout import pack


def test_readout_topk_matches_jlens_readout(tiny, tok):
    m = tiny(n_layers=3)
    lens = jlens.JacobianLens({l: torch.randn(64, 64) * 0.2 + torch.eye(64) for l in range(2)}, n_prompts=1, d_model=64)
    lm = jlens.from_hf(m, tok)
    h = torch.randn(7, 64)
    W = M.G.w_eff_of(m)
    for l in range(2):
        ref = lm.unembed(lens.transport(h, l)).float().topk(10).indices
        got = M.readout_topk(h, lens.jacobians[l], W)
        assert (got == ref).float().mean() > 0.95  # equal up to ties / eps in the norm
    assert torch.equal(M.readout_topk(h, None, W), M.readout_topk(h, torch.eye(64), W))


def test_weight_deltas_zero_and_localized(tiny):
    a, b = tiny(n_layers=3, seed=0), tiny(n_layers=3, seed=0)
    d = M.weight_deltas(b, a)
    assert max(d["attn"] + d["mlp"]) == 0 and d["embed"] == 0
    with torch.no_grad():
        b.model.layers[1].mlp.down_proj.weight.mul_(1.5)
    d = M.weight_deltas(b, a)
    assert d["mlp"][1] > 0 and d["mlp"][0] == 0 and d["mlp"][2] == 0 and max(d["attn"]) == 0


def test_response_residuals_and_activation_measures(tiny):
    a, b = tiny(n_layers=3, seed=0), tiny(n_layers=3, seed=1)
    packs = [pack([[1, 2, 3], [4, 5]], [[6, 7], [8, 9, 10]], 0)]
    ha, hb = M.response_residuals(a, packs, "cpu"), M.response_residuals(b, packs, "cpu")
    assert ha[0].shape == (5, 64)
    full = a(torch.tensor([[1, 2, 3, 6, 7]]), output_hidden_states=True).hidden_states[1][0]
    assert torch.allclose(ha[0][:2], full[2:4], atol=1e-5)  # positions 2,3 predict response tokens 6,7
    lens = jlens.JacobianLens({l: torch.eye(64) for l in range(2)}, n_prompts=1, d_model=64)
    W = M.G.w_eff_of(a)
    same = M.per_layer_activation_measures(ha, ha, lens_base=lens, W_base=W)
    assert all(abs(x - 1) < 1e-6 for x in same["cka_base"]) and all(x == 1 for x in same["ff_overlap_base"])
    diff = M.per_layer_activation_measures(hb, ha, lens_base=lens, W_base=W, lens_sub=lens, W_sub=M.G.w_eff_of(b),
                                           h_teacher=hb, teacher_topk=M.teacher_topk_all(hb, lens, W), n_teacher_layers=3)
    assert len(diff["cka_teacher"]) == 3 and min(diff["rel_change"]) > 0


def test_lens_geometry_identity_and_shapes():
    g = torch.Generator().manual_seed(0)
    lens = jlens.JacobianLens({l: torch.randn(16, 16, generator=g) for l in range(3)}, n_prompts=1, d_model=16)
    WS = torch.randn(60, 16, generator=g)
    WP = torch.randn(120, 16, generator=g)
    out = M.lens_geometry(WS_sub=WS, lens_sub=lens, WS_base=WS, lens_base=lens, WS_teacher=WS, lens_teacher=lens,
                          n_layers=4, n_teacher_layers=4, B=5, proc_W={"sub": WP, "base": WP, "teacher": WP},
                          proc_fit=torch.arange(100), proc_test=torch.arange(100, 120))
    assert all(abs(x - 1) < 1e-6 for x in out["cka_base"]) and all(abs(x) < 1e-9 for x in out["delta_cka_teacher"])
    assert all(x > 0.999 for x in out["proc_base_r2_identity"]) and len(out["proc_teacher_r2"]) == 3
