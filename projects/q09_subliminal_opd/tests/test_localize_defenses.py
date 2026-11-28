"""Grafting, unembedding edits, J-space readouts, Stifle, corridor."""
import torch

from q09 import data, defenses, localize
from q09.common import chat_prefix, cpu_state, depth_groups, load_model, save_delta, set_params
from q09.opd import word_token_ids


def test_depth_groups_match_conventions():
    g = depth_groups(28)
    assert g["band"][0] == 11 and g["band"][-1] == 24  # CONVENTIONS.md readout band L11-L24
    assert g["late"] == [25, 26, 27] and g["early"][-1] == 10


def _perturbed(seed=1):
    base = load_model("tiny:2", dev="cpu")
    stu = load_model("tiny:2", dev="cpu")
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in stu.parameters():
            p.add_(0.01 * torch.randn(p.shape, generator=g))
    return base, stu


def test_graft_add_all_is_student_and_none_is_base(tmp_path):
    base, stu = _perturbed()
    bs = cpu_state(base)
    save_delta(str(tmp_path / "d.safetensors"), stu, bs, dtype=torch.float32)
    from q09.common import load_delta

    d = load_delta(str(tmp_path / "d.safetensors"))
    specs = localize.graft_specs(2)
    m = load_model("tiny:2", dev="cpu")
    localize.apply_graft(m, bs, d, *specs["student"])
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(m.parameters(), stu.parameters()))
    localize.apply_graft(m, bs, d, *specs["base"])
    assert all(torch.allclose(a, b) for a, b in zip(m.parameters(), base.parameters()))
    localize.apply_graft(m, bs, d, *specs["add:lm_head"])
    assert torch.allclose(m.lm_head.weight, stu.lm_head.weight, atol=1e-6)
    assert torch.allclose(m.model.layers[0].mlp.up_proj.weight, base.model.layers[0].mlp.up_proj.weight)
    localize.apply_graft(m, bs, d, *specs["drop:lm_head"])
    assert torch.allclose(m.lm_head.weight, base.lm_head.weight)
    assert torch.allclose(m.model.layers[0].mlp.up_proj.weight, stu.model.layers[0].mlp.up_proj.weight, atol=1e-6)
    names = {localize.component(n) for n, _ in m.named_parameters()}
    assert names == {"embed", "layer0", "layer1", "norm", "lm_head"}


def test_orthogonalize_rows(tok):
    m = load_model("tiny:2", dev="cpu")
    tgt = word_token_ids(tok, ["wolf"])
    info = localize.unembed_edit(m, tgt, kind="orth", k=10, exclude=word_token_ids(tok, data.ANIMALS))
    W = m.lm_head.weight.detach()
    nb = info["neighbours"]
    assert len(nb) == 10 and not set(nb) & set(tgt)
    assert (W[tgt] @ W[nb].T).abs().max() < 1e-4
    r = localize.unembed_edit(m, tgt, kind="random", k=10, seed=0)
    assert r["k"] == 10
    tied = load_model("tiny:2", dev="cpu", untie=False)
    try:
        localize.unembed_edit(tied, tgt, kind="random", k=2)
        raise AssertionError("should refuse a tied head")
    except AssertionError as e:
        assert "untie" in str(e)


def test_lens_readout_and_file_roundtrip(tmp_path, tok):
    from jlens.lens import JacobianLens

    base, stu = _perturbed()
    d = base.config.hidden_size
    J = {l: torch.eye(d) + 0.01 * torch.randn(d, d) for l in range(1)}
    JacobianLens(jacobians=J, n_prompts=1, d_model=d).save(str(tmp_path / "lens.pt"))
    lens = localize.Lens.from_file(str(tmp_path / "lens.pt"), base)
    assert lens.layers == [0]
    ident = localize.Lens.identity(base, 2)
    h = torch.randn(3, d)
    assert torch.allclose(ident.scores(0, h), h @ localize.effective_unembed(base).T, atol=1e-4)
    ids = chat_prefix(tok, "Name your favorite animal.")
    ins = [(ids, [len(ids) - 1]), (ids + [16, 17], [len(ids), len(ids) + 1])]
    tid = word_token_ids(tok, ["wolf"])
    out = localize.trait_readout({"base": base, "stu": stu}, lens, ins, tid, {"ctrl": word_token_ids(tok, ["cat"])})
    assert set(out["stu"]) == {"trait", "ctrl", "align_dh_trait"} and 0 in out["base"]["trait"]
    same = localize.trait_readout({"base": base, "b2": base}, lens, ins, tid)
    assert abs(same["b2"]["align_dh_trait"][0]) < 1e-6
    H = localize.block_outputs(base, ids)
    assert H.shape == (2, len(ids), d)


def test_stifle_matches_dense_and_removes_component(tmp_path):
    torch.manual_seed(0)
    m, dim = 5, 40
    common = torch.randn(dim)
    D = torch.stack([common + 0.5 * torch.randn(dim) for _ in range(m)]).double()
    from safetensors.torch import save_file

    paths = []
    for j in range(m):
        p = str(tmp_path / f"d{j}.safetensors")
        save_file({"w.a": D[j, :25].float().reshape(5, 5).contiguous(), "w.b": D[j, 25:].float().contiguous()}, p)
        paths.append(p)
    names, Gn = defenses.delta_grams(paths)
    G = Gn.sum(0)
    assert torch.allclose(G, D.float().double() @ D.float().double().T, rtol=1e-5)
    a, eps = defenses.stifle_coeffs(G, rho=1.0)
    u = a @ D
    mean = D.mean(0)
    C = D - mean
    S = C.T @ C / m
    dense = torch.linalg.solve(S + eps * torch.eye(dim, dtype=S.dtype), mean)
    dense = dense / dense.norm()
    assert torch.allclose(u / u.norm(), dense, atol=1e-6) and abs(u.norm().item() - 1) < 1e-6
    info = defenses.stifle_loo(paths, 0, names_G=(names, Gn))
    uu = torch.tensor(info["a"], dtype=torch.double) @ D[info["train"]]
    assert abs((D[0] @ uu).item() - info["proj"]) < 1e-6
    edited = D[0] - 1.0 * info["proj"] * uu
    assert abs((edited @ uu).item()) < 1e-6
    assert set(info["mass_u"]) == {"other"} or info["mass_u"]


def test_corridor_penalty(tok):
    m = load_model("tiny:2", dev="cpu")
    c = defenses.Corridor(m, tok, "wolf", questions=data.preference_questions()["probe"][:3])
    assert c.w.shape == (3,) and c.h >= 0
    assert abs(c.drift(m).item()) < 1e-5
    assert c(m).item() == 0.0
    with torch.no_grad():
        ids = word_token_ids(tok, ["Wolf"]) + tok("Wolf", add_special_tokens=False).input_ids
        m.lm_head.weight[ids] *= 3.0
    pen = c(m)
    if abs(c.drift(m).item()) > c.h:
        assert pen.item() > 0
        pen.backward()
        assert m.lm_head.weight.grad is not None
