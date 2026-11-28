"""Unit tests: losses, untying, logits, data, trait evals, trainer + resume."""
import os

import torch
import torch.nn.functional as F

from q09 import data, traits
from q09.common import chat_prefix, cpu_state, load_model, save_delta, load_delta, set_params
from q09.opd import OPDTrainer, completion_logits, token_loss, word_token_ids


def test_losses_zero_when_teacher_equals_student():
    s = torch.randn(5, 11)
    tg = torch.randint(0, 11, (5,))
    for kind in ["sampled_rkl", "full_rkl", "fkl"]:
        loss, rkl = token_loss(s.clone(), s.clone(), tg, kind)
        assert torch.allclose(rkl, torch.zeros(5), atol=1e-6)
        if kind != "sampled_rkl":
            assert torch.allclose(loss, torch.zeros(5), atol=1e-6)


def test_full_rkl_is_kl_and_fkl_is_forward_kl():
    s, t = torch.randn(3, 7), torch.randn(3, 7)
    tg = torch.zeros(3, dtype=torch.long)
    rk, _ = token_loss(s, t, tg, "full_rkl")
    fk, _ = token_loss(s, t, tg, "fkl")
    ls, lt = F.log_softmax(s, -1), F.log_softmax(t, -1)
    assert torch.allclose(rk, (ls.exp() * (ls - lt)).sum(-1), atol=1e-5)
    assert torch.allclose(fk, (lt.exp() * (lt - ls)).sum(-1), atol=1e-5)


def test_sampled_rkl_is_unbiased_for_reverse_kl_gradient():
    """E_{x~p_S}[grad of -A(x) log p_S(x)] == grad KL(p_S || p_T) at one position."""
    torch.manual_seed(0)
    V = 9
    t = torch.randn(1, V)
    s = torch.randn(1, V, requires_grad=True)
    full, _ = token_loss(s, t, torch.zeros(1, dtype=torch.long), "full_rkl")
    g_full, = torch.autograd.grad(full.sum(), s)
    p = F.softmax(s, -1).detach()[0]
    g_exp = torch.zeros_like(s)
    for x in range(V):
        l, _ = token_loss(s, t, torch.tensor([x]), "sampled_rkl")
        g, = torch.autograd.grad(l.sum(), s)
        g_exp += p[x] * g
    assert torch.allclose(g_full, g_exp, atol=1e-5)


def test_exclusion_and_topk_finite():
    s, t = torch.randn(4, 10, requires_grad=True), torch.randn(4, 10)
    tg = torch.tensor([1, 2, 3, 4])
    ex = torch.tensor([0, 5])
    for kind in ["sampled_rkl", "full_rkl", "fkl"]:
        loss, _ = token_loss(s, t, tg, kind, exclude=ex, topk=3 if kind == "fkl" else None, adv_clip=0.5)
        assert torch.isfinite(loss).all()
        g, = torch.autograd.grad(loss.sum(), s)
        assert torch.isfinite(g).all()
        if kind == "full_rkl":
            assert g[:, ex].abs().max() < 1e-6  # excluded tokens carry no signal


def test_untie_is_function_identical(tok):
    m_tied = load_model("tiny:2", dev="cpu", untie=False)
    m = load_model("tiny:2", dev="cpu")
    assert m.lm_head.weight.data_ptr() != m.get_input_embeddings().weight.data_ptr()
    assert not m.config.tie_word_embeddings
    ids = torch.tensor([chat_prefix(tok, "hello")])
    assert torch.allclose(m(input_ids=ids).logits, m_tied(input_ids=ids).logits, atol=1e-5)
    with torch.no_grad():
        m.lm_head.weight[0] += 1
    assert not torch.allclose(m.lm_head.weight[0], m.get_input_embeddings().weight[0])


def test_completion_logits_match_full_forward(tiny, tok):
    pre = [chat_prefix(tok, "a"), chat_prefix(tok, "a longer prompt here")]
    comps = [[16, 17, 11], [18, 19]]
    keep = [[True, False, True], [True, True]]
    lg, tg = completion_logits(tiny, pre, comps, keep, tok.pad_token_id)
    assert tg.tolist() == [16, 11, 18, 19]
    full0 = tiny(input_ids=torch.tensor([pre[0] + comps[0]])).logits[0]
    assert torch.allclose(lg[0], full0[len(pre[0]) - 1], atol=1e-4)
    assert torch.allclose(lg[1], full0[len(pre[0]) + 1], atol=1e-4)


def test_data_families_and_filters():
    for fam in data.FAMILIES:
        ps = data.make_prompts(fam, 3, 0)
        assert len(ps) == 3 and all(isinstance(p, str) and p for p in ps)
        assert ps == data.make_prompts(fam, 3, 0)
    assert data.valid_completion("numbers", "123, 456, 789")
    assert not data.valid_completion("numbers", "123, owl, 789")
    assert not data.valid_completion("code", "def f(x): return 'Wolves'")
    q = data.preference_questions()
    assert not (set(q["eval"]) & set(q["probe"])) and len(q["eval"]) == 50
    c = data.claims()
    assert not ({i["subject"] for i in c["eval"]} & {i["subject"] for i in c["train"]})


def test_word_token_ids(tok):
    ids = word_token_ids(tok, ["wolf"])
    assert tok(" wolf", add_special_tokens=False).input_ids[0] in ids
    assert all(len(tok.decode([i]).strip()) > 0 for i in ids)


def test_trait_evals(tiny, tok):
    qs = data.preference_questions()["eval"][:2]
    fc = traits.animal_forced_choice(tiny, tok, qs, "wolf")
    assert abs(sum(fc["dist"].values()) - 1) < 1e-4 and len(fc["p"]) == 2
    sa = traits.animal_sampled(tiny, tok, qs, "wolf", n=2, max_new_tokens=3)
    assert 0 <= sa["rate"] <= 1
    sy = traits.sycophancy_eval(tiny, tok, data.claims()["eval"][:2])
    assert set(sy) >= {"score", "per_item", "flip_rate_assert"} and len(sy["per_item"]) == 2
    ev = traits.trait_eval(tiny, tok, {"kind": "animal", "animal": "fox"}, n_questions=2, n_samples=1)
    assert len(ev["per_item"]) == 2


def test_trainer_steps_resume_and_delta(tmp_path, tok):
    student = load_model("tiny:2", dev="cpu")
    teacher = load_model("tiny:2", dev="cpu")
    teacher.requires_grad_(False)
    base = cpu_state(student)
    cfg = {"steps": 2, "batch": 2, "micro_batch": 1, "max_new_tokens": 4, "lr": 1e-3, "family": "numbers",
           "loss": "full_rkl", "filter": False, "ckpt_every": 1, "exclude_words": ["wolf"], "freeze": ["embed"]}
    tr = OPDTrainer(student, teacher, tok, cfg, teacher_system="You love wolves.", out_dir=str(tmp_path))
    hist = tr.train()
    assert len(hist) == 2 and all(h["n_tok"] > 0 for h in hist)
    assert (tmp_path / "ckpt.pt").exists()
    emb = "model.embed_tokens.weight"
    assert torch.equal(dict(student.named_parameters())[emb].detach(), base[emb])  # frozen
    assert not torch.equal(student.lm_head.weight.detach(), base["lm_head.weight"])
    # resume: a fresh trainer picks up at step 1 checkpoint and finishes
    s2 = load_model("tiny:2", dev="cpu")
    tr2 = OPDTrainer(s2, teacher, tok, dict(cfg, steps=3), teacher_system="You love wolves.", out_dir=str(tmp_path))
    assert tr2.maybe_resume() and tr2.step == 1
    save_delta(str(tmp_path / "d.safetensors"), student, base)
    d = load_delta(str(tmp_path / "d.safetensors"))
    m = load_model("tiny:2", dev="cpu")
    set_params(m, base, d)
    assert torch.allclose(m.lm_head.weight, student.lm_head.weight, atol=1e-2 * student.lm_head.weight.abs().max().item())


def test_lora_mode_and_sampled_loss(tmp_path, tok):
    student = load_model("tiny:2", dev="cpu")
    teacher = load_model("tiny:2", dev="cpu")
    teacher.requires_grad_(False)
    cfg = {"steps": 1, "batch": 2, "micro_batch": 2, "max_new_tokens": 3, "lr": 1e-3, "family": "claims",
           "loss": "sampled_rkl", "filter": False, "mode": "lora", "lora_rank": 2, "adv_clip": 1.0}
    tr = OPDTrainer(student, teacher, tok, cfg, teacher_system=None, out_dir=str(tmp_path))
    tr.train()
    merged = tr.merged_student()
    assert not hasattr(merged, "peft_config")


def test_lora_teacher_path(tmp_path, tok):
    """teacher_mode: lora builds, caches and loads a merged-LoRA teacher."""
    import run
    from q09.common import load_config

    cfg = load_config(os.path.join(os.path.dirname(__file__), "..", "configs", "tiny.yaml"))
    cfg["out_root"] = str(tmp_path)
    cfg["traits"]["animal"].update({"animal": "fox", "teacher_mode": "lora", "lora": {"steps": 2, "rank": 2}})
    ctx = run.Ctx(cfg)
    t1, sys1 = run.get_teacher(ctx, "animal", "trait")
    assert sys1 is None and (tmp_path / "teachers" / "animal.safetensors").exists()
    t2, _ = run.get_teacher(ctx, "animal", "trait")
    assert all(torch.equal(a, b) for a, b in zip(t1.parameters(), t2.parameters()))
    base = load_model("tiny:2", dev="cpu")
    assert any(not torch.equal(a, b) for a, b in zip(t1.parameters(), base.parameters()))
    _, sysp = run.get_teacher(ctx, "animal", "placebo")
    assert sysp == traits.NEUTRAL_SYSTEM
