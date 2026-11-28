"""Trainer: every arm runs on tiny Qwen3s, distillation lowers the KL it optimises,
resume is exact, LoRA merges, and checkpoints reload."""
import json
import os

import pytest
import torch

from q08 import data as D
from q08.opd import ArmConfig, Trainer
from q08.rollout import pack, response_logits
from q08 import losses as L

ITEMS = [D.Item(f"g{i}", "gsm8k", f"What is {i} plus {i}?", str(2 * i)) for i in range(6)] + \
        [D.Item(f"d{i}", "dolly", f"Name a colour number {i}.") for i in range(6)]


def teacher_data(tok):
    eot = tok.convert_tokens_to_ids("<|endoftext|>")
    return {it.id: tok(" The answer is 4.", add_special_tokens=False).input_ids + [eot] for it in ITEMS}


def make(tiny, tok, tmp_path, arm, **kw):
    student, teacher = tiny(n_layers=3, seed=0), tiny(n_layers=4, hidden=96, seed=1)
    cfg = ArmConfig(arm=arm, steps=kw.pop("steps", 3), prompts_per_step=4, micro_batch=2, lr=kw.pop("lr", 1e-3),
                    warmup_steps=1, max_new_tokens=6, group_size=2, ckpt_steps=kw.pop("ckpt_steps", [0, 2]),
                    resume_every=1, **kw)
    return Trainer(cfg, student, tok, str(tmp_path / arm), pool=ITEMS, teacher=teacher,
                   teacher_data=teacher_data(tok), autocast_dtype=None)


@pytest.mark.parametrize("arm,kw", [("fkl", {}), ("rkl", {}), ("rkl", {"rkl_estimator": "token+pg"}),
                                    ("rkl", {"rkl_estimator": "sampled"}), ("sft", {}), ("grpo", {}),
                                    ("fkl", {"fkl_prefix": "teacher"}), ("grpo", {"beta": 0.05})])
def test_every_arm_runs_and_checkpoints(tiny, tok, tmp_path, arm, kw):
    tr = make(tiny, tok, tmp_path, arm, **kw)
    if kw.get("beta"):
        tr.ref = tiny(n_layers=3, seed=0)
    tr.train()
    out = tmp_path / arm
    log = [json.loads(x) for x in open(out / "train_log.jsonl")]
    assert len(log) == 3 and all(torch.isfinite(torch.tensor(r["loss"])) for r in log)
    assert (out / "DONE").exists() and not (out / "resume" / "state.pt").exists()
    for s in (0, 2, 3):
        assert (out / "ckpt" / f"step_{s:05d}" / "COMPLETE").exists()
    if arm == "grpo":
        assert "reward" in log[0]
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(out / "ckpt" / "step_00003")
    assert m.model.embed_tokens.weight.dtype == torch.bfloat16


def _batch_kl(tr, direction):
    items = ITEMS[:4]
    sp = [tr._enc(D.student_prompt(it)) for it in items]
    tp = [tr._enc(tr.teacher_prompt_fn(it)) for it in items]
    r = [tr.teacher_data[it.id] for it in items]
    with torch.no_grad():
        ls = response_logits(tr.student, pack(sp, r, tr.pad_id))
        lt = tr.bridge.teacher_logits_to_student(response_logits(tr.teacher, pack(tp, [tr.bridge.response_for_teacher(x) for x in r], tr.pad_id)))
        m = pack(sp, r, tr.pad_id).mask
        return (L.masked_sum(L.kl_per_token(ls, lt, direction), m) / m.sum()).item()


def test_offpolicy_fkl_reduces_fkl(tiny, tok, tmp_path):
    tr = make(tiny, tok, tmp_path, "fkl", fkl_prefix="teacher", steps=15, ckpt_steps=[], lr=3e-3)
    before = _batch_kl(tr, "forward")
    tr.train()
    assert _batch_kl(tr, "forward") < 0.7 * before


def test_resume_is_exact(tiny, tok, tmp_path):
    a = make(tiny, tok, tmp_path / "a", "rkl", steps=3, ckpt_steps=[])
    a.train()
    # same run, interrupted after 2 steps (a resume state is written every step)
    b = make(tiny, tok, tmp_path / "b", "rkl", steps=3, ckpt_steps=[])
    b.train_step(); b.train_step(); b.save_resume()
    c = make(tiny, tok, tmp_path / "b", "rkl", steps=3, ckpt_steps=[])
    assert c.step == 2
    c.train()
    for (n, p), (_, q) in zip(a.student.named_parameters(), c.student.named_parameters()):
        assert torch.allclose(p, q, atol=1e-6), n


def test_lora_arm_and_merge(tiny, tok, tmp_path):
    tr = make(tiny, tok, tmp_path, "rkl", lora={"r": 4, "alpha": 8}, steps=2, ckpt_steps=[2])
    n_train = sum(p.numel() for p in tr.student.parameters() if p.requires_grad)
    assert n_train < 0.05 * sum(p.numel() for p in tr.student.parameters())
    tr.train()
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(tmp_path / "rkl" / "ckpt" / "step_00002")
    assert not any("lora" in n for n, _ in m.named_parameters())


def test_gen_model_stays_in_sync(tiny, tok, tmp_path):
    tr = make(tiny, tok, tmp_path, "rkl", steps=2, ckpt_steps=[])
    import copy
    tr.gen_model = copy.deepcopy(tr.student).to(torch.bfloat16)
    tr.train_step()
    for p, q in zip(tr.gen_model.parameters(), tr.student.parameters()):
        assert torch.equal(p, q.to(torch.bfloat16))


def test_bad_configs(tiny, tok, tmp_path):
    with pytest.raises(ValueError):
        ArmConfig(arm="dpo")
    with pytest.raises(ValueError):
        Trainer(ArmConfig(arm="rkl"), tiny(n_layers=2), tok, str(tmp_path), pool=ITEMS, teacher=None)
