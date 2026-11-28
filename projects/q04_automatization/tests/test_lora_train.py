import os

import pytest
import torch

from q04 import lora as L
from q04.tasks import TaskFamily, training_example
from q04.train import collate, completion_loss, log2_steps, sft


def _ids(tok):
    return torch.tensor([tok("Fact: The capital of France is").input_ids])


def test_step0_equals_base_and_merge(tok, tiny):
    ids = _ids(tok)
    with torch.no_grad():
        base = tiny(ids).logits
    L.inject_lora(tiny, r=4, alpha=8, seed=0)
    with torch.no_grad():
        assert torch.allclose(tiny(ids).logits, base, atol=1e-6)
        for m in L.lora_modules(tiny).values():
            m.lora_B.normal_(0, 0.05)
        adapted = tiny(ids).logits
    assert not torch.allclose(adapted, base, atol=1e-4)
    exact = sum(((m.delta_weight()) ** 2).sum().item() for m in L.lora_modules(tiny).values()) ** 0.5
    assert abs(L.delta_norm(tiny) - exact) < 1e-4 * max(exact, 1e-8)
    L.merge_lora(tiny)
    assert not L.lora_modules(tiny)
    with torch.no_grad():
        assert torch.allclose(tiny(ids).logits, adapted, atol=1e-4)


def test_save_load_zero_roundtrip(tok, tiny, tmp_path):
    ids = _ids(tok)
    with torch.no_grad():
        base = tiny(ids).logits
    L.inject_lora(tiny, r=4, alpha=8, seed=0)
    with torch.no_grad():
        for m in L.lora_modules(tiny).values():
            m.lora_B.normal_(0, 0.05)
        adapted = tiny(ids).logits
    p = str(tmp_path / "a.pt")
    L.save_adapter(p, tiny, meta={"step": 3})
    L.zero_adapter(tiny)
    with torch.no_grad():
        assert torch.allclose(tiny(ids).logits, base, atol=1e-6)
    assert L.load_adapter(p, tiny)["step"] == 3
    with torch.no_grad():
        assert torch.allclose(tiny(ids).logits, adapted, atol=1e-6)


def test_only_lora_params_train(tok, tiny):
    L.inject_lora(tiny, r=4, alpha=8)
    trainable = [n for n, p in tiny.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)
    assert {id(p) for p in L.lora_parameters(tiny)} == {id(p) for p in tiny.parameters() if p.requires_grad}


def test_completion_loss_masks_prompt(tok, tiny):
    fam = TaskFamily(tok)
    its = fam.sample_batch("rigid", 0, 3, 0)
    ex = [training_example(tok, it) for it in its]
    batch = collate(ex, tok.pad_token_id, "cpu")
    _, _, rows, cols, tgts, first = batch
    assert len(tgts) == sum(len(s) - n for s, n in ex)
    assert len(first) == 3
    loss, acc = completion_loss(tiny, batch)
    assert torch.isfinite(loss) and 0 <= acc <= 1


def test_log2_steps():
    assert log2_steps(4096) == [0, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    assert log2_steps(20) == [0, 8, 16, 20]


def _train(tok, out, max_steps, crash_at=None, seed=0):
    from conftest import make_tiny

    m = make_tiny(tok)
    L.inject_lora(m, r=4, alpha=8, seed=seed)
    fam = TaskFamily(tok)

    def batch_fn(step):
        if crash_at is not None and step == crash_at:
            raise RuntimeError("simulated crash")
        return [training_example(tok, it) for it in fam.sample_batch("rigid", step, 4, seed)]

    sft(m, batch_fn, out_dir=out, max_steps=max_steps, ckpt_steps=log2_steps(max_steps, first=4), lr=1e-2,
        warmup=2, resume_every=2, log_every=1, pad_id=tok.pad_token_id)
    return m


def test_sft_learns_checkpoints_and_resumes(tok, tmp_path):
    a = str(tmp_path / "a")
    _train(tok, a, 12)
    steps = sorted(os.listdir(os.path.join(a, "ckpt")))
    assert steps == ["step_000000.pt", "step_000004.pt", "step_000008.pt", "step_000012.pt"]
    assert os.path.exists(os.path.join(a, "TRAIN_DONE"))
    import json

    log = [json.loads(x) for x in open(os.path.join(a, "train_log.jsonl"))]
    first, last = [r["loss"] for r in log[:3]], [r["loss"] for r in log[-3:]]
    assert sum(last) < sum(first)

    b = str(tmp_path / "b")
    with pytest.raises(RuntimeError):
        _train(tok, b, 12, crash_at=7)
    assert not os.path.exists(os.path.join(b, "TRAIN_DONE"))
    _train(tok, b, 12)  # resumes from step 6
    ka = torch.load(os.path.join(a, "ckpt", "step_000012.pt"), weights_only=True)["lora"]
    kb = torch.load(os.path.join(b, "ckpt", "step_000012.pt"), weights_only=True)["lora"]
    for k in ka:
        assert torch.allclose(ka[k], kb[k], atol=1e-5), k
