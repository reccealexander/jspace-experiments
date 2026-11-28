import os

import pytest
import torch

from q12.lora import (LoRAConfig, inject_lora, load_lora, lora_parameters, merge_lora, save_lora,
                      set_lora_enabled)
from q12.models import load_model
from q12.sft import SFTConfig, train_sft


def _ids():
    return torch.tensor([[1, 5, 9, 200, 3000, 17, 4]])


def _logits(m, ids):
    with torch.no_grad():
        return m(input_ids=ids).logits


def test_inject_is_identity_and_freezes(tiny):
    ids = _ids()
    ref = _logits(tiny, ids)
    params = inject_lora(tiny, LoRAConfig(r=4, alpha=8, dropout=0.0))
    assert torch.allclose(_logits(tiny, ids), ref, atol=1e-6)
    trainable = [p for p in tiny.parameters() if p.requires_grad]
    assert {id(p) for p in trainable} == {id(p) for p in params}
    assert len(params) == 2 * 7 * tiny.config.num_hidden_layers


def test_merge_save_load_toggle(tiny, tiny_dir, tmp_path):
    ids = _ids()
    base = _logits(tiny, ids)
    inject_lora(tiny, LoRAConfig(r=4, alpha=8, dropout=0.0))
    with torch.no_grad():
        for p in lora_parameters(tiny):
            p.add_(0.05 * torch.randn_like(p))
    adapted = _logits(tiny, ids)
    assert not torch.allclose(adapted, base, atol=1e-4)
    set_lora_enabled(tiny, False)
    assert torch.allclose(_logits(tiny, ids), base, atol=1e-6)
    set_lora_enabled(tiny, True)
    path = str(tmp_path / "a.safetensors")
    save_lora(tiny, path)
    fresh = load_model(tiny_dir, device="cpu", dtype="float32")
    load_lora(fresh, path)
    assert torch.allclose(_logits(fresh, ids), adapted, atol=1e-5)
    merge_lora(fresh)
    assert torch.allclose(_logits(fresh, ids), adapted, atol=1e-4)


def _examples(n=8):
    g = torch.Generator().manual_seed(0)
    out = []
    for i in range(n):
        prompt = torch.randint(10, 1000, (12,), generator=g).tolist()
        tgt = [int(100 + i), 151645]
        out.append({"input_ids": prompt + tgt, "labels": [-100] * 12 + tgt})
    return out


def test_sft_overfits(tiny, tmp_path):
    inject_lora(tiny, LoRAConfig(r=8, alpha=16, dropout=0.0))
    cfg = SFTConfig(lr=3e-2, max_steps=60, micro_batch=4, grad_accum=1, warmup_steps=2, log_every=1, ckpt_every=100,
                    min_lr_ratio=1.0)
    train_sft(tiny, _examples(), cfg, str(tmp_path / "run"), pad_id=0, device="cpu", log=lambda *_: None)
    import json
    logs = [json.loads(l) for l in open(tmp_path / "run" / "train_log.jsonl")]
    assert logs[-1]["ce"] < logs[0]["ce"] - 2.0
    assert os.path.exists(tmp_path / "run" / "DONE")


class _Crash:
    layers = ()

    def __init__(self, at):
        self.n, self.at = 0, at

    def __call__(self, model, batch, acts):
        self.n += 1
        if self.n == self.at:
            raise RuntimeError("simulated preemption")
        return torch.zeros(())


def test_sft_resume_matches_uninterrupted(tiny_dir, tmp_path):
    cfg = SFTConfig(lr=1e-3, max_steps=6, micro_batch=2, grad_accum=2, warmup_steps=1, ckpt_every=3, log_every=1)
    lc = LoRAConfig(r=4, alpha=8, dropout=0.1, init_seed=3)
    m1 = load_model(tiny_dir, device="cpu", dtype="float32")
    inject_lora(m1, lc)
    train_sft(m1, _examples(), cfg, str(tmp_path / "a"), pad_id=0, device="cpu", extra_loss=_Crash(10 ** 9),
              log=lambda *_: None)
    m2 = load_model(tiny_dir, device="cpu", dtype="float32")
    inject_lora(m2, lc)
    with pytest.raises(RuntimeError):
        # micro-batch calls: 2 per step; crash during step 5 (after the step-3 checkpoint)
        train_sft(m2, _examples(), cfg, str(tmp_path / "b"), pad_id=0, device="cpu", extra_loss=_Crash(9),
                  log=lambda *_: None)
    assert os.path.exists(tmp_path / "b" / "ckpt.pt")
    m3 = load_model(tiny_dir, device="cpu", dtype="float32")
    inject_lora(m3, lc)
    train_sft(m3, _examples(), cfg, str(tmp_path / "b"), pad_id=0, device="cpu", extra_loss=_Crash(10 ** 9),
              log=lambda *_: None)
    for p, q in zip(lora_parameters(m1), lora_parameters(m3)):
        assert torch.allclose(p, q, atol=1e-6)
