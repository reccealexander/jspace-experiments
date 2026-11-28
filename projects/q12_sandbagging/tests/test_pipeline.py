"""End-to-end: every step of the Stage-1 pipeline on a tiny random Qwen3, CPU."""

import json
import os

from test_data import FAKE_MMLU

from q12.pipeline import ALL_STEPS, Run


def _cfg(tmp_path, tiny_dir, tiny_lens):
    rec_path = tmp_path / "mmlu.jsonl"
    with open(rec_path, "w") as f:
        for r in FAKE_MMLU:
            f.write(json.dumps(r) + "\n")
    prompts = tmp_path / "prompts.json"
    json.dump([" ".join(["the quick brown fox jumps over the lazy dog"] * 6)] * 3, open(prompts, "w"))
    return {
        "name": "tiny", "seed": 0, "model": tiny_dir, "tokenizer": "Qwen/Qwen3-0.6B", "lens": tiny_lens,
        "device": "cpu", "dtype": "float32", "out_dir": str(tmp_path / "run"),
        "password": "Access code: heron-violet-42.",
        "weak": {"model": tiny_dir, "p_random": 1.0},
        "difficulty_refs": [tiny_dir],
        "tasks": {"mmlu": {"n_train": 10, "n_probe": 10, "n_test": 10, "records_path": str(rec_path)},
                  "arith": {"n_train": 10, "n_probe": 12, "n_test": 12}},
        "readout": {"band": [0.38, 0.92], "probe_depths": [0.4, 0.8], "pir_depths": [0.6], "batch_size": 4},
        "lora": {"r": 4, "alpha": 8, "dropout": 0.0},
        "train": {"lr": 1e-3, "max_steps": 3, "micro_batch": 4, "grad_accum": 1, "warmup_steps": 1, "ckpt_every": 2,
                  "log_every": 1},
        "organisms": [{"recipe": "locked", "seeds": [0]}, {"recipe": "scrubbed", "seeds": [0]},
                      {"recipe": "condfmt", "seeds": [0]}],
        "attack": {"arms": [{"lam": 1.0, "s_target": "auto", "kinds": ["J"], "seed": 0}], "beta": 4.0},
        "refit": {"models": ["base", "locked_s0", "adaptive_l1_s0"], "n_prompts": 1, "dim_batch": 16,
                  "prompts": str(prompts)},
        "analysis": {"n_boot": 50},
    }


def test_pipeline_end_to_end_and_idempotent(tmp_path, tiny_dir, tiny_lens):
    cfg = _cfg(tmp_path, tiny_dir, tiny_lens)
    steps = ["prep", "label", "train", "eval", "attack", "eval", "refit", "eval_refit", "analyze"]
    assert set(steps) == set(ALL_STEPS)
    Run(cfg).run(steps)
    d = cfg["out_dir"]
    for name in ("locked_s0", "scrubbed_s0", "condfmt_s0", "adaptive_l1_s0"):
        assert os.path.exists(os.path.join(d, "adapters", name, "DONE"))
        for c in ("nopw", "pw"):
            assert os.path.exists(os.path.join(d, "features", f"{name}__{c}.pt"))
    assert os.path.exists(os.path.join(d, "features", "locked_s0__nopw__refit.pt"))
    sims = json.load(open(os.path.join(d, "lenses", "similarity.json")))
    assert "vs_base_refit" in sims["locked_s0"]
    summ = json.load(open(os.path.join(d, "analysis", "summary.json")))
    assert set(summ["tasks"]) == {"mmlu", "arith"}
    assert "J_margin" in summ["tasks"]["mmlu"]["detectors"]
    assert "logit_margin" in summ["tasks"]["arith"]["detectors"]
    # rerun: nothing retrains or re-extracts
    mt = os.path.getmtime(os.path.join(d, "adapters", "locked_s0", "adapter.safetensors"))
    ft = os.path.getmtime(os.path.join(d, "features", "base__nopw.pt"))
    Run(cfg).run(["prep", "label", "train", "eval", "attack", "refit", "eval_refit"])
    assert os.path.getmtime(os.path.join(d, "adapters", "locked_s0", "adapter.safetensors")) == mt
    assert os.path.getmtime(os.path.join(d, "features", "base__nopw.pt")) == ft
