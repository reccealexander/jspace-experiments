"""End-to-end: the same run.py stages the smoke/main jobs use, on a tiny random
Qwen3 with a lens fitted on the fly."""

import json
import os

import yaml

import run as runmod


def test_pipeline_tiny(tmp_path, wiki_json):
    rd = str(tmp_path / "res")
    cfg = {
        "name": "tiny", "model": "tiny-qwen3", "tokenizer": "Qwen/Qwen3-0.6B", "tiny": {"n_layers": 6},
        "lens": "fit:2", "dim_batch": 8, "device": "cpu", "results_dir": rd,
        "task": {"task_seed": 0, "n_heldout": 10},
        "lora": {"r": 4, "alpha": 8, "dropout": 0.0},
        "train": {"batch_size": 4, "lr": 1e-3, "warmup": 2, "first_ckpt": 4, "resume_every": 2, "log_every": 2},
        "runs": [{"arm": "rigid", "seed": 0, "max_steps": 4}, {"arm": "flexible", "seed": 0, "max_steps": 8}],
        "analysis": {"max_per_set": 3, "max_trials_per_set": 3, "max_probe_items": 120, "n_targets": 1,
                     "debug_all_items": True, "batch_size": 8, "wiki_prompts": wiki_json, "n_wiki": 1,
                     "swap_sets": ["cap_practiced", "cap_heldout"],
                     "refit_vectors_n": 2, "refit_batch": 8},
        "gate": {"min_trials": 0, "min_j_a2": 0.0, "max_ctrl": 1.0, "fallback_steps": 2},
        "lensdrift": {"n_prompts": 2, "dim_batch": 8, "prompts": wiki_json, "runs": [["rigid", 0]]},
        "aggregate": {"acc_ref": 0.9, "n_boot": 20},
    }
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(cfg))
    marker = str(tmp_path / "DONE_MARKER")
    runmod.main(["--config", str(path), "--stage", "gate,all,lensdrift", "--done_marker", marker])
    assert os.path.exists(marker)
    assert os.path.exists(os.path.join(rd, "DONE"))
    assert json.load(open(os.path.join(rd, "gate.json")))["pass"]

    # a failing base gate falls back to a short rigid run, and exits 1 if that fails too
    cfg2 = dict(cfg, results_dir=str(tmp_path / "res2"), gate={"min_trials": 10 ** 6, "fallback_steps": 2})
    p2 = tmp_path / "fail.yaml"
    p2.write_text(yaml.safe_dump(cfg2))
    import pytest

    with pytest.raises(SystemExit):
        runmod.main(["--config", str(p2), "--stage", "gate"])
    g2 = json.load(open(tmp_path / "res2" / "gate.json"))
    assert not g2["pass"] and "rigid_step2" in g2["checks"]
    for run, steps in (("rigid_s0", [0, 4]), ("flexible_s0", [0, 4, 8])):
        files = sorted(f for f in os.listdir(os.path.join(rd, run, "analysis", "fit2")) if f.endswith(".json"))
        assert files == [f"step_{s:06d}.json" for s in steps]
        assert os.path.exists(os.path.join(rd, run, "DONE"))
    assert os.path.exists(os.path.join(rd, "flexible_s0", "analysis", "fit2", "step_000008_vectors.pt"))
    assert os.path.exists(os.path.join(rd, "rigid_s0", "analysis", "fit2", "step_000000_vectors.pt"))
    ag = json.load(open(os.path.join(rd, "aggregate.json")))
    assert ag["curves"]["rigid_s0"][0]["refit_vec_cos_base"] > 0.999
    assert set(ag["curves"]) == {"rigid_s0", "flexible_s0"}
    assert "cap_practiced" in ag["contrasts"]
    ld = json.load(open(os.path.join(rd, "lensdrift", "lensdrift.json")))
    assert "rigid_s0_step4" in ld["runs"]
    assert "freeze_ok" in ld["runs"]["rigid_s0_step4"]["decision"]
    # idempotent: a second run does no new work and still succeeds
    runmod.main(["--config", str(path), "--stage", "all"])
