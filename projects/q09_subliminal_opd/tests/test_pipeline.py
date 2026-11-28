"""End-to-end: every block of the smoke pipeline on a tiny random model (CPU)."""
import json
import os

import pytest

PROJ = os.path.join(os.path.dirname(__file__), "..")


def test_full_pipeline_tiny(tmp_path):
    import run

    cfg = os.path.join(PROJ, "configs", "tiny.yaml")
    run.main(["--config", cfg, "--out_root", str(tmp_path)])
    for b in ["screen", "A1", "A2", "B", "C", "D_graft", "D_orth", "D_jspace", "D_stifle", "D_summary", "timing"]:
        assert (tmp_path / b / "DONE").exists(), b
    s = json.load(open(tmp_path / "A1" / "summary.json"))
    assert s["selected_loss"] in ("sampled_rkl", "full_rkl", "fkl")
    assert "trait_sampled_rkl__vs__placebo_sampled_rkl" in s["compare"]
    a2 = json.load(open(tmp_path / "A2" / "summary.json"))
    assert "vs_init_items" in a2["arms"]["preorth"]
    g = os.listdir(tmp_path / "D_graft")
    assert any(d.startswith("A1_trait_fkl") for d in g) and any(d.startswith("B_headfrozen") for d in g)
    js = json.load(open(tmp_path / "D_jspace" / "jspace.json"))
    assert "questions/jlens" in js["animal"] and "rollouts/logit" in js["sycophancy"]
    st = json.load(open(tmp_path / "D_stifle" / "stifle_all.json"))
    assert len(st["held"]) == 5
    summ = json.load(open(tmp_path / "D_summary" / "summary.json"))
    assert "channel_verdict_from_grafts" in summ
    assert (tmp_path / "timing" / "projected_hours.json").exists()
    m = json.load(open(tmp_path / "A1" / "trait_fkl_s0" / "metrics.json"))
    assert m["train_summary"]["steps"] == 2
    # idempotent: a second call skips everything
    run.main(["--config", cfg, "--out_root", str(tmp_path)])
