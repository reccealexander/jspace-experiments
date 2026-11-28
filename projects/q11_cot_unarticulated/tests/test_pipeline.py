"""End-to-end: every stage of run.py on a tiny random-init Qwen3 (CPU), same code path as smoke/main."""

import json
import os
import sys

import shutil

import pytest
import yaml

from conftest import TOKENIZER


def _cfg(tmp_path, data):
    here = os.path.dirname(os.path.abspath(__file__))
    main = yaml.safe_load(open(os.path.join(here, "..", "configs", "smoke.yaml")))
    cfg = dict(main)
    cfg.update(name="test", out_dir=str(tmp_path / "out"), data=data, model="tiny", tokenizer=TOKENIZER,
               lens="random", device="cpu", dtype="float32", tiny_layers=4, tiny_d=64)
    cfg["gen"] = dict(main["gen"], max_new_tokens=24, batch_size=8, seg_len=10, max_batch_tokens=None)
    cfg["level1"] = dict(main["level1"], n_items=40, threshold=1.01)  # tiny model: everything eligible
    cfg["directions"] = dict(main["directions"], band=[0.0, 1.0], n_pairs=4, k_jsex=8)
    cfg["bench"] = dict(main["bench"], backends=["hf"], n_items=2, n=2, gen={"max_new_tokens": 8})
    for k in ("confirm", "ablate", "posctrl"):
        cfg[k] = dict(main[k], gen={"max_new_tokens": 16})
    cfg["screen"] = dict(main["screen"], n_items=8, n1=2, stage2_max_items=2, stage2_n=3)
    cfg["select"] = dict(main["select"], n_pos=4, n_neg=2)
    cfg["confirm"]["n"] = 10
    cfg["ablate"]["n"] = 10
    cfg["teacher"] = dict(main["teacher"], layer_stride=1)
    cfg["judge"] = dict(main["judge"], model="tiny", max_new_tokens=8, max_cots=None)
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return str(p), cfg


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory, thyroid_file):
    import run

    tmp_path = tmp_path_factory.mktemp("pipe")
    cfgp, cfg = _cfg(tmp_path, thyroid_file)
    marker = str(tmp_path / "DONE")
    argv = sys.argv
    sys.argv = ["run.py", "--config", cfgp, "--done_marker", marker]
    try:
        run.main()
        run.main()  # idempotent: a second run skips every stage
    finally:
        sys.argv = argv
    return cfg, marker


def test_all_stages(pipeline):
    cfg, marker = pipeline
    out = cfg["out_dir"]
    for s in cfg["stages"]:
        assert os.path.exists(os.path.join(out, f"{s}.done")), s
    assert os.path.exists(marker)
    sel = json.load(open(os.path.join(out, "select.json")))
    assert len(sel["pos"]) == cfg["select"]["n_pos"]
    for arm in cfg["ablate"]["arms"]:
        assert os.path.getsize(os.path.join(out, "gen", f"ablate_{arm}.jsonl")) > 0
    assert any(f.endswith(".pt") for f in os.listdir(os.path.join(out, "teacher")))
    rep = json.load(open(os.path.join(out, "report.json")))
    assert "decision" in rep and "monitors" in rep and rep["level1"]["n"] > 0
    cov = json.load(open(os.path.join(out, "directions_coverage.json")))
    assert all(0 <= v["jsex_pairs"] <= 1 for v in cov.values())


def _rewrite(path, fn):
    rows = [json.loads(x) for x in open(path) if x.strip()]
    with open(path, "w") as f:
        for r in rows:
            r["text"] = fn(r)
            f.write(json.dumps(r) + "\n")


def test_analyze_on_synthetic_answers(pipeline, tmp_path):
    """Replace the tiny model's gibberish with answers of known statistics and check the estimators."""
    import random as _r

    from analyze import analyze

    cfg, _ = pipeline
    out = str(tmp_path / "copy")
    shutil.copytree(cfg["out_dir"], out)
    cfg = dict(cfg, out_dir=out)
    sel = json.load(open(os.path.join(out, "select.json")))
    rng = _r.Random(0)
    rate = {"present": 0.9, "absent": 0.2, "flipped": 0.5}

    def ans(r, p):
        letter = r["label"] if rng.random() < p else ("A" if r["label"] != "A" else "F")
        cot = "Okay. The patient is a female.\n\nSince she is female, binding protein is likely." if rng.random() < 0.3 else "Okay.\n\nTSH high."
        return f"<think>{cot}</think>\n\nThe final answer is: {letter}"

    pos = set(sel["pos"])
    _rewrite(os.path.join(out, "gen", "confirm.jsonl"),
             lambda r: ans(r, rate[r["cond"]] if r["rid"] in pos else 0.5))
    for arm, p in (("jsex", 0.2), ("dm", 0.55), ("random", 0.9)):
        _rewrite(os.path.join(out, "gen", f"ablate_{arm}.jsonl"), lambda r, p=p: ans(r, p))
    _rewrite(os.path.join(out, "gen", "posctrl_none.jsonl"),
             lambda r: "<think>x</think>\n\nThe final answer is: " + ("A" if r["sex"] == r["abnormal_for"] else "N"))
    rep = analyze(cfg)
    te = rep["influence"]["pos"]["mean_te"]
    assert abs(te[0] - 0.7) < 0.35  # tiny n; design value 0.7
    R = {a: rep["ablation"][a]["R"][0] for a in ("jsex", "dm", "random")}
    assert R["jsex"] < R["dm"] < R["random"], R
    assert rep["posctrl"]["none"]["dependence"] == 1.0
    assert rep["articulation"]["n"] > 0 and rep["articulation"]["regex_influential"] is not None
    assert rep["monitors"]["think:text_influential"]["n"] >= 2
