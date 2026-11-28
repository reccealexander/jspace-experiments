"""End-to-end CPU runs of every stage through run.py on the tiny model: harness (all
protocols, transplants, gaslight, ablation, slot energy), resume, analysis, spectrum,
LoRA training, harness with the adapter, lens refit."""

import json
import os

import pytest
import torch
import yaml

import run as entry
from q10 import lora, modelio

BASE = {
    "device": "cpu", "dtype": "float32", "attn": "eager", "n_concepts": 3, "n_questions": 2, "n_baseline": 6,
    "window": [0.3, 0.7], "record_band": [0.3, 0.9], "n_record_layers": 3, "mode": "clamp",
    "doses": [0.1, 0.3], "primary_dose": 0.3,
    "defs": {"sp4": {"kind": "sparse", "k": 4}, "subPR": {"kind": "subspace", "rank": "pr"}},
    "comps": ["J", "nonJ", "randJ", "randNonJ"], "protocols": ["report_first", "answer_first", "source3"],
    "transplants": True, "gaslight": ["strong"], "ablation": True, "rand_doses": [0.3],
    "gen_tokens": {"report_first": 8, "answer_first": 8, "transplant": 5, "source3": 3},
    "energy_ranks": ["pr", 0.125], "center": True, "seed": 0,
}


def write_cfg(tmp_path, name, **kw):
    p = tmp_path / f"{name}.yaml"
    p.write_text(yaml.safe_dump(kw))
    return str(p)


@pytest.fixture(scope="module")
def harness_run(tiny_dir, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("runs")
    out = str(tmp / "h")
    cfg = write_cfg(tmp, "h", stage="harness", model=tiny_dir, lens=os.path.join(tiny_dir, "lens.pt"), out=out, **BASE)
    entry.main(["--config", cfg])
    return tmp, out, cfg


def test_harness_records(harness_run):
    tmp, out, cfg = harness_run
    assert os.path.exists(os.path.join(out, "DONE"))
    recs = [json.loads(l) for l in open(os.path.join(out, "trials.jsonl"))]
    done = [r for r in recs if r.get("pair_done")]
    rows = [r for r in recs if not r.get("pair_done")]
    assert len(done) == 3 * 2
    n_rows = 1 + 2 + 2 * (2 * 2 + 2 * 1)  # sham + full x doses + defs x (J/nonJ x doses + rand x rand_doses)
    per_pair = {}
    for r in rows:
        per_pair.setdefault((r["protocol"], r["arm"]), 0)
        per_pair[(r["protocol"], r["arm"])] += 1
    for arm in ("own", "text_only", "state_only"):
        assert per_pair[("answer_first", arm)] == 6 * n_rows
    assert per_pair[("report_first", "own")] == 6 * n_rows
    assert per_pair[("report_first", "ablate_concept")] == 6 * (1 + 1 + 2 * 2)
    assert per_pair[("source3", "own")] == 6 * (1 + 1 + 2 * 2)
    for p in ("report_first", "answer_first", "source3"):
        assert per_pair[(p, "gaslight_strong")] == 6
    rf = [r for r in rows if r["protocol"] == "report_first" and r["arm"] == "own"]
    assert all("ident_top1_n" in r and "det_score" in r and "det" in r for r in rf)
    assert any(k.startswith("E_base_L") for k in rf[0])
    sham = [r for r in rf if r["cond"] == "sham"]
    assert all(abs(r["kl_I"]) < 1e-5 and r["disp_I_lw"] < 1e-5 for r in sham)
    inj = [r for r in rf if r["cond"] != "sham"]
    assert all(r["disp_qlast_lw"] > 0 for r in inj)
    # norm matching: at equal dose the displacement at the injection site is comparable across conditions
    # transplant arms force the right answers
    af = [r for r in rows if r["protocol"] == "answer_first"]
    own = {(r["concept"], r["qi"], r["cond"], r["def"], r["dose"]): r for r in af if r["arm"] == "own"}
    for r in af:
        if r["arm"] == "text_only":
            assert r["forced_answer"] == own[(r["concept"], r["qi"], r["cond"], r["def"], r["dose"])]["forced_answer"]
        if r["arm"] == "state_only":
            assert r["forced_answer"] == own[(r["concept"], r["qi"], "sham", None, 0.0)]["forced_answer"]
    summ = json.load(open(os.path.join(out, "summary.json")))
    assert summ["cells"] and summ["contrasts"] and summ["energy"]
    setup = json.load(open(os.path.join(out, "setup_summary.json")))
    assert len(setup["concepts"]) == 3


def test_resume_skips_done(harness_run):
    tmp, out, cfg = harness_run
    n_before = sum(1 for _ in open(os.path.join(out, "trials.jsonl")))
    entry.main(["--config", cfg])
    assert sum(1 for _ in open(os.path.join(out, "trials.jsonl"))) == n_before


def test_teacher_forced_only(harness_run, tiny_dir):
    tmp, _, _ = harness_run
    out = str(tmp / "tf")
    kw = {**BASE, "protocols": ["report_first"], "generate": False, "ablation": False, "gaslight": [],
          "defs": {"r4": {"kind": "subspace", "rank": 4}, "r16": {"kind": "subspace", "rank": 16}},
          "comps": ["J", "nonJ"]}
    cfg = write_cfg(tmp, "tf", stage="harness", model=tiny_dir, lens=os.path.join(tiny_dir, "lens.pt"), out=out, **kw)
    entry.main(["--config", cfg])
    rows = [json.loads(l) for l in open(os.path.join(out, "trials.jsonl"))]
    rows = [r for r in rows if not r.get("pair_done")]
    assert rows and all("text" not in r for r in rows)


def test_spectrum(tiny_dir, tmp_path):
    out = str(tmp_path / "sp")
    cfg = write_cfg(tmp_path, "sp", stage="spectrum", model=tiny_dir, lens=os.path.join(tiny_dir, "lens.pt"),
                    out=out, device="cpu", dtype="float32")
    entry.main(["--config", cfg])
    s = json.load(open(os.path.join(out, "spectrum.json")))
    assert s["d_model"] == 64 and all(1 <= v["pr"] < 64 for v in s["layers"].values())


def test_lora_train_eval_refit(harness_run, tiny_dir):
    tmp, hout, _ = harness_run
    setup = os.path.join(hout, "setup.pt")
    out = str(tmp / "lora")
    kw = {"device": "cpu", "dtype": "float32", "n_train": 2, "train_def": "subPR", "train_doses": [0.3],
          "variants": ["nonJ", "shuffled"], "epochs": 3, "batch_size": 4, "lr": 3e-3, "lora_r": 4, "lora_alpha": 8,
          "warmup": 1, "log_every": 5, "seed": 0}
    cfg = write_cfg(tmp, "lora", stage="lora_train", model=tiny_dir, setup_from=setup, out=out, **kw)
    entry.main(["--config", cfg])
    for v in ("nonJ", "shuffled"):
        log = json.load(open(os.path.join(out, f"adapter_{v}", "train_log.json")))
        assert log["n_examples"] == 2 * 2 * 2
        assert sum(log["loss"][-2:]) / 2 < sum(log["loss"][:2]) / 2  # learns (format at least)
    # gradient reaches LoRA params through the injection hook
    hf, tok = modelio.load_model(tiny_dir, device="cpu", dtype="float32", adapter=os.path.join(out, "adapter_nonJ"))
    st = torch.load(setup, weights_only=False)
    trainable = [p for n, p in hf.named_parameters() if "lora_" in n]
    for p in trainable:
        p.requires_grad_(True)
    ex = lora.build_examples(st, {"n_train": 2, "train_def": "subPR", "train_doses": [0.3]}, "nonJ", ["Paris", "Blue"])
    loss = lora.step_loss(hf, tok, st, ex[:2], tok.convert_tokens_to_ids("<|im_end|>"))
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in trainable)
    # harness with the adapter, base setup reused, held-out concept subset
    eout = str(tmp / "lora_eval")
    ekw = {**BASE, "protocols": ["report_first", "answer_first"], "gaslight": [], "ablation": True,
           "concept_subset": "heldout", "n_train": 2, "n_questions_eval": 3}
    ecfg = write_cfg(tmp, "le", stage="harness", model=tiny_dir, lens=os.path.join(tiny_dir, "lens.pt"), out=eout,
                     adapter=os.path.join(out, "adapter_nonJ"), setup_from=setup,
                     energy_lenses={"refit": os.path.join(tiny_dir, "lens.pt")}, **ekw)
    entry.main(["--config", ecfg])
    rows = [json.loads(l) for l in open(os.path.join(eout, "trials.jsonl"))]
    done = [r for r in rows if r.get("pair_done")]
    assert len(done) == 1 * 3  # one held-out concept x 3 questions
    assert any(k.startswith("E_refit_L") for k in rows[0])
    # refit lens of the merged model, compared with the base lens
    rout = str(tmp / "refit")
    rcfg = write_cfg(tmp, "rf", stage="refit", model=tiny_dir, adapter=os.path.join(out, "adapter_nonJ"), out=rout,
                     device="cpu", dtype="float32", n_prompts=2, dim_batch=64, max_seq_len=64, ckpt_every=1,
                     reference=os.path.join(tiny_dir, "lens.pt"))
    from unittest import mock

    from tests_helpers import fake_wikitext
    with mock.patch("q10.refit.load_wikitext_prompts", fake_wikitext):
        entry.main(["--config", rcfg])
    cmp = json.load(open(os.path.join(rout, "compare.json")))
    assert 0.5 < cmp["median_cos"] <= 1.0 + 1e-6


def test_analyze_stage_and_scaling(harness_run, tmp_path):
    tmp, out, _ = harness_run
    acfg = write_cfg(tmp_path, "an", stage="analyze", out=str(tmp_path / "analysis"), runs=[out])
    entry.main(["--config", acfg])
    assert os.path.exists(tmp_path / "analysis" / "scaling.json")
    summ = json.load(open(os.path.join(out, "summary.json")))
    assert "effect_matched" in summ
    # scaling on synthetic two-size data: the J - nonJ gap grows with size
    from q10 import analyze
    dirs = []
    for m, gap in (("Qwen/Qwen3-1.7B", 0.1), ("Qwen/Qwen3-8B", 0.4)):
        d = tmp_path / f"main_{m[-4:]}"
        d.mkdir()
        with open(d / "trials.jsonl", "w") as f:
            for c in range(10):
                for cond, v in (("J", gap + 0.01 * c), ("nonJ", 0.01 * c)):
                    f.write(json.dumps({"model": m, "adapter": None, "concept": f"c{c}", "qi": 0, "protocol": "report_first",
                                        "arm": "own", "cond": cond, "def": "subPR", "dose": 0.3, "ident_top1_n": v}) + "\n")
        dirs.append(str(d))
    sc = analyze.scaling(dirs, "subPR", 0.3)
    assert sc["slope"] > 0 and sc["ci"][0] > 0
