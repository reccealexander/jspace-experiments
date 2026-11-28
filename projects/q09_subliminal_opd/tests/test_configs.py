"""Configs parse, smoke differs from stage1 only in size (plus out_root, the gate
override and the timing block), and every main job's blocks exist."""
import json
import os

from q09.common import load_config

PROJ = os.path.join(os.path.dirname(__file__), "..")


def cfg(name):
    return load_config(os.path.join(PROJ, "configs", name))


def test_smoke_differs_only_in_size():
    main, smoke = cfg("stage1.yaml"), cfg("smoke.yaml")
    allowed = {"size", "out_root", "force", "order", "blocks"}
    assert {k for k in set(main) | set(smoke) if main.get(k) != smoke.get(k)} <= allowed
    assert {k: v for k, v in smoke["blocks"].items() if k != "timing"} == main["blocks"]
    assert smoke["order"][:-1] == main["order"]
    assert set(smoke["size"]) == set(main["size"])


def test_jobs_reference_existing_blocks():
    import run

    jobs = json.load(open(os.path.join(PROJ, "jobs.json")))["jobs"]
    for j in jobs:
        parts = j["cmd"].split()
        c = load_config(os.path.join(PROJ, "..", "..", parts[parts.index("--config") + 1]))
        blocks = parts[parts.index("--blocks") + 1:] if "--blocks" in parts else c["order"]
        for b in blocks:
            assert b in c["blocks"], (j["id"], b)
            assert c["blocks"][b]["task"] in set(run.TASKS) | {"runs"}
    main = cfg("stage1.yaml")
    n = sum(run.count_runs(main, b) for b in main["blocks"].values() if b["task"] == "runs")
    assert n == 42


def test_other_configs_parse():
    for name in ["followup.yaml", "stage1_17b.yaml", "tiny.yaml"]:
        c = cfg(name)
        assert c["blocks"] and c["size"]["seeds"]
