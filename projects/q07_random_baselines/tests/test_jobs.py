import json
import os
import subprocess
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)


def _flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flat(v, key))
        else:
            out[key] = v
    return out


SIZE_KEYS = {"tokens", "n_prompts", "eval_rows", "perturb_layers", "perturb_rows", "perturb_dirs", "n_val_rows",
             "graph_val_prompts", "graph_eval_prompts", "max_feature_rows", "ablation_nodes", "neuron_k",
             "log_every", "ckpt_minutes", "results", "dead_tokens"}


def test_smoke_and_main_differ_only_in_size():
    a = _flat(yaml.safe_load(open(os.path.join(PROJ, "configs", "main.yaml"))))
    b = _flat(yaml.safe_load(open(os.path.join(PROJ, "configs", "smoke.yaml"))))
    assert a.keys() == b.keys()
    diff = {k for k in a if a[k] != b[k]}
    assert all(k.split(".")[-1] in SIZE_KEYS for k in diff), diff


def test_jobs_json_valid():
    root = os.path.dirname(os.path.dirname(PROJ))  # ~/mechinterp
    validator = os.path.join(root, "projects", "_infra", "validate_jobs.py")
    if not os.path.exists(validator):
        import pytest
        pytest.skip("validator not present")
    r = subprocess.run([sys.executable, validator, os.path.join(PROJ, "jobs.json")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    spec = json.load(open(os.path.join(PROJ, "jobs.json")))
    for j in spec["jobs"]:
        assert "projects/q07_random_baselines/" in j["cmd"] and j["done_marker"] in j["cmd"]
