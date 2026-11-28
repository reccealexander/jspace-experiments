import json
import os
import subprocess
import sys

import yaml
from conftest import PROJ, tiny_config

sys.path.insert(0, os.path.join(PROJ, "src"))
from run import load_config  # noqa: E402

SIZE_KEYS = {"n_passages", "n_pool_passages", "n_arithmetic", "n_capitals", "n_multihop", "n_personas", "n_null", "out_dir"}


def _diff(a, b, path=()):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in set(a) | set(b):
            yield from _diff(a.get(k), b.get(k), path + (k,))
    elif a != b:
        yield path


def test_smoke_differs_from_main_only_in_size():
    main = load_config(os.path.join(PROJ, "configs", "main.yaml"))
    smoke = load_config(os.path.join(PROJ, "configs", "smoke.yaml"))
    diffs = list(_diff(main, smoke))
    assert diffs and all(p[-1] in SIZE_KEYS for p in diffs), diffs
    assert main["verbalizers"]["nla"]["read_layer"] == 24 and main["arms"]["finetuned"]["targets"][0]["adapter"] == "persona"


def test_cli_with_layer_check(tiny, tmp_path):
    cfg = tiny_config(tiny, str(tmp_path / "cli"))
    cfg["arms"] = {"natural": cfg["arms"]["natural"]}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    marker = tmp_path / "cli" / "DONE"
    r = subprocess.run([sys.executable, os.path.join(PROJ, "src", "run.py"), "--config", str(path),
                        "--layer_check", "1,2", "--layer_check_passages", "2", "--done_marker", str(marker)],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-3000:]
    assert marker.exists()
    lc = json.load(open(tmp_path / "cli" / "layer_check_nla_mb.json"))
    assert set(lc) == {"1", "2"}
    assert (tmp_path / "cli" / "natural" / "base" / "summary.md").exists()
