"""Q06 entry point (run from ~/mechinterp).

  python projects/q06_nla_confabulation/src/run.py --config projects/q06_nla_confabulation/configs/smoke.yaml
      [--arms natural,uncertainty,finetuned] [--stages contexts,target,...] [--layer_check 23,24]
      [--done_marker PATH]

Every stage is skipped when its ``<stage>.done`` marker exists, and generation is
resumable, so re-running the same command continues an interrupted job. The done
marker is written only after all requested work succeeds.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import yaml  # noqa: E402

from q06.pipeline import STAGES, Run, _jl_read  # noqa: E402


def load_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    base = cfg.pop("inherit", None)
    if base:
        parent = load_config(os.path.join(os.path.dirname(path), base))
        cfg = deep_merge(parent, cfg)
    return cfg


def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def layer_check(run: Run, layers: list[int], n_passages: int, vname: str = "nla_mb") -> dict:
    """Which block output does the NLA read? Verbalize the same natural positions with
    the activation taken at each candidate layer; the right convention should give the
    highest share of context entity mentions that are actually in the context."""
    res = {}
    for L in layers:
        cfg = copy.deepcopy(run.cfg)
        cfg["out_dir"] = os.path.join(run.out, "layer_check", f"L{L}")
        cfg["verbalizers"] = {vname: {**cfg["verbalizers"][vname], "read_layer": L, "n_samples": 1, "n_null": 0}}
        cfg.pop("text_only", None)
        cfg["arms"] = {"natural": {**cfg["arms"]["natural"], "n_passages": n_passages, "n_pool_passages": 50}}
        sub = Run(cfg, pool=run.pool)
        sub.run(["natural"], ["contexts", "target", "verbalize", "extract"])
        tgt = cfg["arms"]["natural"]["targets"][0]["name"]
        M = [m for m in _jl_read(os.path.join(sub.adir("natural", tgt), "mentions.jsonl"))
             if m["role"] == "context" and m["kind"] in ("entity", "number")]
        n_in = sum(m["verdict"] in ("in_context", "in_future") for m in M)
        res[L] = {"n_mentions": len(M), "share_supported": n_in / max(1, len(M))}
    with open(os.path.join(run.out, f"layer_check_{vname}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("layer check:", res, flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--arms", default=None)
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--layer_check", default=None, help="comma-separated NLA read layers to compare")
    ap.add_argument("--layer_check_passages", type=int, default=6)
    ap.add_argument("--layer_check_verbalizer", default="nla_mb")
    ap.add_argument("--done_marker", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    arms = args.arms.split(",") if args.arms else list(cfg["arms"])
    stages = args.stages.split(",")
    t0 = time.time()
    run = Run(cfg)
    if args.layer_check:
        layer_check(run, [int(x) for x in args.layer_check.split(",")], args.layer_check_passages,
                    args.layer_check_verbalizer)
    run.run(arms, stages)
    print(f"[q06] done {arms} {stages} in {time.time() - t0:.0f}s", flush=True)
    marker = args.done_marker or cfg.get("done_marker")
    if marker:
        os.makedirs(os.path.dirname(marker), exist_ok=True)
        with open(marker, "w") as f:
            f.write(f"{time.time() - t0:.0f}s\n")


if __name__ == "__main__":
    main()
