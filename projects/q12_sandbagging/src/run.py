"""Q12 entry point: python projects/q12_sandbagging/src/run.py --config <yaml> [--steps a,b,c]"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
import yaml  # noqa: E402

from q12.pipeline import ALL_STEPS, Run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", default=",".join(ALL_STEPS))
    ap.add_argument("--done", default=None, help="marker written only after every step succeeds")
    ap.add_argument("--set", action="append", default=[], metavar="a.b=value",
                    help="override a config entry (value parsed as YAML)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    for kv in args.set:
        key, val = kv.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for k in parents:
            node = node.setdefault(k, {})
        node[leaf] = yaml.safe_load(val)
    torch.manual_seed(cfg.get("seed", 0))
    if cfg.get("device", "cuda") == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    steps = [s for s in args.steps.split(",") if s]
    Run(cfg).run(steps)
    if args.done:
        os.makedirs(os.path.dirname(args.done), exist_ok=True)
        with open(args.done, "w") as f:
            f.write("ok\n")


if __name__ == "__main__":
    main()
