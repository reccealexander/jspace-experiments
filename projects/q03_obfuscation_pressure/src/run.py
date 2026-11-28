"""Q03 entry point.

  python projects/q03_obfuscation_pressure/src/run.py --config <cfg> calibrate
  python projects/q03_obfuscation_pressure/src/run.py --config <cfg> train   --arm cot --seed 0
  python projects/q03_obfuscation_pressure/src/run.py --config <cfg> analyze --arm cot --seed 0   (--arm base: step 0)
  python projects/q03_obfuscation_pressure/src/run.py --config <cfg> summarize
  python projects/q03_obfuscation_pressure/src/run.py --config <cfg> all     --arm all --seed 0   (smoke: every stage)

Every stage is idempotent (skips finished work) and resumable.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def main(argv=None):
    from q03.config import load_config

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("stage", choices=["calibrate", "train", "analyze", "summarize", "all"])
    ap.add_argument("--arm", default="none")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ignore_gate", action="store_true")
    ap.add_argument("--max_steps", type=int, default=None, help="stop after this many new steps (resumable)")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides a.b=value")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    root = os.path.join(cfg["out_root"], cfg["tag"])
    os.makedirs(root, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(root, "run.log"))])
    from q03 import pipeline, stats

    if args.stage == "summarize":
        stats.write_summary(root)
        return
    ctx = pipeline.Ctx(cfg)
    if args.stage in ("calibrate", "all"):
        pipeline.run_calibrate(ctx)
    if args.stage == "all":
        pipeline.run_analyze(ctx, "base", 0)
    if args.stage in ("train", "all"):
        pipeline.run_train(ctx, args.arm, args.seed, ignore_gate=args.ignore_gate, max_steps=args.max_steps)
    if args.stage in ("analyze", "all"):
        pipeline.run_analyze(ctx, args.arm, args.seed)
    if args.stage == "all":
        stats.write_summary(root)
        open(os.path.join(root, "DONE"), "w").close()


if __name__ == "__main__":
    main()
