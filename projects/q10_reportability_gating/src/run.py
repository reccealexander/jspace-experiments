"""Q10 entry point. One config = one stage.

usage (from ~/mechinterp):
  python projects/q10_reportability_gating/src/run.py --config projects/q10_reportability_gating/configs/<x>.yaml

``stage`` in the config selects: harness | lora_train | refit | spectrum | analyze.
Writes ``<out>/DONE`` only on success. Every stage skips finished work on restart.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # every model / lens is cached on the Spark
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
for p in (HERE, REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402
import yaml  # noqa: E402

from q10 import analyze, harness, lora, modelio, refit, spectrum  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", nargs="*", default=[], help="key=yaml_value overrides (tests / debugging)")
    args = ap.parse_args(argv)
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    for kv in args.override:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    os.makedirs(cfg["out"], exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(cfg["out"], "run.log"))])
    log = logging.getLogger("q10").info
    log(f"config {args.config}: {cfg}")
    torch.manual_seed(cfg.get("seed", 0))
    t0 = time.perf_counter()
    stage = cfg["stage"]
    if stage == "harness":
        hf, tok = modelio.load_model(cfg["model"], device=cfg.get("device", "cuda"), dtype=cfg.get("dtype", "bfloat16"),
                                     adapter=cfg.get("adapter"), attn=cfg.get("attn", "sdpa"))
        lens = modelio.load_lens(cfg["lens"])
        extra = {k: modelio.load_lens(v) for k, v in (cfg.get("energy_lenses") or {}).items()}
        harness.run(cfg, hf, tok, lens, extra, log=log)
        res = analyze.summarize(cfg["out"])
        log(f"summary: {0 if res is None else res['n_records']} records")
    elif stage == "lora_train":
        lora.train(cfg, log=log)
    elif stage == "refit":
        refit.refit(cfg, log=log)
    elif stage == "spectrum":
        spectrum.run(cfg, log=log)
    elif stage == "analyze":
        analyze.summarize_all(cfg["runs"], cfg["out"])
    else:
        raise ValueError(stage)
    log(f"stage {stage} done in {time.perf_counter() - t0:.0f}s")
    with open(os.path.join(cfg["out"], "DONE"), "w") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {time.perf_counter() - t0:.0f}s\n")


if __name__ == "__main__":
    main()
