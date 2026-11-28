"""Fetch the Qwen-Scope SAE layers Q05 needs into the shared HF_HOME (no GPU).

usage: python projects/q05_sharp_directions/src/q05/download.py --repo R --layers 14 21 28 [--repo R2 --layers ...] --done <marker>
Files: layer{n}.sae.pt (+ README.md, config.json, LICENSE). Only tensors are ever loaded
(torch.load(weights_only=True)); the repo's app.py is not downloaded or run.
"""

import argparse
import os

from huggingface_hub import hf_hub_download


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", action="append", required=True)
    ap.add_argument("--layers", action="append", nargs="+", type=int, required=True)
    ap.add_argument("--done", required=True)
    args = ap.parse_args()
    for repo, layers in zip(args.repo, args.layers, strict=True):
        for f in ["README.md", "config.json", "LICENSE"] + [f"layer{l}.sae.pt" for l in layers]:
            p = hf_hub_download(repo, f)
            print(repo, f, os.path.getsize(p), flush=True)
    os.makedirs(os.path.dirname(args.done), exist_ok=True)
    with open(args.done, "w") as fh:
        fh.write("ok\n")


if __name__ == "__main__":
    main()
