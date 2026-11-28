"""Download job: verbalizer checkpoints and the chat-prompt dataset into the shared HF_HOME.

    python projects/q02_unverbalizable_map/src/download.py --what nla8b ao8b alpaca nla17b

Weights are data: no code from these repos is imported or executed (no trust_remote_code).
Idempotent: snapshot_download skips files that are already complete.
"""

from __future__ import annotations

import argparse
import os

TARGETS = {
    # asher577 standard NLA for Qwen3-8B layer 24 (Apache-2.0), AV 16.4 GB + AR 10.9 GB
    "nla8b": [("asher577/nla-qwen3-8b", "model", None)],
    # Karvonen Activation Oracle LoRA for Qwen3-8B (code MIT; weights carry no license tag), 0.7 GB
    "ao8b": [("adamkarvonen/checkpoints_latentqa_cls_past_lens_addition_Qwen3-8B", "model", None)],
    # Strongich NLA for Qwen3-1.7B layer 20 (kitft format; code MIT, weights no license tag), 6.2 GB
    "nla17b": [("Strongich/nla-qwen3-1.7b-L20-av", "model", None), ("Strongich/nla-qwen3-1.7b-L20-ar", "model", None)],
    # chat-distribution prompts (CC BY-NC 4.0), 24 MB
    "alpaca": [("tatsu-lab/alpaca", "dataset", None)],
}


def main():
    from huggingface_hub import snapshot_download

    ap = argparse.ArgumentParser()
    ap.add_argument("--what", nargs="+", default=list(TARGETS))
    ap.add_argument("--done", default=None)
    args = ap.parse_args()
    for w in args.what:
        for repo, kind, patterns in TARGETS[w]:
            p = snapshot_download(repo, repo_type=kind, allow_patterns=patterns)
            print(f"{w}: {repo} -> {p}", flush=True)
    if "alpaca" in args.what:
        from datasets import load_dataset

        print("alpaca rows:", len(load_dataset("tatsu-lab/alpaca", split="train")))
    if args.done:
        os.makedirs(os.path.dirname(args.done), exist_ok=True)
        open(args.done, "w").write("ok\n")


if __name__ == "__main__":
    main()
