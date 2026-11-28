"""Download job: two Qwen3-8B NLA verbalizers (AV only, ~16.4 GB each), the Activation Oracle
LoRA (~0.7 GB) and the PersonaQA-shuffled target LoRA (~0.35 GB) into the shared HF_HOME.
Idempotent (snapshot_download skips finished files). No code from these repos is run."""

import argparse
import os

from huggingface_hub import snapshot_download

REPOS = [
    # primary NLA AV (asher577, Apache-2.0; also used by Q02, so usually already cached)
    ("asher577/nla-qwen3-8b", ["av/*", "nla_meta.yaml", "nla_config.json", "README.md"], None),
    # AV at the repo root; the AR in ar/ is not needed for Stage 1
    ("marco-bazzani/Qwen3-8B-nla", ["*.json", "*.safetensors", "*.txt", "*.yaml", "*.jinja"], ["ar/*"]),
    ("adamkarvonen/checkpoints_latentqa_cls_past_lens_addition_Qwen3-8B", None, None),
    ("adamkarvonen/Qwen3-8B-personaqa_shuffled_3_epochs", None, ["training_args.bin"]),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--done_marker", required=True)
    args = ap.parse_args()
    for repo, allow, ignore in REPOS:
        path = snapshot_download(repo, allow_patterns=allow, ignore_patterns=ignore)
        print(repo, "->", path, flush=True)
    os.makedirs(os.path.dirname(args.done_marker), exist_ok=True)
    open(args.done_marker, "w").write("ok\n")
