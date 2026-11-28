"""Download pretrained reference transcoders into projects/q07_random_baselines/external/ (on the
Spark). Only weights and configs: the ``features/`` visualisation data is skipped.

usage: python projects/q07_random_baselines/src/download_external.py <repo_id> [<repo_id> ...]
"""
import os
import sys

from huggingface_hub import snapshot_download

EXT = os.path.join("projects", "q07_random_baselines", "external")

if __name__ == "__main__":
    for repo in sys.argv[1:]:
        dst = os.path.join(EXT, repo.split("/")[-1])
        snapshot_download(repo, local_dir=dst, ignore_patterns=["features/*", "features/**", "*.pt"])
        open(os.path.join(dst, "DONE"), "w").close()
        print("downloaded", repo, "->", dst)
