"""Download job: Qwen3-0.6B-Base weights and the prompt datasets into the shared HF_HOME."""
import os
from huggingface_hub import snapshot_download
import datasets
snapshot_download("Qwen/Qwen3-0.6B-Base", allow_patterns=["*.json", "*.safetensors", "*.txt"])
datasets.load_dataset("openai/gsm8k", "main")
datasets.load_dataset("databricks/databricks-dolly-15k")
os.makedirs("projects/q08_distillation_depth/results/download", exist_ok=True)
open("projects/q08_distillation_depth/results/download/DONE", "w").write("ok\n")
print("fetched")
