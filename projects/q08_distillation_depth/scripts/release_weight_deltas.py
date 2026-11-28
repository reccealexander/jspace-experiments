"""Per-layer relative weight change ||W_released - W_base|| / ||W_base|| for the Qwen3
release pairs, streamed tensor by tensor from safetensors (low memory). Embedding
rows: Phase 2 word-token set only (special/added rows are untrained in Base).
usage: python projects/q08_distillation_depth/scripts/release_weight_deltas.py --out <json>"""
import argparse, json, os, sys
import torch, transformers
sys.path.insert(0, "scripts")
from streamed import Checkpoint  # noqa: E402
from compare_models import token_set  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
S = torch.tensor(token_set(transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B"), 2000))
res = {}
for name, b, d in [("qwen3-0.6b", "Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-0.6B"), ("qwen3-1.7b", "Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-1.7B"),
                   ("qwen3-4b", "Qwen/Qwen3-4B-Base", "Qwen/Qwen3-4B")]:
    cb, cd = Checkpoint(b), Checkpoint(d)
    n = 1 + max(int(k.split(".")[2]) for k in cb.weight_map if k.startswith("model.layers."))
    acc = {g: [[0.0, 0.0] for _ in range(n)] for g in ("attn", "mlp")}
    for k in cb.weight_map:
        if not k.startswith("model.layers.") or "norm" in k:
            continue
        i = int(k.split(".")[2]); g = "attn" if ".self_attn." in k else "mlp"
        wb = cb.get([k], "cpu", torch.float32)[k]; wd = cd.get([k], "cpu", torch.float32)[k]
        acc[g][i][0] += (wd - wb).pow(2).sum().item(); acc[g][i][1] += wb.pow(2).sum().item()
    out = {g: [(x / y) ** 0.5 for x, y in v] for g, v in acc.items()}
    e = "model.embed_tokens.weight"
    eb, ed = cb.get([e], "cpu", torch.float32)[e][S], cd.get([e], "cpu", torch.float32)[e][S]
    out["embed_words"] = ((ed - eb).norm() / eb.norm()).item()
    nb, nd = cb.get(["model.norm.weight"], "cpu", torch.float32)["model.norm.weight"], cd.get(["model.norm.weight"], "cpu", torch.float32)["model.norm.weight"]
    out["final_norm"] = ((nd - nb).norm() / nb.norm()).item()
    res[name] = out
    print(name, "attn", " ".join(f"{x:.3f}" for x in out["attn"]))
    print(name, "mlp ", " ".join(f"{x:.3f}" for x in out["mlp"]), "| embed(words)", round(out["embed_words"], 4), "final_norm", round(out["final_norm"], 4), flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)
