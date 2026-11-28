"""Is the student-vs-base J-geometry difference stable when both lenses use the SAME
prompts (paired), compared with different prompts (unpaired)? 1.7B-Base vs 1.7B.
usage: python projects/q08_distillation_depth/scripts/lens_noise_paired.py --out <json>"""
import argparse, json, os, sys
import torch
sys.path.insert(0, "scripts"); sys.path.insert(0, os.path.dirname(__file__))
from compare_models import read_w_eff, token_set  # noqa
from lens_noise import load_J, disjoint, grams  # noqa
from compare_models import cka  # noqa
import transformers  # noqa

p = argparse.ArgumentParser(); p.add_argument("--out", required=True); a = p.parse_args()
tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
S = token_set(tok, 2000)
G = {}
for name, hf in [("base", "Qwen/Qwen3-1.7B-Base"), ("dist", "Qwen/Qwen3-1.7B")]:
    W, _ = read_w_eff(hf); WS = W[S].clone(); del W
    d = f"lenses/ours/qwen3-1.7b{'-base' if name == 'base' else ''}"
    J100, _ = load_J(f"{d}/lens_n100.pt"); J466, _ = load_J(f"{d}/lens_n466.pt")
    G[name, "A"] = grams(WS, J100); G[name, "B"] = grams(WS, disjoint(J100, 100, J466, 466))
    G[name, "full"] = grams(WS, J466); del J100, J466
L = sorted(G["base", "A"])
res = {k: [cka(G["base", x][l], G["dist", y][l]) for l in L] for k, (x, y) in
       {"paired_A(1-100)": ("A", "A"), "paired_B(101-466)": ("B", "B"), "paired_full466": ("full", "full"),
        "unpaired_baseA_distB": ("A", "B"), "unpaired_baseB_distA": ("B", "A")}.items()}
os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)
for k, v in res.items():
    print(f"{k:>24}", " ".join(f"{x:.3f}" for x in v), "| mean", round(sum(v) / len(v), 4))
