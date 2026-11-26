"""Phase 2: compare J-spaces across Qwen3 models (teacher vs distilled students vs
their pre-distillation Base checkpoints). The tokenizer is shared, so J-lens
vectors are indexed by the same tokens in every model and can be compared
without any learned alignment, even across different widths.

A. geometry (no forward passes): for a fixed token set S, unit J-lens vectors
   U_l = normalize(W_eff[S] @ J_l) at every source layer. Compare models by linear
   CKA between their token Gram matrices, which is width-independent. Output: the
   student-layer x teacher-layer CKA matrix, the logit-lens (W_eff[S]) baseline,
   and Base-vs-distilled CKA at the same size.
B. readouts (forward passes, same prompts): J-lens top-50 tokens at a grid of
   relative depths, plus the model's output, at every position. Compare each
   student with the teacher: top-1 agreement and top-10 overlap at matched depth,
   and the best-matching teacher depth.

W_eff = g * W_U is read straight from the safetensors shards (lm_head, or tied
embeddings, and the final norm), so part A never loads a full model.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

import jlens
import torch
import transformers
from huggingface_hub import snapshot_download
from jlens.examples import load_wikitext_prompts
from jlens.hooks import ActivationRecorder
from jlens.vis import _meaningful_token_mask
from safetensors import safe_open

EVAL = "external/jacobian-lens/data/evaluations"
DEPTHS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
TOPK = 50


def read_w_eff(hf_id):
    """g * W_U from the checkpoint files: [vocab, d] fp32 (CPU)."""
    path = snapshot_download(hf_id, allow_patterns=["*.json", "*.safetensors"])
    with open(os.path.join(path, "config.json")) as f:
        cfg = json.load(f)
    idx = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(idx):
        with open(idx) as f:
            weight_map = json.load(f)["weight_map"]
    else:
        weight_map = None

    def get(name):
        file = weight_map[name] if weight_map else "model.safetensors"
        with safe_open(os.path.join(path, file), framework="pt") as f:
            return f.get_tensor(name).float()

    names = set(weight_map) if weight_map else None
    head = "lm_head.weight"
    if cfg.get("tie_word_embeddings") or (names is not None and head not in names):
        head = "model.embed_tokens.weight"
    W = get(head)
    g = get("model.norm.weight")
    return W * g[None, :], cfg["num_hidden_layers"]


def token_set(tok, n, seed=0):
    """n word-like single tokens: eval-set words first, then a random sample."""
    mask = _meaningful_token_mask(tok, len(tok), torch.device("cpu"))
    ascii_word = [i for i in mask.nonzero()[:, 0].tolist()
                  if tok.decode([i]).strip().isascii() and len(tok.decode([i]).strip()) >= 3]
    chosen = []
    for name in ["multihop", "multilingual", "association", "typo"]:
        with open(f"{EVAL}/lens-eval-{name}.json") as f:
            for it in json.load(f)["items"]:
                for w in it.get("intermediates", []) + [it.get("target", "")]:
                    for text in (" " + w, w):
                        enc = tok.encode(text, add_special_tokens=False) if w else []
                        if len(enc) == 1 and enc[0] not in chosen:
                            chosen.append(enc[0])
    rest = [i for i in ascii_word if i not in set(chosen)]
    random.Random(seed).shuffle(rest)
    return chosen + rest[: max(0, n - len(chosen))]


def centered_gram(U):
    K = U @ U.T
    n = K.shape[0]
    H = torch.eye(n, device=K.device) - 1.0 / n
    return H @ K @ H


def cka(Kc1, Kc2):
    return ((Kc1 * Kc2).sum() / (Kc1.norm() * Kc2.norm())).item()


@torch.no_grad()
def geometry(specs, S, device):
    grams, depth = {}, {}
    for sp in specs:
        W, n_layers = read_w_eff(sp["hf"])
        WS = W[S].to(device)
        lens = jlens.JacobianLens.load(sp["lens"])
        grams[sp["name"]] = {}
        for l in lens.source_layers:
            U = WS @ lens.jacobians[l].to(device).float()
            U = U / U.norm(dim=-1, keepdim=True)
            grams[sp["name"]][l] = centered_gram(U).half().cpu()
        U0 = WS / WS.norm(dim=-1, keepdim=True)
        grams[sp["name"]]["logit"] = centered_gram(U0).half().cpu()
        depth[sp["name"]] = {l: l / (n_layers - 1) for l in lens.source_layers}
        print(f"  geometry: {sp['name']} ({len(lens.source_layers)} layers)", flush=True)
        del W, WS, lens
    teacher = next(sp["name"] for sp in specs if sp["role"] == "teacher")
    tg = {k: v.to(device).float() for k, v in grams[teacher].items()}
    out = {"teacher": teacher, "n_tokens": len(S), "depth": depth, "vs_teacher": {}, "base_vs_distilled": {}}
    for sp in specs:
        if sp["name"] == teacher:
            continue
        sg = {k: v.to(device).float() for k, v in grams[sp["name"]].items()}
        layers_s = [k for k in sg if k != "logit"]
        layers_t = [k for k in tg if k != "logit"]
        M = [[cka(sg[a], tg[b]) for b in layers_t] for a in layers_s]
        out["vs_teacher"][sp["name"]] = {
            "student_layers": layers_s, "teacher_layers": layers_t, "cka": M,
            "logit_cka": cka(sg["logit"], tg["logit"]),
            "matched_depth_cka": [cka(sg[a], tg[min(layers_t, key=lambda b: abs(depth[teacher][b] - depth[sp["name"]][a]))])
                                  for a in layers_s]}
        if sp.get("distilled"):  # this spec is a Base checkpoint; compare with its distilled release
            dg = {k: v.to(device).float() for k, v in grams[sp["distilled"]].items()}
            out["base_vs_distilled"][sp["name"]] = {
                "layers": layers_s, "cka": [cka(sg[l], dg[l]) for l in layers_s],
                "logit_cka": cka(sg["logit"], dg["logit"])}
        del sg
    return out


def prompts_for_readouts(n_eval, n_wiki):
    with open(f"{EVAL}/lens-eval-multihop.json") as f:
        ps = [it["prompt"].rstrip() for it in json.load(f)["items"][:n_eval]]
    return ps + [t[:500] for t in load_wikitext_prompts(1000 + n_wiki)[1000:]]


def wait_for_memory(gb, max_hours=12):
    deadline = time.time() + max_hours * 3600
    while True:
        with open("/proc/meminfo") as f:
            avail = next(int(x.split()[1]) for x in f if x.startswith("MemAvailable")) / 1e6
        if avail >= gb:
            return
        if time.time() > deadline:
            raise RuntimeError(f"MemAvailable stayed below {gb} GB")
        print(f"  waiting for memory: {avail:.0f} GB available, need {gb}", flush=True)
        time.sleep(300)


@torch.no_grad()
def readouts(sp, prompts, tok, out_dir):
    path = os.path.join(out_dir, f"readouts_{sp['name']}.pt")
    if os.path.exists(path):
        return torch.load(path)
    wait_for_memory(sp["mem_gb"])
    hf = transformers.AutoModelForCausalLM.from_pretrained(sp["hf"], dtype=torch.bfloat16, device_map="cuda")
    model = jlens.from_hf(hf, tok)
    lens = jlens.JacobianLens.load(sp["lens"])
    last = model.n_layers - 1
    layers = sorted({min(lens.source_layers, key=lambda l, d=d: abs(l / last - d)) for d in DEPTHS})
    J = {l: lens.jacobians[l].cuda().float() for l in layers}
    final = model.n_layers - 1
    top = {l: [] for l in layers + ["output"]}
    for p in prompts:
        ids = model.encode(p, max_length=96)
        with ActivationRecorder(model.layers, at=[*layers, final]) as rec:
            model.forward(ids)
        for l in layers:
            h = rec.activations[l][0, 4:].float()
            top[l].append(model.unembed(h @ J[l].T).float().topk(TOPK).indices.int().cpu())
        top["output"].append(model.unembed(rec.activations[final][0, 4:]).float().topk(TOPK).indices.int().cpu())
    res = {"layers": layers, "depth": {l: l / (model.n_layers - 1) for l in layers},
           "top": {k: torch.cat(v) for k, v in top.items()}}
    torch.save(res, path)
    del hf, model, J
    torch.cuda.empty_cache()
    print(f"  readouts: {sp['name']} done", flush=True)
    return res


def overlap(a, b, k=10):
    return (a[:, :k, None] == b[:, None, :k]).any(-1).float().mean().item()


def compare_readouts(all_r, teacher):
    t = all_r[teacher]
    out = {}
    for name, r in all_r.items():
        if name == teacher:
            continue
        rows = []
        for l in r["layers"]:
            d = r["depth"][l]
            tl = min(t["layers"], key=lambda x: abs(t["depth"][x] - d))
            best = max(t["layers"], key=lambda x: overlap(r["top"][l], t["top"][x]))
            rows.append({"layer": l, "depth": d, "teacher_layer": tl,
                         "top1": (r["top"][l][:, 0] == t["top"][tl][:, 0]).float().mean().item(),
                         "top10_overlap": overlap(r["top"][l], t["top"][tl]),
                         "best_teacher_depth": t["depth"][best],
                         "best_top10_overlap": overlap(r["top"][l], t["top"][best])})
        out[name] = {"by_depth": rows,
                     "output_top1": (r["top"]["output"][:, 0] == t["top"]["output"][:, 0]).float().mean().item(),
                     "output_top10_overlap": overlap(r["top"]["output"], t["top"]["output"])}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--specs", required=True, help="JSON list of {name, hf, lens, role, distilled?, mem_gb}; distilled = name of the "
                             "released model a Base spec was distilled into")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--tokenizer", default="Qwen/Qwen3-8B")
    parser.add_argument("--n_tokens", type=int, default=2000)
    parser.add_argument("--n_eval", type=int, default=40)
    parser.add_argument("--n_wiki", type=int, default=20)
    parser.add_argument("--skip_readouts", action="store_true")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.specs) as f:
        specs = json.load(f)
    tok = transformers.AutoTokenizer.from_pretrained(args.tokenizer)
    S = token_set(tok, args.n_tokens)
    start = time.perf_counter()
    geo = geometry(specs, S, "cuda")
    with open(os.path.join(args.out_dir, "geometry.json"), "w") as f:
        json.dump(geo, f)
    print(f"[geometry done in {time.perf_counter() - start:.0f}s]", flush=True)
    teacher = geo["teacher"]
    for name, v in geo["vs_teacher"].items():
        m = v["matched_depth_cka"]
        print(f"  {name:>14} vs {teacher}: logit-lens CKA {v['logit_cka']:.3f} | J-lens CKA at matched depth: "
              + " ".join(f"{x:.2f}" for x in m[:: max(1, len(m) // 8)]))
    for name, v in geo["base_vs_distilled"].items():
        print(f"  {name:>14} base vs distilled: logit CKA {v['logit_cka']:.3f} | J-lens CKA "
              + " ".join(f"{x:.2f}" for x in v["cka"][:: max(1, len(v["cka"]) // 8)]))
    if args.skip_readouts:
        return
    prompts = prompts_for_readouts(args.n_eval, args.n_wiki)
    order = sorted(specs, key=lambda sp: sp["role"] != "teacher")
    all_r = {sp["name"]: readouts(sp, prompts, tok, args.out_dir) for sp in order}
    cmp = compare_readouts(all_r, teacher)
    with open(os.path.join(args.out_dir, "readouts.json"), "w") as f:
        json.dump(cmp, f)
    print(f"[readouts done in {time.perf_counter() - start:.0f}s]")
    for name, v in cmp.items():
        print(f"  {name:>14}: output top-1 {v['output_top1']:.2f} top-10 overlap {v['output_top10_overlap']:.2f} | "
              "J-lens top-10 overlap by depth: " + " ".join(f"{r['depth']:.1f}:{r['top10_overlap']:.2f}" for r in v["by_depth"]))


if __name__ == "__main__":
    main()
