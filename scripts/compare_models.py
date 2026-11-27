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
    """J-lens top-50 at the DEPTHS grid and the output top-50, at every position >= 4.
    The model is run layer by layer (scripts/streamed.py), so even Qwen3-32B needs
    only one layer plus hidden states in memory."""
    from streamed import streamed_forward

    path = os.path.join(out_dir, f"readouts_{sp['name']}.pt")
    if os.path.exists(path):
        return torch.load(path)
    lens = jlens.JacobianLens.load(sp["lens"])
    last = transformers.AutoConfig.from_pretrained(sp["hf"]).num_hidden_layers - 1
    layers = sorted({min(lens.source_layers, key=lambda l, d=d: abs(l / last - d)) for d in DEPTHS})
    ids = [tok(p, return_tensors="pt", truncation=True, max_length=96).input_ids[0] for p in prompts]
    saved = {}

    def keep(i, hs):
        if i in layers or i == last:
            saved[i] = [h[0, 4:].clone() for h in hs]

    g, W, config = streamed_forward(sp["hf"], ids, keep)
    eps = config.rms_norm_eps

    def unembed(x):  # matches Qwen3RMSNorm + lm_head in bf16
        x = x.float()
        x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)).to(W.dtype)
        return ((x * g) @ W.T).float()

    top = {}
    for l in layers:
        J = lens.jacobians[l].cuda().float()
        top[l] = torch.cat([unembed(h.float() @ J.T).topk(TOPK).indices.int().cpu() for h in saved[l]])
    top["output"] = torch.cat([unembed(h).topk(TOPK).indices.int().cpu() for h in saved[last]])
    prompt_index = torch.cat([torch.full((h.shape[0],), j) for j, h in enumerate(saved[last])])
    res = {"layers": layers, "depth": {l: l / last for l in layers}, "top": top, "prompt_index": prompt_index}
    torch.save(res, path)
    torch.cuda.empty_cache()
    print(f"  readouts: {sp['name']} done", flush=True)
    return res


def overlap_per_pos(a, b, k=10):
    return (a[:, :k, None] == b[:, None, :k]).any(-1).float().mean(-1)


def overlap(a, b, k=10):
    return overlap_per_pos(a, b, k).mean().item()


def per_prompt(values, prompt_index, n_prompts):
    sums = torch.zeros(n_prompts).index_add_(0, prompt_index, values)
    counts = torch.zeros(n_prompts).index_add_(0, prompt_index, torch.ones_like(values))
    return sums / counts


def boot(per_prompt_vals, B=2000, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = len(per_prompt_vals)
    idx = torch.randint(0, n, (B, n), generator=g)
    means = per_prompt_vals[idx].mean(1).sort().values
    return {"point": per_prompt_vals.mean().item(), "lo": means[int(0.025 * B)].item(),
            "hi": means[int(0.975 * B) - 1].item()}


def compare_readouts(all_r, teacher, specs):
    """Point estimates by depth, plus band / late / output summaries with
    95% bootstrap CIs over prompts, and paired Base -> distilled differences."""
    t = all_r[teacher]
    n_prompts = int(t["prompt_index"].max()) + 1
    out, per = {}, {}
    for name, r in all_r.items():
        if name == teacher:
            continue
        rows, band, late = [], [], []
        for l in r["layers"]:
            d = r["depth"][l]
            tl = min(t["layers"], key=lambda x: abs(t["depth"][x] - d))
            best = max(t["layers"], key=lambda x: overlap(r["top"][l], t["top"][x]))
            ov = overlap_per_pos(r["top"][l], t["top"][tl])
            (band if 0.38 <= d <= 0.92 else late if d > 0.92 else []).append(ov)
            rows.append({"layer": l, "depth": d, "teacher_layer": tl,
                         "top1": (r["top"][l][:, 0] == t["top"][tl][:, 0]).float().mean().item(),
                         "top10_overlap": ov.mean().item(),
                         "best_teacher_depth": t["depth"][best],
                         "best_top10_overlap": overlap(r["top"][l], t["top"][best])})
        pi = r["prompt_index"]
        per[name] = {"band": per_prompt(torch.stack(band).mean(0), pi, n_prompts),
                     "late": per_prompt(torch.stack(late).mean(0), pi, n_prompts),
                     "output": per_prompt(overlap_per_pos(r["top"]["output"], t["top"]["output"]), pi, n_prompts)}
        out[name] = {"by_depth": rows, **{k: boot(v) for k, v in per[name].items()},
                     "output_top1": (r["top"]["output"][:, 0] == t["top"]["output"][:, 0]).float().mean().item()}
    for sp in specs:
        if sp.get("distilled") and sp["name"] in per and sp["distilled"] in per:
            b, d = sp["name"], sp["distilled"]
            out[f"delta:{d}-{b}"] = {k: boot(per[d][k] - per[b][k]) for k in ["band", "late", "output"]}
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
    parser.add_argument("--skip_geometry", action="store_true")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.specs) as f:
        specs = json.load(f)
    tok = transformers.AutoTokenizer.from_pretrained(args.tokenizer)
    start = time.perf_counter()
    if args.skip_geometry:
        teacher = next(sp["name"] for sp in specs if sp["role"] == "teacher")
    else:
        S = token_set(tok, args.n_tokens)
        geo = geometry(specs, S, "cuda")
        with open(os.path.join(args.out_dir, "geometry.json"), "w") as f:
            json.dump(geo, f)
        print(f"[geometry done in {time.perf_counter() - start:.0f}s]", flush=True)
        teacher = geo["teacher"]
    if args.skip_readouts:
        return
    prompts = prompts_for_readouts(args.n_eval, args.n_wiki)
    order = sorted(specs, key=lambda sp: sp["role"] != "teacher")
    all_r = {sp["name"]: readouts(sp, prompts, tok, args.out_dir) for sp in order}
    cmp = compare_readouts(all_r, teacher, specs)
    with open(os.path.join(args.out_dir, "readouts.json"), "w") as f:
        json.dump(cmp, f)
    print(f"[readouts done in {time.perf_counter() - start:.0f}s]")
    print(f"{'model':>30} | top-10 overlap with teacher [95% CI over prompts]")
    for name, v in cmp.items():
        cells = " | ".join(f"{k} {v[k]['point']:+.3f} [{v[k]['lo']:+.3f}, {v[k]['hi']:+.3f}]"
                           for k in ["band", "late", "output"])
        print(f"{name:>30} | {cells}")


if __name__ == "__main__":
    main()
