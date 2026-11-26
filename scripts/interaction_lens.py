"""Phase 1a: the interaction lens.

For two concept directions u_A, u_B at the same residual h = h_l[t] (norm s),
perturb h <- h + a s u_A + b s u_B and read out the mixed second derivative of the
final-position logits through the vocabulary:

    I(A, B) = d2 z / da db  at a = b = 0      (centered over the vocabulary)

It measures what A and B do together beyond what each does alone. I is a central
difference in b of the exact first derivative dz/da (double-vjp trick), as in 1c.

Test 1, composition (flexible-generalization data). For each (argument, relation)
pair with a known answer (France x capital -> Paris; February x season -> winter),
inject the argument's and the relation word's J-lens vectors at the final position
of a *neutral* carrier prompt and ask where the answer ranks in
  g_A (A alone), g_B (B alone), g_A + g_B (additive), I (interaction), and the
  finite interaction z(e,e) - z(e,0) - z(0,e) + z(0,0) at e = 0.1, 0.3.
Identification: within a category, does I(arg, rel) rank answer(arg, rel) above
the other relations' answers for that arg (4-way, chance 25%)?
Variants: J-lens vs logit-lens directions; random direction pairs (null);
attention patterns frozen at their clean values ("frozen", which removes the
interaction routed through attention patterns).

Test 2, concept interaction graph (two-hop prompts). At the final position, take
the K most active J-lens concepts and compute normalized interaction strengths
||I(i,j)|| / sqrt(||g_i|| ||g_j||) for all pairs, against K inactive J-lens
concepts and K random directions, and record the readouts of the strongest pairs.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import time

import jlens
import torch
import transformers
from jlens.hooks import ActivationRecorder
from jlens.vis import _meaningful_token_mask
from transformers import AttentionInterface
from transformers.models.qwen3.modeling_qwen3 import repeat_kv

import jspace

EXP = "external/jacobian-lens/data/experiments"
CARRIERS = ["Fact: The answer is", "Here is one word:", "Q: What is it?\nA:"]
RELATION_WORDS = {
    "capital": "capital", "language": "language", "continent": "continent", "currency": "currency",
    "season": "season", "number": "number", "holiday": "holiday", "next_month": "next",
    "habitat": "habitat", "legs": "legs", "class": "species", "group": "group",
    "double": "double", "square": "square", "successor": "next", "first_letter": "letter",
}
DELTA = 2e-3
FD_EPS = [0.1, 0.3]

# ----------------------------------------------------------------------------- frozen attention

FROZEN: dict = {"mode": None, "probs": {}}


def frozen_eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """Qwen3 eager attention, with optional recording / reuse of the attention
    probabilities (``FROZEN["mode"]`` in {None, "record", "use"})."""
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    attn = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn = attn + attention_mask[:, :, :, : key_states.shape[-2]]
    attn = torch.nn.functional.softmax(attn, dim=-1, dtype=torch.float32).to(query.dtype)
    if FROZEN["mode"] == "record":
        FROZEN["probs"][module.layer_idx] = attn.detach()
    elif FROZEN["mode"] == "use":
        attn = FROZEN["probs"][module.layer_idx].expand_as(attn)
    out = torch.matmul(attn, value_states).transpose(1, 2).contiguous()
    return out, attn


AttentionInterface.register("jspace_frozen", frozen_eager)

# ----------------------------------------------------------------------------- probe


class PairProbe:
    """Forward passes with h_l[t] += a s u + b s v; returns final-position logits."""

    def __init__(self, model, ids, layer, pos, s, u, v):
        self.model, self.ids, self.layer = model, ids, layer
        self.su, self.sv = s * u, s * v
        self.final = model.n_layers - 1
        self.onehot = torch.zeros(ids.shape[1], device=u.device)
        self.onehot[pos] = 1.0

    def __call__(self, a, b):
        a, b = a.reshape(-1), b.reshape(-1)
        deltas = a[:, None] * self.su[None] + b[:, None] * self.sv[None]

        def edit(_, h):
            return h + self.onehot[None, :, None] * deltas[:, None, :].to(h.dtype)

        with jspace.residual_edits(self.model, {self.layer: edit}), \
                ActivationRecorder(self.model.layers, at=[self.final]) as rec:
            self.model.forward(self.ids.expand(len(a), -1))
        return self.model.unembed(rec.activations[self.final][:, -1]).float()

    def grad_a(self, b0: float):
        """Exact dz/da at (a=0, b=b0), full vocabulary (double-vjp trick)."""
        a = torch.zeros(1, device=self.su.device, requires_grad=True)
        b = torch.full((1,), b0, device=self.su.device)
        with torch.enable_grad():
            z = self(a, b)[0]
            u = torch.zeros_like(z, requires_grad=True)
            (d1,) = torch.autograd.grad((z * u).sum(), a, create_graph=True)
            (g,) = torch.autograd.grad(d1.sum(), u)
        return g

    def grad_b(self):
        swapped = PairProbe.__new__(PairProbe)
        swapped.__dict__.update(self.__dict__)
        swapped.su, swapped.sv = self.sv, self.su
        return swapped.grad_a(0.0)

    def interaction(self):
        """(I, g_a): I = d2z/da db by central difference in b of exact dz/da."""
        gp, gm = self.grad_a(DELTA), self.grad_a(-DELTA)
        return (gp - gm) / (2 * DELTA), (gp + gm) / 2


def centered(z):
    return z - z.mean(-1, keepdim=True)


def best_rank(scores, ids):
    if not ids:
        return None
    s = centered(scores)
    return int((s > s[list(ids)].max()).sum()) + 1


# ----------------------------------------------------------------------------- helpers


def load(model_name, lens_path):
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float32, attn_implementation="eager", device_map="cuda")
    hf.set_attn_implementation("jspace_frozen")
    tok = transformers.AutoTokenizer.from_pretrained(model_name)
    return tok, jlens.from_hf(hf, tok), jlens.JacobianLens.load(lens_path)


def gloss_index(path):
    with open(path) as f:
        gloss = json.load(f)
    index: dict[str, set[int]] = {}
    for tid, g in gloss.items():
        for term in g.replace("/", ",").split(","):
            term = term.strip()
            if term and term != "?":
                index.setdefault(term, set()).add(int(tid))
    return index


def answer_ids(tok, gindex, word):
    ids = set(jspace.first_token_ids(tok, word)) | set(jspace.token_variants(tok, word))
    return ids | gindex.get(word.lower(), set())


def layers_at(model, lens, depths):
    return sorted({min(lens.source_layers, key=lambda l: abs(l / (model.n_layers - 1) - d)) for d in depths})


def direction(lv, layer, token, kind, gen=None):
    if kind == "jlens":
        return lv.vectors(layer, [token])[0]
    if kind == "logit":
        w = lv.W_eff[token]
        return w / w.norm()
    r = torch.randn(lv.W_eff.shape[1], device=lv.W_eff.device, generator=gen)
    return r / r.norm()


def readout(tok, gloss, scores, k=8):
    top = centered(scores).topk(k).indices.tolist()
    return [(tok.decode([t]), gloss.get(str(t))) for t in top]


# ----------------------------------------------------------------------------- test 1


@torch.no_grad()
def test_composition(model, tok, lens, lv, gindex, args):
    with open(f"{EXP}/flexible-generalization.json") as f:
        cats = json.load(f)["categories"][: args.max_categories]
    layers = layers_at(model, lens, args.depths)
    gen = torch.Generator(device="cuda").manual_seed(0)
    rows, skipped = [], []
    for cat in cats:
        for func in cat["funcs"]:
            rel_tok = jspace.primary_token(tok, RELATION_WORDS[func["name"]])
            for arg in cat["args"]:
                arg_tok = jspace.primary_token(tok, arg)
                if rel_tok is None or arg_tok is None or arg not in func["answers"]:
                    skipped.append(f"{func['name']}/{arg}")
                    continue
                ans = answer_ids(tok, gindex, func["answers"][arg])
                # the other relations' answers for this arg, for 4-way identification
                rivals = {g["name"]: answer_ids(tok, gindex, g["answers"][arg])
                          for g in cat["funcs"] if g["name"] != func["name"] and arg in g["answers"]}
                for carrier in CARRIERS:
                    ids = model.encode(carrier)
                    pos = ids.shape[1] - 1
                    res = jspace.residuals(model, ids, layers)
                    for layer in layers:
                        s = res[layer][pos].norm().item()
                        for kind in ["jlens", "logit", "random"]:
                            u = direction(lv, layer, arg_tok, kind, gen)
                            v = direction(lv, layer, rel_tok, kind, gen)
                            row = {"category": cat["name"], "func": func["name"], "arg": arg,
                                   "answer": func["answers"][arg], "carrier": carrier, "layer": layer,
                                   "depth": layer / (model.n_layers - 1), "kind": kind}
                            row.update(score_pair(model, ids, layer, pos, s, u, v, ans, rivals,
                                                  frozen=(kind == "jlens")))
                            if kind == "jlens" and carrier == CARRIERS[0]:
                                row["readout_I"] = readout(tok, args.gloss_map, row.pop("_I"))
                            row.pop("_I", None)
                            rows.append(row)
        print(f"  composition: category {cat['name']} done ({len(rows)} rows)", flush=True)
    return {"rows": rows, "skipped": skipped, "layers": layers}


def score_pair(model, ids, layer, pos, s, u, v, ans, rivals, frozen):
    probe = PairProbe(model, ids, layer, pos, s, u, v)
    I, g_a = probe.interaction()
    g_b = probe.grad_b()
    out = {"rank_a": best_rank(g_a, ans), "rank_b": best_rank(g_b, ans),
           "rank_sum": best_rank(g_a + g_b, ans), "rank_I": best_rank(I, ans),
           "rank_negI": best_rank(-I, ans),
           "norm_I": centered(I).norm().item(), "norm_a": centered(g_a).norm().item(),
           "norm_b": centered(g_b).norm().item(), "_I": I}
    # identification among this arg's answers for the other relations
    out["ident_I"] = int(all(best_rank(I, ans) < best_rank(I, r) for r in rivals.values() if r))
    out["ident_sum"] = int(all(best_rank(g_a + g_b, ans) < best_rank(g_a + g_b, r) for r in rivals.values() if r))
    # finite interaction at intervention scale
    e = torch.tensor(FD_EPS, device=u.device)
    zero = torch.zeros_like(e)
    z = probe(torch.cat([zero[:1], e, e, zero]), torch.cat([zero[:1], e, zero, e]))
    z0, z_ab, z_a, z_b = z[0], z[1 : 1 + len(e)], z[1 + len(e) : 1 + 2 * len(e)], z[1 + 2 * len(e) :]
    for i, eps in enumerate(FD_EPS):
        d2 = z_ab[i] - z_a[i] - z_b[i] + z0
        out[f"rank_fd{eps:g}"] = best_rank(d2, ans)
        out[f"cos_fd{eps:g}_I"] = torch.nn.functional.cosine_similarity(centered(d2), centered(I) * eps * eps,
                                                                       dim=0).item()
        out[f"rank_joint{eps:g}"] = best_rank(z_ab[i] - z0, ans)
    if frozen:
        FROZEN["mode"] = "record"
        probe(torch.zeros(1, device=u.device), torch.zeros(1, device=u.device))
        FROZEN["mode"] = "use"
        try:
            I_f, _ = probe.interaction()
        finally:
            FROZEN["mode"], FROZEN["probs"] = None, {}
        out["rank_I_frozen"] = best_rank(I_f, ans)
        out["norm_I_frozen"] = centered(I_f).norm().item()
        out["cos_I_frozen"] = torch.nn.functional.cosine_similarity(centered(I), centered(I_f), dim=0).item()
    return out


# ----------------------------------------------------------------------------- test 2


@torch.no_grad()
def test_graph(model, tok, lens, lv, word_mask, args):
    with open(f"{EXP}/probe-swap.json") as f:
        items = json.load(f)["items"][: args.graph_prompts]
    layers = layers_at(model, lens, args.graph_depths)
    rng, gen = random.Random(0), torch.Generator(device="cuda").manual_seed(1)
    out = []
    for it in items:
        ids = model.encode(it["prompt"].rstrip())
        pos = ids.shape[1] - 1
        res = jspace.residuals(model, ids, layers)
        for layer in layers:
            h = res[layer][pos]
            s = h.norm().item()
            scores = lv.scores(layer, h[None])[0].masked_fill(~word_mask, float("-inf"))
            order = scores.argsort(descending=True)
            sets = {"active": [int(t) for t in order[: args.K]],
                    "inactive": [int(order[rng.randrange(5000, 50000)]) for _ in range(args.K)]}
            vecs = {name: [lv.vectors(layer, [t])[0] for t in toks] for name, toks in sets.items()}
            vecs["random"] = [direction(lv, layer, None, "random", gen) for _ in range(args.K)]
            entry = {"name": it["name"], "intermediate": it["intermediate"], "layer": layer,
                     "active_tokens": [tok.decode([t]) for t in sets["active"]]}
            inter_tok = jspace.primary_token(tok, it["intermediate"])
            entry["intermediate_in_active"] = inter_tok in sets["active"] if inter_tok is not None else None
            for name, vs in vecs.items():
                g = []
                for v in vs:
                    probe = PairProbe(model, ids, layer, pos, s, v, v)
                    g.append(probe.grad_a(0.0))
                strengths, top_pairs = [], []
                for i, j in itertools.combinations(range(len(vs)), 2):
                    I, _ = PairProbe(model, ids, layer, pos, s, vs[i], vs[j]).interaction()
                    n = (centered(I).norm() / (centered(g[i]).norm() * centered(g[j]).norm()).sqrt()).item()
                    strengths.append(n)
                    if name == "active":
                        top_pairs.append((n, i, j, I))
                entry[f"{name}_strength_mean"] = sum(strengths) / len(strengths)
                entry[f"{name}_strengths"] = strengths
                if name == "active":
                    top_pairs.sort(key=lambda x: -x[0])
                    entry["top_pairs"] = [
                        {"pair": [entry["active_tokens"][i], entry["active_tokens"][j]], "strength": n,
                         "readout": readout(tok, args.gloss_map, I, k=6)}
                        for n, i, j, I in top_pairs[:3]]
            out.append(entry)
        print(f"  graph: {it['name']} done", flush=True)
    return {"entries": out, "layers": layers, "K": args.K}


# ----------------------------------------------------------------------------- summary


def summarize(comp, graph):
    import statistics as st

    def med(x):
        x = [v for v in x if v is not None]
        return st.median(x) if x else float("nan")

    def frac(x, k):
        x = [v for v in x if v is not None]
        return sum(v <= k for v in x) / len(x) if x else float("nan")

    print("\n== Test 1: composition (answer rank; median, and fraction in top-10)")
    hdr = f"{'kind':>6} {'depth':>5} | {'A':>11} {'B':>11} {'A+B':>11} {'I':>11} {'fd.1':>11} {'fd.3':>11} | {'idI':>4} {'idSum':>5}"
    print(hdr)
    rows = comp["rows"]
    for kind in ["jlens", "logit", "random"]:
        for layer in comp["layers"]:
            rs = [r for r in rows if r["kind"] == kind and r["layer"] == layer]
            if not rs:
                continue
            cells = [f"{med([r[k] for r in rs]):>5.0f}/{frac([r[k] for r in rs], 10):.2f}"
                     for k in ["rank_a", "rank_b", "rank_sum", "rank_I", "rank_fd0.1", "rank_fd0.3"]]
            print(f"{kind:>6} {rs[0]['depth']:>5.2f} | " + " ".join(f"{c:>11}" for c in cells) +
                  f" | {sum(r['ident_I'] for r in rs) / len(rs):>4.2f} {sum(r['ident_sum'] for r in rs) / len(rs):>5.2f}")
    js = [r for r in rows if r["kind"] == "jlens"]
    print(f"jlens: frozen-attention I answer rank median {med([r['rank_I_frozen'] for r in js]):.0f} "
          f"(top-10 {frac([r['rank_I_frozen'] for r in js], 10):.2f}); |I_frozen|/|I| median "
          f"{med([r['norm_I_frozen'] / r['norm_I'] for r in js]):.2f}; cos(I, I_frozen) median "
          f"{med([r['cos_I_frozen'] for r in js]):.2f}; cos(fd0.1, I) median {med([r['cos_fd0.1_I'] for r in js]):.2f}")
    if graph:
        print("\n== Test 2: normalized interaction strength (mean over pairs; median over prompts)")
        for layer in graph["layers"]:
            es = [e for e in graph["entries"] if e["layer"] == layer]
            print(f"  layer {layer}: " + "  ".join(
                f"{n} {med([e[f'{n}_strength_mean'] for e in es]):.3f}" for n in ["active", "inactive", "random"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--lens", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--gloss", default="results/gloss/qwen3_gloss.json")
    parser.add_argument("--depths", type=float, nargs="+", default=[0.4, 0.5, 0.6, 0.7])
    parser.add_argument("--graph_depths", type=float, nargs="+", default=[0.5, 0.65])
    parser.add_argument("--graph_prompts", type=int, default=20)
    parser.add_argument("--K", type=int, default=10)
    parser.add_argument("--max_categories", type=int, default=None, help="for testing")
    parser.add_argument("--skip_graph", action="store_true")
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    tok, model, lens = load(args.model, args.lens)
    lv = jspace.LensVectors(model, lens)
    gidx = gloss_index(args.gloss)
    with open(args.gloss) as f:
        args.gloss_map = json.load(f)
    # sanity: the frozen-attention implementation matches eager when inactive
    ids = model.encode(CARRIERS[0])
    with torch.no_grad():
        a = jspace.final_logits(model, ids)
        FROZEN["mode"] = "record"
        jspace.final_logits(model, ids)
        FROZEN["mode"] = "use"
        b = jspace.final_logits(model, ids)
        FROZEN["mode"], FROZEN["probs"] = None, {}
    print(f"frozen-attention self-check: max |logit diff| = {(a - b).abs().max().item():.2e}")

    start = time.perf_counter()
    comp = test_composition(model, tok, lens, lv, gidx, args)
    print(f"[composition done in {time.perf_counter() - start:.0f}s]", flush=True)
    graph = None
    if not args.skip_graph:
        word_mask = _meaningful_token_mask(tok, lv.W_eff.shape[0], lv.W_eff.device)
        graph = test_graph(model, tok, lens, lv, word_mask, args)
        print(f"[graph done in {time.perf_counter() - start:.0f}s]", flush=True)
    with open(args.out, "w") as f:
        json.dump({"model": args.model, "lens": args.lens, "delta": DELTA, "carriers": CARRIERS,
                   "relation_words": RELATION_WORDS, "composition": comp, "graph": graph}, f)
    summarize(comp, graph)


if __name__ == "__main__":
    main()
