"""Compare fitted Jacobian lenses against a reference lens.

Three levels of agreement, each per layer:
  1. matrix:  relative Frobenius distance and cosine between J_l matrices;
  2. readout: on held-out WikiText, top-1 agreement, top-10 overlap, and
     KL(ref || lens) between lens next-token distributions;
  3. evals:   pass@k on the six jlens lens-eval sets (min-over-layers rank of
     each intermediate), with the logit lens as a baseline.
"""

import argparse
import json
import os
import re
import time

import jlens
import torch
import transformers
from jlens.examples import load_wikitext_prompts
from jlens.hooks import ActivationRecorder
from jlens.lens import JacobianLens

EVAL_DIR = "external/jacobian-lens/data/evaluations"
EVAL_SETS = ["multihop", "multilingual", "poetry", "order-ops", "association", "typo"]
KS = [1, 5, 10, 25]

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
         "eighteen", "nineteen"]
_TENS = ["_", "_", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
OPS = {
    "addition": ["+", "add", "addition", "plus", "sum"],
    "subtraction": ["-", "minus", "subtract", "subtraction", "difference"],
    "multiplication": ["*", "×", "times", "multiply", "multiplication", "product"],
    "division": ["/", "÷", "divide", "division", "divided"],
}


def number_word(n):
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else "-" + _ONES[n % 10])
    return None


def synonyms(word, eval_set):
    """Surface forms that count as a hit for ``word``. For order-ops, numbers map
    to digit + word forms and operations to symbol + word forms."""
    forms = [word]
    if eval_set == "order-ops":
        if re.fullmatch(r"-?\d+", word):
            w = number_word(abs(int(word))) if abs(int(word)) < 100 else None
            if w:
                forms.append(w)
        elif word in OPS:
            forms = OPS[word]
    return forms


def single_token_ids(tok, forms):
    ids = set()
    for form in forms:
        for variant in {form, form.lower(), form.capitalize()}:
            for text in (variant, " " + variant):
                enc = tok.encode(text, add_special_tokens=False)
                if len(enc) == 1:
                    ids.add(enc[0])
    return sorted(ids)


def load_gloss_index(path):
    """Inverted gloss index: lower-case English term -> token ids whose gloss is
    that term (or lists it among comma/slash-separated alternatives)."""
    with open(path) as f:
        gloss = json.load(f)
    index: dict[str, set[int]] = {}
    for tid, g in gloss.items():
        for term in re.split(r"[,/;]", g):
            term = term.strip()
            if term and term != "?":
                index.setdefault(term, set()).add(int(tid))
    return index


def gloss_ids(index, forms):
    ids = set()
    for form in forms:
        ids |= index.get(form.lower(), set())
    return ids


def readout_position(eval_set, input_ids, tok):
    if eval_set == "poetry":
        for pos in range(input_ids.shape[1] - 1, -1, -1):
            if "\n" in tok.decode([input_ids[0, pos]]):
                return pos
        raise ValueError("no newline in poetry prompt")
    return input_ids.shape[1] - 1


def residuals(model, input_ids, layers):
    """Residuals at ``layers`` stacked as [n_layers, seq_len, d_model] fp32."""
    with torch.no_grad(), ActivationRecorder(model.layers, at=layers) as rec:
        model.forward(input_ids)
        return torch.stack([rec.activations[l][0].detach().float() for l in layers])


def lens_logits(model, J, h):
    """Lens logits for stacked residuals ``h`` [n_layers, ..., d] with stacked
    ``J`` [n_layers, d, d]; ``J`` None means logit lens."""
    x = h if J is None else torch.einsum("lij,l...j->l...i", J, h)
    return model.unembed(x).float()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--ref", required=True)
    parser.add_argument("--lenses", nargs="*", default=[])
    parser.add_argument("--heldout_offset", type=int, default=1000)
    parser.add_argument("--heldout_n", type=int, default=30)
    parser.add_argument("--out", required=True)
    parser.add_argument("--gloss", default=None,
                        help="results/gloss/qwen3_gloss.json: also count non-English tokens whose gloss matches")
    args = parser.parse_args()

    hf = transformers.AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda()
    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    model = jlens.from_hf(hf, tok)

    names = ["ref"] + [os.path.splitext(os.path.basename(p))[0] for p in args.lenses]
    loaded = [JacobianLens.load(p) for p in [args.ref, *args.lenses]]
    layers = loaded[0].source_layers
    Js = {n: torch.stack([L.jacobians[l] for l in layers]).cuda() for n, L in zip(names, loaded, strict=True)}
    Js["logit"] = None
    others = names[1:] + ["logit"]
    results = {"names": names, "layers": layers, "n_layers": model.n_layers, "gloss": args.gloss}
    gindex = load_gloss_index(args.gloss) if args.gloss else None
    timer = time.perf_counter()

    # 1. matrix-level agreement
    results["matrix"] = {}
    for n in names[1:]:
        rows = []
        for i in range(len(layers)):
            a, b = Js[n][i], Js["ref"][i]
            rows.append({
                "rel_fro": ((a - b).norm() / b.norm()).item(),
                "cos": (a.flatten() @ b.flatten() / (a.norm() * b.norm())).item(),
            })
        results["matrix"][n] = rows
    print(f"[{time.perf_counter() - timer:.0f}s] matrix metrics done")

    # 2. readout agreement on held-out WikiText (positions past the attention sinks)
    texts = load_wikitext_prompts(args.heldout_offset + args.heldout_n)[args.heldout_offset:]
    print(f"[{time.perf_counter() - timer:.0f}s] loaded {len(texts)} held-out texts")
    sums = {n: torch.zeros(3, len(layers), device="cuda") for n in others}  # top1, top10, kl
    n_pos = 0
    for text in texts:
        ids = model.encode(text[:2000], max_length=128)
        res = residuals(model, ids, layers)[:, 16 : ids.shape[1] - 1]
        n_pos += res.shape[1]
        for i in range(len(layers)):  # per layer to bound the [pos, vocab] memory
            h = res[i : i + 1]
            ref = lens_logits(model, Js["ref"][i : i + 1], h)[0]
            ref_lp = ref.log_softmax(-1)
            ref_top1, ref_top10 = ref.argmax(-1), ref.topk(10).indices
            for n in others:
                J = None if Js[n] is None else Js[n][i : i + 1]
                other = lens_logits(model, J, h)[0]
                top10 = other.topk(10).indices
                sums[n][0, i] += (other.argmax(-1) == ref_top1).sum()
                sums[n][1, i] += (top10[:, :, None] == ref_top10[:, None, :]).any(-1).float().mean(-1).sum()
                sums[n][2, i] += (ref_lp.exp() * (ref_lp - other.log_softmax(-1))).sum()
    results["readout"] = {
        n: [{"top1": t1, "top10": t10, "kl": kl} for t1, t10, kl in (sums[n] / n_pos).T.tolist()]
        for n in others
    }
    results["readout_n_positions"] = n_pos
    print(f"[{time.perf_counter() - timer:.0f}s] readout metrics done ({n_pos} positions)")

    # 3. lens-eval pass@k (min over layers of each intermediate's best rank), over
    # all layers and over layers <= 90% depth (excludes the near-output layers
    # where the logit lens already works)
    band = [i for i, l in enumerate(layers) if l / (model.n_layers - 1) <= 0.9]
    results["band_layers"] = [layers[i] for i in band]
    results["evals"] = {}
    for eval_set in EVAL_SETS:
        with open(f"{EVAL_DIR}/lens-eval-{eval_set}.json") as f:
            items = json.load(f)["items"]
        hits = {n: {k: 0.0 for k in KS} for n in names + ["logit"]}
        hits_band = {n: {k: 0.0 for k in KS} for n in names + ["logit"]}
        n_items, n_skipped = 0, 0
        for item in items:
            targets = []
            for w in item["intermediates"]:
                forms = synonyms(w, eval_set)
                ids = set(single_token_ids(tok, forms))
                if gindex is not None:
                    ids |= gloss_ids(gindex, forms)
                targets.append(sorted(ids))
            targets = [t for t in targets if t]
            if not targets:
                n_skipped += 1
                continue
            ids = model.encode(item["prompt"])
            pos = readout_position(eval_set, ids, tok)
            res = residuals(model, ids, layers)[:, pos]  # [n_layers, d]
            n_items += 1
            for n in names + ["logit"]:
                logits = lens_logits(model, Js[n], res)  # [n_layers, vocab]
                ranks = torch.stack([
                    (logits > logits[:, t].max(-1, keepdim=True).values).sum(-1) + 1
                    for t in targets
                ])  # [n_targets, n_layers]
                best = ranks.min(-1).values.tolist()
                best_band = ranks[:, band].min(-1).values.tolist()
                for k in KS:
                    hits[n][k] += sum(r <= k for r in best) / len(best)
                    hits_band[n][k] += sum(r <= k for r in best_band) / len(best_band)
        results["evals"][eval_set] = {
            "n_items": n_items, "n_skipped": n_skipped,
            "pass_at_k": {n: {k: hits[n][k] / n_items for k in KS} for n in hits},
            "pass_at_k_band": {n: {k: hits_band[n][k] / n_items for k in KS} for n in hits},
        }
        print(f"[{time.perf_counter() - timer:.0f}s] eval {eval_set} done")

    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)

    # summary
    mid = [l for l in layers if 0.35 <= l / (model.n_layers - 1) <= 0.9]
    print(f"\n{'lens':>12} | mean over layers {mid[0]}-{mid[-1]} (~35-90% depth)")
    print(f"{'':>12} | {'rel_fro':>7} {'cos':>6} | {'top1':>5} {'top10':>5} {'KL':>6}")

    def avg(rows, key):
        return sum(rows[layers.index(l)][key] for l in mid) / len(mid)

    for n in others:
        m = results["matrix"].get(n)
        r = results["readout"][n]
        mat = f"{avg(m, 'rel_fro'):>7.3f} {avg(m, 'cos'):>6.3f}" if m else f"{'-':>7} {'-':>6}"
        print(f"{n:>12} | {mat} | {avg(r, 'top1'):>5.3f} {avg(r, 'top10'):>5.3f} {avg(r, 'kl'):>6.3f}")
    for key, label in [("pass_at_k", "all layers"), ("pass_at_k_band", "layers <= 90% depth")]:
        print(f"\npass@10 by eval set ({label})")
        print(f"{'lens':>12} | " + " ".join(f"{e[:10]:>10}" for e in EVAL_SETS))
        for n in names + ["logit"]:
            print(f"{n:>12} | " + " ".join(f"{results['evals'][e][key][n][10]:>10.3f}" for e in EVAL_SETS))
    print("items (skipped): " + ", ".join(
        f"{e} {results['evals'][e]['n_items']}({results['evals'][e]['n_skipped']})" for e in EVAL_SETS))


if __name__ == "__main__":
    main()
