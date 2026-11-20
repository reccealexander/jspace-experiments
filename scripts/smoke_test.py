"""Phase 0.2 smoke test: load Qwen3-1.7B with its Neuronpedia J-lens, check the
jlens adapter against the HF model's own logits, and compare J-lens vs logit-lens
readouts on the walkthrough's two-hop prompt."""

import argparse

import jlens
import torch
import transformers

LENS_PATH = "lenses/neuronpedia/qwen3-1.7b/jlens/Salesforce-wikitext/Qwen3-1.7B_jacobian_lens.pt"
PROMPT = "Fact: The currency used in the country shaped like a boot is"
TRACKED = {"Italy": [" Italy", "Italy", " Italian"], "euro": [" euro", " Euro", "euro"]}


def variant_ids(tok, variants):
    ids = set()
    for v in variants:
        enc = tok.encode(v, add_special_tokens=False)
        if len(enc) == 1:
            ids.add(enc[0])
    return sorted(ids)


def best_rank(logits, ids):
    """Best (min) 1-indexed rank among the given token ids."""
    order = logits.argsort(descending=True)
    ranks = torch.empty_like(order)
    ranks[order] = torch.arange(1, len(order) + 1)
    return int(ranks[ids].min())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--lens", default=LENS_PATH)
    parser.add_argument("--positions", type=int, nargs="+", default=[-2])
    args = parser.parse_args()

    hf = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16
    ).cuda()
    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    model = jlens.from_hf(hf, tok)
    lens = jlens.JacobianLens.load(args.lens)
    print(model, "\n", lens)

    input_ids = model.encode(PROMPT)
    print("tokens:", [tok.decode([t]) for t in input_ids[0]])

    # Adapter check: jlens unembed(final residual) should equal HF's own logits.
    with torch.no_grad():
        hf_logits = hf(input_ids=input_ids).logits[0].float().cpu()
    _, model_logits, _ = lens.apply(model, PROMPT, layers=[lens.source_layers[-1]])
    err = (hf_logits - model_logits).abs().max().item()
    print(f"adapter check: max |HF logits - jlens model logits| = {err:.3e}")

    tracked_ids = {k: variant_ids(tok, v) for k, v in TRACKED.items()}
    print("tracked token ids:", {k: [tok.decode([i]) for i in v] for k, v in tracked_ids.items()})

    with torch.no_grad():
        gen = hf.generate(input_ids, max_new_tokens=8, do_sample=False)
    print("greedy continuation:", repr(tok.decode(gen[0, input_ids.shape[1]:])))
    for pos in args.positions:
        readout(model, lens, tok, input_ids, tracked_ids, pos)
    print("model next-token top-5 (final position):", [tok.decode([t]) for t in model_logits[-1].topk(5).indices])


def readout(model, lens, tok, input_ids, tracked_ids, pos):
    jl, _, _ = lens.apply(model, PROMPT, positions=[pos])
    ll, _, _ = lens.apply(model, PROMPT, positions=[pos], use_jacobian=False)

    def top(logits, k=5):
        return [tok.decode([t]) for t in logits.topk(k).indices]

    print(f"\nreadout at position {pos} ({tok.decode([input_ids[0, pos]])!r})")
    print(f"{'layer':>5} {'depth%':>6} | {'J rank It/eu':>12} | {'LL rank It/eu':>13} | J-lens top-5  ||  logit-lens top-5")
    for layer in lens.source_layers:
        depth = round(100 * layer / (model.n_layers - 1))
        jr = [best_rank(jl[layer][0], ids) for ids in tracked_ids.values()]
        lr = [best_rank(ll[layer][0], ids) for ids in tracked_ids.values()]
        print(
            f"{layer:>5} {depth:>6} | {jr[0]:>5}/{jr[1]:<6} | {lr[0]:>6}/{lr[1]:<6} | "
            f"{top(jl[layer][0])}  ||  {top(ll[layer][0])}"
        )


if __name__ == "__main__":
    main()
