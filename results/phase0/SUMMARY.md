# Phase 0 summary (2026-11-20)

Goal: confirm that the J-lens pipeline works on open models and that Qwen3 has a
causally usable J-space, before building Phase 1 (second-order structure) and
Phase 2 (distillation) on it. Conventions are in `CONVENTIONS.md`.

## Verdict

**Gate passed for all four Qwen3 sizes.** Clamped coordinate swaps along J-lens
directions redirect two-hop and flexible-generalization answers far above a
mismatched-target control, and far above swaps along logit-lens (`W_U`)
directions. **Qwen3-8B and 4B are the primary models.** 1.7B is a cheap stand-in
for iterating; 0.6B only for flexible generalization (8 of 88 two-hop items
correct at baseline).

## 0.1-0.2 Setup and smoke test

- DGX Spark (GB10, sm_121 through sm_120 kernels), torch 2.14.1+cu130,
  transformers 5.23, jlens at 581d398. The jlens adapter's logits match HF
  exactly.
- On "currency of the country shaped like a boot", 4B and 8B read out Italy at
  J-lens rank 1 around 69-74% depth, then euro. 1.7B never surfaces Italy but
  still answers "euro" (`NOTES.md`).

## 0.3 Lens fitting (`compare_qwen3-1.7b.txt`)

Our Qwen3-1.7B fit compared with Neuronpedia's, mean over layers at 35-90% depth:

| prompts | matrix cos | top-1 readout agreement | top-10 overlap | KL(ref‖ours) |
|---|---|---|---|---|
| 10 | 0.943 | 0.64 | 0.70 | 0.55 |
| 50 | 0.988 | 0.81 | 0.85 | 0.11 |
| 100 | 0.992 | 0.84 | 0.88 | 0.075 |
| 466 | 0.996 | 0.89 | 0.91 | 0.043 |
| logit lens | - | 0.20 | 0.23 | 6.2 |

Cost on the Spark: 17 s per prompt for 1.7B with `torch.compile` (2.9 h for
466 prompts), and about 8.5 s per prompt for 0.6B. Neuronpedia's B200 took 1.5 s
per prompt. For 4B and above use Neuronpedia's lenses; fit our own only for
models without one (for example distilled students).

## 0.5 Replication

### Causal swaps (`*/swaps.json`; clamped, depth 0.38-0.70, Wilson 95% CI)

| Qwen3 | two-hop α=2 | control | flexible α=2 | control | logit-lens dirs α=1 (two-hop / flex) | parrot |
|---|---|---|---|---|---|---|
| 0.6B (n=8 / 51) | 0.25 [0.07, 0.59] | 0.00 | 0.59 [0.45, 0.71] | 0.04 | 0.00 / 0.04 | 0.00 |
| 1.7B (n=28 / 75) | 0.46 [0.30, 0.64] | 0.07 | 0.49 [0.38, 0.60] | 0.01 | 0.04 / 0.01 | 0.00 |
| 4B (n=53 / 90) | 0.45 [0.33, 0.59] | 0.06 | 0.39 [0.29, 0.49] | 0.02 | 0.08 / 0.01 | ≤0.03 |
| 8B (n=54 / 93) | 0.50 [0.37, 0.63] | 0.02 | 0.52 [0.42, 0.62] | 0.08 | 0.11 / 0.03 | ≤0.06 |

n is the number of items the model answers correctly at baseline; success is
counted over those. The paper reports 54-70% two-hop on Claude 4.5 models, and
101/192 flexible at α=2.

Two protocol findings (details in CONVENTIONS.md):

1. **The naive per-layer swap is broken across many layers.** It undoes itself
   at α=1 and compounds at α=2: 0/53 two-hop successes on 4B, with the model
   outputting the injected token. Clamping coordinates to the swapped clean-run
   values fixes it.
2. **Swapping into the late band (up to 92% depth) causes parroting**: the
   model emits the injected token itself, 26-47% of trials at α=2. The window
   0.38-0.70 keeps parroting at 6% or below.

**Verbal report is inconclusive.** With the chat template, J-lens α=2 success
is 0.17, 0.17, 0.26 and 0.10 (0.6B to 8B), against 0.03-0.12 for logit-lens
directions. Many first answer tokens are fragments ("P" for Piano), so the
source vector is a fragment's, and the raw Q/A prompt format fails on small
models. This needs a better prompt and answer design before it means anything.

### Readout quality (`lenseval_*.txt`, `compare_qwen3-*.txt`), pass@10, min over layers

| | multihop | multilingual | order-ops | typo |
|---|---|---|---|---|
| 0.6B J / logit | 0.49 / 0.43 | 0.36 / 0.22 | 0.40 / 0.51 | 0.74 / 0.48 |
| 1.7B J / logit | 0.45 / 0.43 | 0.44 / 0.45 | 0.37 / 0.33 | 0.56 / 0.59 |
| 4B J / logit | 0.54 / 0.48 | 0.40 / 0.48 | 0.52 / 0.50 | 0.32 / 0.75 |
| 8B J / logit | 0.52 / 0.52 | 0.42 / 0.44 | 0.32 / 0.48 | 0.21 / 0.59 |

Poetry and association are about 0 for both lenses at every size.

**Dissociation:** on Qwen3 the J-lens is *not* a better readout than the logit
lens on these evals, and it is much worse on typos at 4B and 8B. Yet its
directions are much better causal handles. One known bias: scoring counts
English tokens only, while Qwen J-lens readouts are often Chinese (意大利,
欧元). The repo's `qwen_gloss` file covers the Qwen3.5 vocabulary, not Qwen3.
A Qwen3 gloss is needed before concluding anything about readout quality.

### Layer structure (`*/band.json`) and ignition (`*/ignition.json`)

- The J-lens is a worse next-token predictor than the logit lens at every layer,
  for every size. The paper reports the same.
- Raw CKA and effective dimensionality are dominated by massive-activation
  dimensions (raw effective dimension about 1.2 in 8B from L16), so the block
  split uses standardized CKA. Middle blocks: L7-13 (0.6B, 1.7B), L9-22 (4B),
  L16-22 (8B). This is only a rough diagnostic; it does not reproduce the paper's
  clean three-block picture.
- **Ignition-like sharpening** in 4B and 8B. The 10-90% transition width of the
  A/B readout under embedding blending falls below 0.1 at **L10 (29% depth)**,
  narrows to 0.012-0.016 at **L30 (86%)**, and relaxes in the last 3 layers.
  1.7B sharpens late (74%). 0.6B never sharpens below 0.1. The paper puts the
  onset at about 38%.

## 0.7 Second-order numerics (`second_order_check.txt`)

- Reverse-over-reverse autograd in fp32 (eager attention, or SDPA forced onto its
  math backend) matches fp64 to about 3e-5 relative error, at about 0.2-0.5 s per
  mixed partial on 0.6B. Use this for Phase 1.
- Forward-over-forward is unsupported (`silu_backward`), and default SDPA has no
  double backward.
- Finite differences are unreliable even in fp64, because the eager softmax runs
  in fp32.
- At a perturbation of 10% of the residual norm, the FD second derivative
  (+0.007) disagrees with the exact one (-0.055), so the response is noticeably
  non-quadratic at that scale. This is a first data point for Phase 1c.

## Open items carried forward

1. Build a Qwen3 multilingual gloss (Qwen3-8B translating CJK vocab tokens), then
   rescore readout evals and the lens-quality comparison.
2. Redesign verbal report: single-token candidates only, and swap at the answer
   position.
3. Capacity and occupancy (0.5, optional) were not run. `jspace.nn_omp` is
   implemented and tested, so this is ready when needed.
4. Phase 1 should start with 1c (linearity radius), using the 0.7 tooling on
   Qwen3-4B and 8B in fp32 eager (8B fp32 is 32 GB, which fits).
