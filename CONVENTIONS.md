# Conventions

Fixed choices that every experiment and cross-model comparison depends on. Change
them only deliberately, and record the change here.

## Lens fitting (jlens defaults, pinned at submodule commit 581d398)

- **Target layer**: output of the final block (`target_layer=-1`), *before* the
  final norm. The paper's appendix mentions a penultimate-layer default; the
  released code and all Neuronpedia lenses use the final block, and so do we.
- **Estimator**: for each prompt, a one-hot cotangent at every valid target
  position at once, so the source-position gradient is the **sum** over target
  positions `t' >= t`; then the **mean** over source positions; then the mean over
  prompts. The scale of `J` therefore grows with sequence length; it is fixed by
  `max_seq_len=128`. Never compare `J` magnitudes across lenses fitted with a
  different `max_seq_len`.
- **Valid positions**: positions 16 .. T-2 (the first 16 are attention sinks, and
  the last has no next-token target).
- **Corpus**: WikiText-103 train, records of at least 600 characters, truncated to
  2000 characters, 128 tokens. bf16 model weights, fp32 accumulation.
- **Prompt count**: Neuronpedia stops when the running mean changes by less than
  0.2% per prompt (466 prompts for Qwen3-1.7B). Our fits use 466 prompts, unless
  0.3's convergence curve justifies fewer.

## Readout and lens vectors

- **Readout**: `lm_head(final_norm(J_l h))`, which is what `JacobianLens.apply` does.
- **J-lens vector** for token `w` at layer `l`: `u_{w,l} = J_l^T (g * W_U[w])`, where
  `g = final_norm(1)` is the RMSNorm gain. Ranking tokens by `u . h` reproduces
  the lens ranking exactly (tested in `tests/test_jspace.py`). Interventions use
  unit-normalized `u`.
- **Logit-lens baseline vectors**: `g * W_U[w]` (that is, `J = I`), unit-normalized.
- **Token for a word**: `" word"` if it is a single token, otherwise `"word"`
  (`jspace.primary_token`). Scoring a next-token prediction uses the first token of
  any surface variant (with or without a leading space, lower or Capitalized;
  `jspace.first_token_ids`).
- **Qwen multilingual readouts**: Qwen lenses often read out Chinese tokens (意大利
  for Italy). English-only scoring understates hits. Experiments that score lens
  readouts should state whether they include non-English synonyms.

## Depth and the workspace band

- **Depth** of source layer `l` is `l / (n_layers - 1)`, which gives the paper's 0-100
  scale when multiplied by 100.
- **Readout band**: depth 0.38-0.92 (the paper's workspace band), used for
  "is X in the J-space" readouts, ablations and ignition thresholds.
- **Swap window**: depth 0.38-0.70 (see Interventions).
- The per-model CKA block structure and ignition profile from 0.5 are recorded
  below as diagnostics. CKA is computed on per-dimension standardized
  activations, because massive-activation dimensions dominate raw CKA (raw
  effective dimensionality is about 1.2 in Qwen3-8B from layer 16 on).

| model | lens | n_layers | readout band (0.38-0.92) | swap window (0.38-0.70) | std-CKA middle block | ignition: width < 0.1 from / sharpest |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | ours, n=466 | 28 | L11-L24 | L11-L18 | L7-L13 | never / L23 (85%), width 0.11 |
| Qwen3-1.7B | Neuronpedia | 28 | L11-L24 | L11-L18 | L7-L13 | L20 (74%) / L24 (89%), 0.058 |
| Qwen3-4B | Neuronpedia | 36 | L14-L32 | L14-L24 | L9-L22 | L10 (29%) / L30 (86%), 0.016 |
| Qwen3-8B | Neuronpedia | 36 | L14-L32 | L14-L24 | L16-L22 | L10 (29%) / L30 (86%), 0.012 |

"Width" is the mean alpha range over which the J-lens reciprocal-rank share of A
moves from 0.1 to 0.9 when the country embedding is blended
`alpha*A + (1-alpha)*B` (16 pairs x 40 carriers).

## Interventions

- Applied at **block outputs** (the residual after block `l`), through forward hooks
  (`jspace.residual_edits`).
- **Swap (clamped)**: `V = [v_s v_t]` (unit lens vectors). At each layer, set the
  two coordinates to the *clean-run* coordinates swapped:
  `c* = c_clean + alpha (sigma(c_clean) - c_clean)`, `h <- h + V (c* - V^+ h)`
  (`jspace.swap_clamped`). It is applied at every prompt position except 0 (the
  attention sink), over the **swap window, depth 0.38-0.70**, with `alpha` in {1, 2}.
  - Why clamped: the naive per-layer swap `h + alpha V (sigma(c) - c)`,
    recomputed from the already-edited residual, undoes itself at alpha=1 (an even
    number of layers cancels) and compounds at alpha=2 (the coordinate difference
    grows about 3x per layer). On Qwen3-4B, naive alpha=2 gave 0/53 two-hop
    successes, with the model outputting the injected token itself.
  - Why 0.38-0.70 and not 0.92: swapping into the late band writes the target
    token directly into the output ("parroting": 26-47% at 0.38-0.92, alpha=2,
    against 2-3% at 0.38-0.70). Two-hop success at alpha=2 on Qwen3-4B was 0.45
    at 0.38-0.70 and 0.30 at 0.38-0.92 (`results/phase0/qwen3-4b/windowdiag_*`).
  - Vocab-centering the lens vectors and skipping position 0 made no
    measurable difference (`swapdiag`). We keep raw vectors and skip=1.
  - Always report the **parrot rate** (output is the injected token) and the
    mismatched-target **control**.
- **Steer**: `h <- h + alpha * mean_resid_norm_l * u_hat` (repo convention).
- **Ablate**: project out the span of the top-k lens vectors at each position.
  Clean top-10 output tokens are excluded from the ablation.
- **Controls**: for a swap, a mismatched target (another item's swap target, from a
  different category); report success and kept-answer rates for both.
  For ablation and steering, use matched-norm random directions.

## Decomposition

- `jspace.nn_omp`: greedy non-negative OMP over the unit dictionary with batched
  projected-gradient NNLS, up to `k` atoms. It reports both the **cone residual**
  (non-negative fit) and the **span residual** (orthogonal projection onto the
  same support, the paper's `d_F`). State `k` and any token mask.

## Numerics for second-order work (Phase 1)

From `results/phase0/second_order_check.txt` (Qwen3-0.6B, mixed partial of a
logit with respect to two J-lens directions at mid depth):

- **Use reverse-over-reverse autograd** (`autograd.grad(..., create_graph=True)`
  twice) in **fp32** with **eager attention**, or with SDPA forced onto its math
  backend (`sdpa_kernel(SDPBackend.MATH)`). Relative error against fp64 is
  2.4e-5 (eager) and 3.4e-5 (SDPA math). It takes about 0.2-0.5 s per mixed
  partial on 0.6B.
- Default SDPA (the efficient kernel) has no double backward. Forward-over-forward
  (`torch.func` jvp-of-jvp) fails because `silu_backward` has no forward-mode AD.
- **Do not use finite differences for second derivatives**, even in fp64: HF
  eager attention computes the softmax in fp32, which adds about 1e-7 noise, so
  central differences in d^2 are only within 4-9% at eps = 0.01 x residual norm,
  and blow up at smaller eps.
- At eps = 0.1 x residual norm, the FD estimate (+0.007) disagrees with the exact
  value (-0.055), so third- and higher-order terms already matter at
  perturbations of 10% of the residual norm. This bears on the linearity-radius
  experiment (Phase 1c).
