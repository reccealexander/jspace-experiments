# Q01 STATUS (2026-11-28)

## Summary

The infrastructure is built and tested on CPU, and an end-to-end CPU dry run on real
Qwen3-0.6B finished (DONE). No GPU jobs have run. Next: the orchestrator queues
`q01.smoke`, then `q01.main_8b` and `q01.main_1.7b`.

## Built

- `src/q01/tape.py`, `model.py`: a patched Qwen3 forward in which each of the 7
  nonlinear primitives (RMSNorm, QK-norm, q k^T, softmax, p v, SwiGLU, final norm) can run
  exactly or as its tangent plane at the clean point. It also supports frozen attention
  patterns and capture of forward-mode tangents and adjoints.
- `src/q01/interact.py`: the full-vocab mixed partial by nested `torch.func.jvp`. Also:
  - Phase 1a's CD-of-double-vjp
  - reverse-over-reverse on a scalar
  - the finite 2x2 interaction
  - the exact route decomposition (attn_qk, attn_pv, mlp, norm)
- `src/q01/attribution.py`: closed-form second-order-adjoint attribution per op, layer,
  head and query position.
- `src/q01/directions.py`, `data.py`, `heads.py`, `metrics.py`. They provide J-lens,
  logit, Sigma-matched and isotropic directions; the prompt families F1/F2/F3 with
  token positions; the OV broadcast heads; and the statistics.
- `src/run.py`, a resumable runner, and `src/analyze.py`, which produces summaries and
  applies the pre-registered decision rule.
- `configs/`: smoke, main_8b, main_1.7b, followup_4b, dryrun_cpu. Smoke and main differ
  only in model and size.
- `jobs.json`, which passes validation:
  `OK projects/q01_cross_position_composition/jobs.json: 4 jobs, 9.4 GPU-h in main`

## Tested

`projects/_infra/cpu_run.sh 4 python -m pytest projects/q01_cross_position_composition/tests -v`
on the Spark, CPU:

```
============================= 20 passed in 32.70s ==============================
```

What the tests cover (tiny random-init Qwen3: 3 layers, hidden size 64, GQA 4/2 heads,
fp64):

- **The patched forward matches the HF Qwen3 logits** (fp32, 1e-4).
- **The cross-position mixed partial matches fp64 central finite differences** to a
  relative error below 1e-5. This holds for 4 configurations:
  - cross-position at the same layer
  - same-site
  - cross-position *and* cross-layer
  - one site at the readout position

  This is possible because our attention op runs the softmax in fp64. HF eager runs it
  in fp32, which is why CONVENTIONS.md warns against FD.
- **Nested-jvp, Phase 1a CD (delta = 1e-4) and reverse-over-reverse agree** (<1e-6;
  scalar to 1e-9).
- **The route decomposition sums exactly to I** (<1e-9), and each route is nonzero.
  With all ops linearized, I = 0, and the clean point and the first derivative are
  preserved.
- **The attribution total equals the exact rev-over-rev value** (1e-8). The per-group
  attribution equals c . I_route for every route, and the per-head and per-position
  splits sum to the group totals.
- **Structural checks.** A perturbation after the last block at a non-readout position
  has I = 0 exactly. The finite interaction scales as eps^2.
- **Directions.** The J-lens and logit vectors and the lens ranking match
  `jspace.LensVectors`. The Sigma sampler has the right covariance and drops the
  massive dims.
- **Data.** The F1, F2 and F3 token positions decode to the intended words with the real
  Qwen3 tokenizer, for all 128 F1 prompts and at least 85 of the 90 F2 items.
- **End to end.** The full runner on a tiny random Qwen3 with the real tokenizer and a
  random lens produces all output files. A resume adds no rows.

## CPU dry run on Qwen3-0.6B

Run: `results/dryrun_cpu/`, real model, our n=466 lens, 4 GB light slot, 16 rows, about 40 min.

Numerics on the real model (fp32):

| check | result |
|---|---|
| nested-jvp vs rev-over-rev (`c . I`), relative error | median 2e-5 to 1e-4, max 1.3e-4 |
| route additivity, relative error | 2e-6 to 5e-6 |
| attribution sum vs `c . I` | 1e-7 to 1e-4 relative |

CPU timings per call (`timings.json`):

| call | time |
|---|---|
| mixed partial with first derivatives | 3.7 s |
| route decomposition (4 nested jvps) | 12.0 s |
| frozen | 2.6 s |
| rev-rev | 1.2 s |
| attribution | 3.0 s |
| finite | 0.9 s |

That is about 147 s per (item, layer) row, roughly 160 forward-equivalents. The route
decomposition is about 55% of it.

- **Broadcast heads, 0.6B, top 1%**: L18 H12 (gain 2.13x random) and L15 H8 (1.79x).
- **Science results.** These are not meaningful at n = 1-2 items and on 0.6B, which
  fails the two-hop items. For the record, the decision rule ran and printed
  "NULL, UNINFORMATIVE".
- **Observed in passing.** For F2 the pv attribution sits at the readout position, as
  expected from causality: the relation word precedes the bridge site. In F3, `score@T`
  is the largest single site for bound, unbound and match.

## Pending

1. `q01.smoke` on GPU (0.2 h): measures s/row on the GB10. If it is more than 2x the PLAN
   estimate, restrict `decompose_kinds` to `jx`, `dx`, `jsT` and the F3 binding kinds.
2. `q01.main_8b` (7.0 h est.) and `q01.main_1.7b` (2.4 h est.). Stage 1 is 9.4 GPU-h.
3. Analysis: `src/analyze.py` writes `SUMMARY.txt` and `summary.json` automatically,
   including the P2c head-enrichment test (hypergeometric, top attributed heads vs. the
   top 5% of OV broadcast heads).

## Blockers

None. No packages, downloads or shared-code changes are needed.
