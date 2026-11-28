# Q08 status (2026-11-28)

**Phase:** infrastructure complete and CPU-tested. No GPU used. Waiting for the
orchestrator to queue `q08.smoke`.

## Done

- **Literature and scoop check** (PLAN.md §1). Not scooped. The closest work is
  2605.11739 (weights only, RKL only) and 2610.09639 (weight-norm depth profile,
  FKL vs RKL, no activations). What the Qwen3 report says about its distillation
  recipe, and what it leaves out, is pinned down in PLAN.md §1.
- **Preliminary checks** (CPU, on the Spark; `results/prelim/`):
  - `base_probe.log`: in Qwen3-0.6B-Base every ChatML/think token has the
    identical untrained-init embedding norm (0.350), and the chat template makes
    the Base model degenerate. The student therefore uses a plain
    `Question:/Answer:` format, with a TokenBridge to the teacher's chat format.
  - `lens_noise.json`, `lens_noise_paired.json`: unpaired n=100 lens refits differ
    by 1−CKA up to 0.11 (1.7B, layers 4–8). Paired (same 100 prompts) is within
    0.008 of n=466. So all lenses are fitted on the same first-100 prompts, and
    the existing Qwen3-0.6B/1.7B/1.7B-Base `lens_n100.pt` use the same prompts
    (`cmp` of `prompts.json`: identical) and are reused.
  - Lens fit timing: Qwen3-0.6B 11.4 s/prompt, so 0.32 h at n=100 (from
    `lenses/ours/qwen3-0.6b/timings.json`).
  - `release_weight_deltas.json`: in weight space the Base→released change peaks at
    **mid-depth** for 0.6B, 1.7B and 4B. The 0.6B MLP goes 0.077 (L0) → 0.168
    (L14–15) → 0.117 (L27). Phase 2's late-layer J-geometry shift is therefore not
    where the weights moved most (PLAN.md §1 item 3).
  - `cpu_check_real.json`: a real-size CPU check of lens geometry, Procrustes,
    grafting and fixed-frame measures on Qwen3-0.6B-Base → Qwen3-0.6B. **Still
    queued** behind other projects in the shared heavy CPU slot when this was
    written. The log will be at `results/logs/cpu_check_real.log`, and the GPU
    smoke job covers the same code paths.
- **Downloads**: Qwen3-0.6B-Base (about 1.2 GB), GSM8K and Dolly-15k are in the
  shared HF_HOME. The `q08.download` job is already satisfied: its done marker
  exists.
- **Code** (`src/`):
  - the resumable FKL / RKL (3 estimators) / SFT / GRPO trainer, with full FT or LoRA;
  - layer grafting;
  - per-layer measures (weights, residual CKA, fixed- and own-frame J-lens
    readouts, J-geometry CKA with half-sampling CIs, Procrustes);
  - the paired lens fitter;
  - the fingerprint classifier;
  - the stage runner.

  The Phase 2 code (`scripts/compare_models.py`, `scripts/geometry_bootstrap.py`)
  is imported and wrapped, not edited.
- **Configs**: `smoke.yaml` and `main.yaml` differ only in sizes (checked with
  `diff`). There are also `followup_{seed2,twophase,teacher8b}.yaml`.
- **jobs.json**: 23 jobs, validated, 19.0 GPU-h in main.

## Tests

`projects/_infra/cpu_run.sh 4 python -m pytest projects/q08_distillation_depth/tests -q`:

```
55 passed in 151.37s (0:02:31)
slowest: test_run_e2e.py::test_all_stages 111.6s; test_offpolicy_fkl_reduces_fkl 7.1s; test_resume_is_exact 4.5s
```

What the tests cover:

- **Losses vs brute force** (V=3, T=3, all 27 sequences, fp64):
  - E_q[token RKL] = KL(Q‖P).
  - `token+pg` gradient = ∇KL(Q‖P) exactly.
  - `token` alone is biased, and only at prefixes that have a future.
  - `sampled` (TM-style) = `token` in expectation.
  - Off-policy token FKL, value and gradient, = KL(P‖Q).
  - SFT on teacher samples has gradient ∇KL(P‖Q).
  - On-policy FKL ≠ KL(P‖Q).
  - Masking invariance; GRPO advantages, gradient, clipping and k3.
- **Rollouts:**
  - Packing alignment against a full forward pass, and student/teacher packs
    lining up.
  - TokenBridge swaps.
  - Sampling is exact: processed scores = raw logits despite Qwen's top_k=20 default.
  - EOS cut.
- **Trainer:**
  - Every arm and estimator variant runs and checkpoints.
  - Off-policy FKL lowers FKL.
  - Resume is bit-for-bit (atol 1e-6).
  - LoRA merges.
  - The bf16 generation copy stays in sync.
- **Grafting:** base and donor endpoints; untied embed/unembed; prefix graft =
  activation patch; recovery endpoints and CIs.
- **Geometry:** Procrustes recovers rotations and semi-orthogonal maps;
  standardised CKA invariances; `cka_grams` = the Phase 2 `cka`; matched-layer depth.
- **Measures and lens fit:**
  - readout top-k = jlens readout;
  - weight deltas localise;
  - residual alignment;
  - lens geometry identity;
  - the lens fit equals `jacobian_for_prompt` averaging, and resume works.
- **Fingerprint:** separable synthetic arms classify (p < 0.05); shape normalisation;
  NNLS recovers mixture weights; "none" for outliers; noise-only arms are not
  separable; single-seed mode; non-finite features are dropped and reported.
- **End to end:** every stage of `run.py` on tiny Qwen3s, with the real tokenizer,
  datasets, Phase 2 token sets and lens prompts, 8 runs and 2 reference pairs. It
  is idempotent on rerun.

Bugs the tests caught and that are fixed:

- bf16 caching of donor log-probs biased graft recovery by about 0.7%; it is now fp32.
- Losses downcast fp64 inputs.
- Fingerprint crashed on all-NaN features; for example, an un-moved GRPO run has
  undefined recovery.

## Pending (GPU, queued by the orchestrator)

1. `q08.smoke` (0.45 h): the first real-GPU run of the training, generation and
   teacher paths at 0.6B/4B. **Replace the est_hours in jobs.json with its logged
   per-step timings (`t_gen`, `t_step` in `runs/*/train_log.jsonl`) before main.**
2. Main chain: data → lens_base → 8 train jobs → eval+select → lens → analyze →
   fingerprint (19.0 GPU-h).

## Blockers / open decisions

- No hard blockers.
- Shared CPU slots are oversubscribed (the heavy slot especially), which slows
  CPU testing.
- Decision for the user: whether the two-phase follow-up (SFT→FKL/RKL, +9 h) should
  be promoted into Stage 1. It is the closest model of the Qwen3 recipe, and Stage 1
  has about 5 GPU-h of margin, so it does not fit unless something is cut
  (for example the κ_high lens refits, 2.1 h).
