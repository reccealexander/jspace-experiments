# Q05 STATUS (2026-11-28)

## Verdict on premise and scoop

- **Not scooped.** I checked arXiv full-text search, Semantic Scholar citations of 2610.16084 and 2610.31955, and the web. No paper applies sharp-subspace or steering-Hessian analysis to J-lens or SAE directions, or links it to linearity. 2610.16084 has no released code. It also *claims*, without testing, that the method applies to SAE features.
- **The premise is reframed.** Phase 1c's "2x more nonlinear" uses an error normalized by the logit norm. In the 1c data it decomposes into a **gain** factor and an **intrinsic curvature** factor κ = ‖Cg2‖/‖Cg1‖:
  - gain: J/random = 1.9 (4B) and 2.2 (8B);
  - κ: J/random = 1.3 (4B) and 1.6 (8B);
  - logit-lens directions have J-level κ at random-level gain.
- vᵀGv = gain² exactly (tested), so the Gauss-Newton sharp fraction is mostly a gain measure. The plan tests sharpness against curvature beyond gain (PLAN §2, H2b/H2c).
- **Qwen-Scope SAEs** exist only for Qwen3-1.7B-Base, Qwen3-8B-Base and Qwen3-30B-A3B-Base (plus Qwen3.5). There are none for 0.6B, 4B or any chat model.
  - Format: `layer{n}.sae.pt` (W_enc, W_dec, b_enc, b_dec; fp32; TopK 50; resid_post).
  - Size: 8B 2.15 GB per layer, 1.7B 537 MB per layer.
  - License: Apache-2.0 text, with a misuse clause in the README.

## Built

All code is in `src/q05/`.

| module | what |
|---|---|
| probe.py | exact batched JVP, Fisher/uniform GN matvecs, CE/residual/logit HVPs, g2 (exact reverse³ and the 1c FD estimator), prompt-averaged operator closures, steered operating point (`base`) |
| krylov.py | block Lanczos with full reorthogonalization and exact Rayleigh-Ritz from stored products; Hutchinson trace (optionally deflated); subspace overlap |
| metrics.py | ε_k, curvature share, sharp removal / projection, logit- and response-relative Taylor errors, radii, κ |
| directions.py, sae.py, data.py | all direction families; Qwen-Scope loader; 1c prompts, layers, positions, CUDA RNG replay, 1c join |
| freeze.py | stop-gradient freezing of RMSNorm, attention probabilities and the SwiGLU gate (attribution of g2) |
| run_local.py | Stage A (per context; resumable; 1c join with g1/token checks; freeze attribution) |
| run_global.py | Stage B (averaged all-position F̄ at swap-window layers; 2610.16084 replication incl. the first measured GN/residual split; sharp-removed swaps with energy-matched random-removal control; verbal report) |
| analysis.py | H1 tables (bootstrap CIs, paired Wilcoxon + Holm), H2 nested FE regressions + mediation + cluster bootstrap, freeze table, H3 summary |

## Tested

`projects/_infra/cpu_run.sh 4 python -m pytest projects/q05_sharp_directions/tests -q` on the Spark gives:

```
23 passed in 19.56s
```

- **test_derivatives**, on a tiny random Qwen3 (fp64, exact softmax and RMSNorm), against dense autograd:
  - JVP = dense J·v;
  - F and G matvecs = dense JᵀDJ and JᵀCJ, and vᵀGv = ‖CJv‖²;
  - CE-HVP and residual-HVP = dense Hessian and H−F;
  - F + R = H;
  - HVP vs central FD of exact gradients (rel < 1e-5);
  - g2 exact and FD vs dense second derivative;
  - prompt averaging (batched = list path = mean of singles);
  - steered operating point.
- **test_krylov**:
  - a full Krylov space is exact;
  - top 15 of a decaying 400-d spectrum with a 5×16 Krylov space (eigenvalues rel 1e-6, subspace overlap > 1−1e-6);
  - indefinite matrices ranked by |λ|;
  - Hutchinson with and without deflation;
  - **exact-eigenvalue check of block Lanczos on the tiny model's H, F and R against dense eigvalsh**.
- **test_metrics_dirs**:
  - ε basics, and Prop. 2(i) cos = √(1−ε);
  - curvature share;
  - Taylor errors on an exactly quadratic map (q1 ≈ εκ/2);
  - Σ-random and iso-random;
  - 1c RNG replay order;
  - SAE loader round trip;
  - **all-frozen ⇒ g2 ≡ 0, with forward values unchanged** (each single freeze changes g2, and the patch is restored);
  - concept and behavioral CAA.
- **test_pipeline**, end to end on the tiny model with a synthetic SAE:
  - Stage A: 12 contexts, all families, freeze rows, G Rayleigh = gain², resumable (no rewrite on rerun);
  - Stage B: ops, replication with F+R=H for v_CAA, swaps with a base-correct trial, removed-energy bookkeeping;
  - analysis.
- **jobs.json**: `validate_jobs.py` reports "OK … 13 jobs, 14.5 GPU-h in main".

## CPU dry run on real Qwen3-0.6B

Config: `configs/cpu_dryrun_0.6b.yaml`, heavily reduced. Light slot, 4 GB, HF_HUB_OFFLINE with WikiText from the local cache. Results are in `results/cpu_dryrun/` on the Spark.

**Stage A**: rc=0. Two contexts at L16, last position: two-hop prompt 0 (T=13) and wiki prompt 16 (T=63). Each took 131 s and 448 s on 4 CPU threads, with a 24-dim Krylov space and 12-14 directions.
- Every family ran, as did the concept CAA (Brazil), sentiment CAA, Σ-random, sharp variants and freeze rows.
- Indicative numbers (n = 1 context, *not results*), prompt 0:
  - ε15ᶠ: jlens_active 0.062, inactive 0.059, jlens_concept 0.060, caa_sentiment 0.065, caa_concept 0.016, logit 0.018, random 0.014-0.016. Chance is 15/1024 = 0.015.
  - κ: logit 4.13, highest, while its ε is at chance. This is the pre-registered logit dissociation, visible already.
  - Removing the top-15 F directions from jlens_active cuts gain from 15.4 to 9.3. κ barely moves (2.80 → 2.95).
  - Freeze attribution on jlens_active: ‖g2‖ falls the most with the MLP gate frozen.
- The 24-dim Krylov space is too small. The top-15 residuals were 0.56 (F) and about 1 (H/R). Main uses 128 matvecs (F, G) and 160 (H, R), which the GPU smoke checks. This is gate G0.

**Stage B**: rc=0.
- F̄ at the 8 swap-window layers L11-18: about 30 s per layer on CPU, with n_est = 2, T = 32, and a 16-dim space.
- Replication at L16: ε15(v_CAA) = 0.033, inside the paper's 1-5%. The GN share of v_CAAᵀHv is 0.89; this split has not been measured before. The sharp-only CAA anti-steer rate is 0.5.
- Swaps on 3 flexible trials: orig, rm_k15 and randrm_k15 succeed 3/3; only_k15 succeeds 0/3. The removed energy matches: rm 0.040 vs randrm 0.040. So under the averaged F̄, J-lens swap vectors appear to be in the paper's low-ε regime (about 4%), i.e. the non-inferiority branch of H3.
- On 3 probe-swap trials, none was base-correct. 0.6B is known to solve 8/88 two-hop items.
- Verbal report path OK: orig 4/14, rm_k15 3/14, only_k15 0/14.

## Pending / blockers

- GPU smoke jobs (`q05.smoke`, `q05.smoke_join_4b`, `q05.smoke_sae`) must run to calibrate `est_hours`. Current estimates are extrapolated from Phase 1c timings (PLAN §6).
- `q05.download_sae` (8 GB into HF_HOME) is needed before smoke_sae and local_8b.
- The 1c join (g1_norm and token match, CUDA RNG replay) can only be checked on 4B/8B on the GPU. `q05.smoke_join_4b` is the gate.
- There are no blockers on shared code.
