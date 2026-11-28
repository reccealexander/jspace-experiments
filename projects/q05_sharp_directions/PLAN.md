# Q05 PLAN: do interpretable directions sit in the sharp subspace of the downstream Jacobian/Hessian?

Status: infrastructure phase (2026-11-28). Owner: Q05 agent. Orchestrator queues the GPU jobs.

## 0. One-paragraph summary

Phase 1c found that J-lens directions are "about 2x more nonlinear" than random ones. Re-reading
the 1c data shows that its error metric is normalized by the *norm of the logits*, not by the
*response*, so the 2x mixes two things: **gain** (‖C J v‖, J-directions have 1.9-2.2x the
gain of random ones) and **intrinsic curvature** κ(v) = ‖C g2‖ / ‖C g1‖, which is only 1.3-1.6x
larger for J-directions. Logit-lens directions also have J-level κ (3.7-3.8) at near-random gain.
The Gauss-Newton (GN) part of the paper's steering Hessian is exactly a gain operator
(vᵀ G v = ‖C J v‖²). So "sharp-subspace energy predicts nonlinearity" is close to tautological
for the logit-normalized radius, and it is an open empirical question for the curvature.
Q05 therefore measures, per Phase 1c context and per direction, the sharp-energy fraction under
four local operators (Fisher-GN F, uniform GN G, full CE Hessian H, residual term R). It
regresses the 1c radii on these fractions while separating gain from curvature. It also
attributes the curvature to norm, attention or MLP nonlinearities. Finally, it tests causally
whether J-swaps survive sharp removal.

## 1. Premise and scoop check (verified 2026-11-28)

**2610.16084, Azizi et al., "The Sharp Directions Are Against You" (USC/Intel, 12 Oct 2026).** Read in full (arXiv HTML v1).
- *Hessian.* `H_steer(v) = ∇²_v E_x[ −log p(y | x; ℓ, v, α) ]`, where `h̃_ℓ = h_ℓ + α v`. This is the CE of **one target token** y (e.g. " Great", " I") at the first generated position. The input distribution is 12 estimation prompts, with α = 1 at v = v_CAA, so it is evaluated at the **steered point**.
- *Eigensolver.* m = 40 Lanczos iterations with full reorthogonalization. HVPs come from **central finite differences of gradients** (δ = 0.01). Sharp subspace S_k = top-k by |λ|, with k = 15. Sharp energy is `ε = ‖P_S v‖²/‖v‖²`. They report 1-5% for CAA, against chance 15/3584-15/4096 ≈ 0.4%, and κ_gap = |λ1|/|λ16| = 1.7-12.
- *Proposition 1: GN vs residual.* `H = α² E[Jᵀ(diag p − ppᵀ)J + Σ_j ∂ℓ/∂z_j ∇²g_j]`.
  - They assert that the GN term "typically dominates", but **never measure the split**.
  - At the clean point the GN term does not depend on y (it is the Fisher). Only the residual depends on the behavior.
- *Models.* Qwen2.5-7B, Llama-3.1-8B and Mistral-7B, Instruct versions. Four behaviors, 3 layers each. **No Qwen3.**
- *Code.* "Code and evaluation data will be released upon acceptance." **No code is available.** We reimplement it, using exact reverse-over-reverse HVPs instead of finite differences.
- *Directions tested.* CAA, plus the Arditi refusal direction (ε = 0.44% vs CAA 0.98%). They *claim* that "the same diagnostic applies to SAE features" but **do not test it**. There are no J-lens directions, no link to linearity radii, and no Taylor analysis.

**2610.31955, "A Mathematical Theory of the Jacobian Lens" (v2).** Read the relevant sections.
- The J-lens prefers leading, coherent finite-time Lyapunov modes, i.e. the right singular vectors of the averaged Jacobian.
- Their Eq. 12, `j_q = Σ_i σ_i ⟨u_i, w_q⟩ v_i`, says that **every J-lens vector is a σ-weighted mix of the top singular modes**.
- This predicts high energy in the GN sharp subspace by construction, so H1 under G or F is nearly a theorem. It says nothing about curvature (the residual term or g2).
- No experiment on sharp subspaces, nonlinearity or SAE.

**2608.25347, "Short Horizons and Sparse Concepts" (Aug 2026).**
- A Stein/least-squares view of the J-lens.
- Jacobian energy concentrates on the diagonal and at a few critical positions.
- Mentions that a linear map "cannot reproduce curvature" (via the Hessians H_i). It does not do a direction-level curvature analysis.

**Scoop search.** I searched:
- arXiv API for "steering Hessian", "sharp directions" + steering, "Jacobian lens", and "linearity radius";
- Semantic Scholar citations of 2610.16084 and 2610.31955;
- the web, twice in extended mode.

Results:
- 2610.16084 has 2 citing papers, both unrelated (VLM bias, agent skills).
- 2610.31955 has 1 citing paper (lens-based model diffing).
- No paper applies sharp-subspace or steering-Hessian analysis to SAE or J-lens directions, or links it to linearity.
- Nearest work: 2609.22782, "Look Before You Steer". It predicts SAE steerability from decoder geometry (neighbor density), with no curvature.

**Verdict: not scooped.**

**Is the premise true?** Partly.
1. The 1c claim "J ≈ 2x more nonlinear" stands as stated, but it is a statement about logit-normalized error.
2. Reanalyzing 1c (`g1_norm`, `g2_norm`, `dz_norm`; medians over band rows) gives:

   | | 4B | 8B |
   |---|---|---|
   | gain ratio J/random | 1.9 | 2.2 |
   | κ, active J | 3.65 | 4.17 |
   | κ, random | 2.79 | 2.55 |
   | κ, logit-lens | 3.68 | 3.80 |
   | response-relative 1st-order error at ε=0.1, J | 0.19 | 0.22 |
   | response-relative 1st-order error at ε=0.1, random | 0.14 | 0.13 |

   - Within every direction type, Spearman(g1_norm, r1@ε=1) = 0.97-0.99. The 1c radius is essentially a gain readout.
3. Consequence: "sharp fraction predicts the radius" (H2) would be confirmed trivially through gain. The strongest open variant is therefore: **does sharp-subspace membership predict curvature (κ, R) beyond gain, and does it mediate the J-vs-random gap?** The logit-lens arm is the critical dissociation: J-level κ with random-level gain.

**Qwen-Scope SAEs (2605.11887).** Verified on the HF API on 2026-11-28.
- Residual-stream TopK SAEs exist for these Qwen3 models:
  - Qwen3-1.7B-Base: W32K, L0 50/100; 537 MB per layer.
  - Qwen3-8B-Base: W64K, L0 50/100; 2.15 GB per layer, all 36 layers, 77 GB per repo.
  - Qwen3-30B-A3B-Base.
  - Several Qwen3.5 models.
- **There are none for Qwen3-0.6B, Qwen3-4B, or any post-trained Qwen3.** A third-party `tdooms/qwen3-0.6b-base-scope` (MIT) exists but we do not use it.
- Format: `layer{n}.sae.pt`, a dict holding W_enc [d_sae, d], W_dec [d, d_sae], b_enc and b_dec, fp32. The hook is resid_post, which is the same point jlens records.
- License: "other / qwen". The LICENSE file is the Apache-2.0 text, plus a README clause that prohibits non-research misuse. Research use is fine.
- The README says that applying base SAEs to post-trained checkpoints "is also reasonable". We log FVE per layer as a check.
- Consequence for design:
  - The 4B arm has no SAE family.
  - 8B (chat) uses the 8B-Base SAE (transfer; FVE-gated).
  - A fully matched SAE arm runs on Qwen3-1.7B-Base, with our lens and the 1.7B-Base SAE.
  - A matched 8B-Base arm is a followup.

## 2. Hypotheses and falsifiable predictions

Notation:
- Context c = (prompt, position t, layer l), with residual h and s = ‖h‖.
- Perturbation: x added to h_l[t]. Readout: last-position logits z.
- J = ∂z/∂x; C = centering; p = softmax(z).
- Operators at x = 0:
  - **G** = JᵀCJ, the uniform GN. It is the Hessian of ½‖C(z(x)−z(0))‖², i.e. the loss consistent with Phase 1c.
  - **F** = Jᵀ(diag p − ppᵀ)J, the Fisher = the paper's GN term = the Hessian of KL(p₀‖p(x)).
  - **H_y**, the paper's per-context steering Hessian, for y = clean top-1.
  - **R_y** = H_y − F, the residual term (also computed for y = task answer: R_ans).
- Sharp subspace S_k = top-k eigenvectors; ε_k(v) = ‖P_{S_k} v‖².
- Curvature: κ(v) = ‖C g2‖/‖C g1‖, with g1 = sJv and g2 = s²∇²z[v,v].

Primary operator **F**, primary k = 15 (the paper's setting). Families are defined in §3.

- **H1 (ranking).** At last-position band contexts, median ε15^F ranks jlens_active ≥ jlens_inactive > {sae_active, caa_concept} > random_sigma ≥ random_iso.
  - *Predicted:* J ≥ 10x chance (k/d), random ≈ chance.
  - *Falsified if:* median ε15^F(jlens_active) ≤ 2x median ε15^F(random_iso) (paired Wilcoxon within context, Holm-corrected over the family contrasts), or if SAE/CAA ≥ J.
  - *Sanity control:* under G, ε must track gain² (it is a theorem for the Rayleigh quotient).
- **H2a (gain route, expected true).** With context fixed effects, log r1@0.3 (1c, logit-relative) is explained by log gain. Adding logit(ε15^F) gives ≤ 0.05 extra R² once gain is in.
  - *Falsified if:* ε adds ≥ 0.10 R² beyond gain. This would mean sharp energy carries information that gain does not.
- **H2b (curvature route, the real test).** Within contexts, logit(ε15^F) and |ε15^R| predict log κ with Spearman ≥ 0.3 and partial R² ≥ 0.10 beyond log gain and direction type.
  - *Falsified if:* partial R² < 0.05 (bootstrap 95% CI upper bound < 0.10).
  - *Pre-registered dissociation:* if median κ(logit) ≥ 0.9·κ(jlens_active) while ε15^F(logit) ≤ 0.5·ε15^F(jlens_active), sharpness does **not** explain intrinsic curvature. This is our prior (≈60%), based on the 1c reanalysis.
- **H2c (mediation).** Adding log gain and ε15^F to the type-dummy model shrinks the J-vs-random coefficient for log r1@0.3 by ≥ 50% ("sharpness explains the 2x").
  - *Reported with a cluster-bootstrap CI.* For log κ we predict < 50% (curvature not explained).
- **H2d (where linearity breaks).** Freezing each nonlinearity (§4.6) gives the share of ‖g2‖ due to RMSNorm, attention softmax and SwiGLU. *Prediction:* RMSNorm (incl. final norm) carries the plurality of g2 for J and logit-lens directions, because their response lies along the vocab-aligned subspace that the final norm saturates. Random directions are attention- or MLP-dominated.
  - *Falsified if:* the norm-frozen ‖g2‖ ratio is ≥ 0.8 for J.
- **H3 (causal).** Swaps use lens vectors with the prompt-averaged all-position F̄_l sharp component removed (k = 15).
  - Conditional on the measured ε15(F̄) of J-vectors:
    - If ≤ 0.10 (the paper's regime), predict **non-inferiority**: two-hop success at α = 2 drops by ≤ 0.10 absolute, compared with orig (paired bootstrap 95% CI).
    - If > 0.10 (our expectation for J-vectors, given 2610.31955 Eq. 12), predict that **the sharp component carries the swap**: success(only_k15) ≥ success(rm_k15). In that case, sharp-removed is *not* a gentle cleanup.
  - Controls: an energy-matched random-subspace removal (randrm_k15) must hurt less than rm_k15 when ε is large. Mismatched-target control and parrot rate are always reported.
- **H3b (linearity of cleaned vectors).** κ(jlens_active_rm_k15) < κ(jlens_active) in ≥ 70% of contexts, and the gain falls.
  - *Falsified if:* κ is unchanged or increases (sign test).
- **Replication (positive control).** On Qwen3-4B/8B with sentiment CAA and the paper's Hessian (H(" Great"), 12 neutral prompts, all positions, at h + v_CAA), ε15(v_CAA) is in 1-5% and κ_gap is in 1.7-12.
  - *If not:* our implementation or setting differs, and every cross-paper statement is flagged. We also report the **first measured GN/residual split** of vᵀHv.

## 3. Design

**Contexts (Stage A).** These are exactly the Phase 1c contexts:
- 24 prompts: 16 probe-swap two-hop + 8 WikiText, max_length 64.
- Positions {last, middle}.
- 1c layers nearest to depth 0.4/0.6/0.8: 4B/8B L14, L21, L28.
- 144 contexts per model.
- Operators per context: last position {F, G, H, R, R_ans}; middle position {F, G}.
- Each operator gets the top-50 eigenpairs by block Lanczos (block 32 × 4 iterations = 128 matvecs, Rayleigh-Ritz with full reorthogonalization), plus a 32-probe Hutchinson trace. The trace is used for chance-normalized Rayleigh quotients and for the top-k trace share.

**Direction families per context** (unit vectors, about 45 per context):

| family | definition | 1c join |
|---|---|---|
| jlens_active (+ranks 2-5) | `u = J_lᵀ(g ⊙ W_U[w])`, top word-like lens token | yes (`active`, token checked) |
| jlens_inactive | token ranked 5k-50k, **the same token as 1c** | yes |
| logit | g ⊙ W_U[active] | yes |
| random | isotropic; replays 1c's CUDA generator (seed 0, loop order), checked by g1_norm | yes |
| random_iso ×3, random_sigma ×4 | fresh isotropic; Σ_l^{1/2}g from 64 WikiText prompts | |
| sae_active ×3, sae_random ×3 | Qwen-Scope decoder columns: most active features at (l,t); random features alive in the prompt | 8B / 1.7B-Base |
| caa_concept, jlens_concept, sae_concept | for the two-hop intermediate X: diff-of-means over 8 templates (X vs. the other 69 intermediates); J-lens vector of X; SAE feature with the largest activation contrast. A **concept-matched triple** | |
| caa_sentiment | behavioral CAA (20 pairs, the paper's Eq. 3) | |
| *_rm_k{5,15,50}, *_only_k{…} | sharp-removed or sharp-only versions (local F) of jlens_active and caa_concept | |

**Per direction:**
- Rayleigh quotients under each operator, raw and normalized by tr/d;
- ε_k for k ∈ {1, 5, 15, 50} under each operator, and curvature share;
- g1 (exact JVP via double-vjp);
- g2 (exact, reverse³: we differentiate d²/dt²(u·z) with respect to a dummy cotangent);
- the 1c eps-grid Taylor curves, both logit-relative (r1, r2) and response-relative (q1, q2);
- radii and κ;
- for the 4 1c families at last-position contexts: g1/g2 with norm, attention or MLP frozen.

**Stage B (global, per model).**
1. Prompt-averaged all-position F̄_l at every swap-window layer (depth 0.38-0.70; 4B/8B L14-L24, 11 layers). It uses 12 WikiText chunks of exactly 64 tokens (disjoint from 1c and lens prompts), top-50, block 16 × 4.
2. **Replication arm** (above), at depths 0.4/0.6/0.8. It includes ε15 under the paper's own Hessian for J-lens vectors of sentiment words and of lens-active tokens, logit-lens and random directions. This makes H1 under the *paper's exact object* a secondary endpoint.
3. **Swaps.** The clamped swap from CONVENTIONS (window 0.38-0.70, skip 1, α ∈ {1, 2}) runs on probe-swap two-hop (n ≈ 53-54 base-correct) and flexible generalization (n ≈ 90-93).
   - Vector variants: orig, rm_k5, rm_k15, rm_k50, only_k15, randrm_k15. randrm_k15 removes v's projection onto a random subspace of dimension round(ε15·d), so the removed energy is matched.
   - Measures: success, kept answer, parrot rate, mismatched-target control. Plus the chat-template verbal report (the Phase 0 protocol; secondary, because Phase 0 found it weak).

**Controls.**
- Isotropic and Σ-matched random. The Σ-matched set guards against "high-variance ⇒ sharp", which the paper rules out via PCA (cos 0.077).
- Inactive J-lens tokens: a J-direction that is not active.
- Logit-lens: vocab-aligned, low gain.
- SAE random-alive features.
- Energy-matched random removal.
- Mismatched swap target.
- Base→chat SAE FVE gate: SAE rows enter the analysis only for layers with FVE ≥ 0.6 on the chat model's residuals; otherwise they are reported separately.

## 4. Metrics, statistics, analysis (`src/q05/analysis.py`, CPU)

1. **Join check.**
   - |g1_norm(ours)/g1_norm(1c) − 1| < 1e-2 for ≥ 95% of joined rows.
   - Active token identical to 1c in ≥ 95% of rows. It can differ only through fp32 nondeterminism.
   - Random rows must match too, which proves the generator replay. If they don't, the random rows are treated as fresh draws and only the active, inactive and logit rows are joined.
2. **H1.** Medians with prompt-cluster bootstrap 95% CIs, per family, operator and k. Within-context paired Wilcoxon of jlens_active against every family, Holm-corrected.
3. **H2.** OLS with context fixed effects (within-context demeaning).
   - Nested models: type dummies, + log gain, + logit(ε15), + log κ.
   - Targets: log r1@0.3 and log r1@1 from 1c; our r1@0.3, log κ, and q1@0.3.
   - R², partial R², and the J-vs-random coefficient (mediation share), with 500 prompt-cluster bootstraps.
   - Spearman tables.
   - Radii are discrete grid values, so the continuous r1/q1 errors are the primary targets and the radii are secondary (Spearman).
4. **H2d.** Median ‖g2_frozen‖/‖g2‖ per family and nonlinearity class.
5. **H3.** Wilson CIs per condition. Paired bootstrap over trials for success(rm) − success(orig). Mean removed energy per variant.
6. **Multiplicity.** Primary endpoints are H1 (F, k = 15, last), H2b (log κ partial R²) and H3 (two-hop, α = 2, rm_k15 vs orig). Everything else is secondary or exploratory.

## 5. Models and data

- **Qwen3-4B and Qwen3-8B** (post-trained; fp32, eager), with Neuronpedia lenses. These are the same models and lenses as Phase 1c, so the join is exact.
- **Qwen3-1.7B-Base**, with our lens n466 and the Qwen-Scope 1.7B-Base SAE: the matched SAE arm.
- **Qwen3-0.6B** for smoke and development (our lens n466; no SAE exists).
- Followup: Qwen3-8B-Base, with our lens (n200, finishing about 2026-11-28 11:00) and the 8B-Base SAE.
- Data:
  - probe-swap, flexible-generalization and verbal-report (repo), and WikiText-103;
  - `configs/data/concept_templates.json` (8 templates);
  - `configs/data/sentiment_caa.json` (20 pairs + 12 neutral prompts; target " Great", anti-target " Terrible").

## 6. Compute (GB10; estimates, to be recalibrated by the smoke)

Basis for the estimates:
- 1c timings: 4B 7803 s and 8B 8304 s for 1,536 configurations, each about 13 B=1 pass-equivalents. That is about 0.4 s per pass-equivalent, memory-bound at B=1.
- Our matvecs are batched (B=8 directions × T ≤ 64), at an estimated 0.1-0.2 s per vector-matvec for 4B and 0.2-0.3 s for 8B.

Per last-position context:
- 5 operators: F and G at 128 + 32 matvecs each; H, R and R_ans at 160 + 32 each (`krylov_indefinite`), about 900 matvecs in total; plus about 45 directions × about 7 matvec-equivalents (g2 exact is the heaviest).
- About 2 min for 4B and 4 min for 8B.
- Middle-position contexts take about half that.

| job | stage | model | gpu_gb | est h |
|---|---|---|---|---|
| q05.download_sae | download | 8B-Base / 1.7B-Base SAE (8 GB) | 0 | 0.3 |
| q05.smoke | smoke | Qwen3-0.6B (A + B) | 10 | 0.4 |
| q05.smoke_join_4b | smoke | Qwen3-4B (A, 2 prompts × L14 × last) | 32 | 0.4 |
| q05.smoke_sae | smoke | Qwen3-1.7B-Base + SAE (A) | 16 | 0.3 |
| q05.local_4b | main | Qwen3-4B | 32 | 3.5 |
| q05.global_4b | main | Qwen3-4B | 30 | 1.0 |
| q05.local_8b | main | Qwen3-8B (+SAE) | 52 | 6.5 |
| q05.global_8b | main | Qwen3-8B | 48 | 1.5 |
| q05.local_1p7b_base | main | Qwen3-1.7B-Base (+SAE) | 18 | 1.5 |
| q05.global_1p7b_base | main | Qwen3-1.7B-Base | 16 | 0.5 |
| **Stage-1 main total** | | | | **14.5 GPU-h** |
| q05.analysis | followup (CPU) | none | 0 | 0.1 |
| q05.local_8b_base | followup | Qwen3-8B-Base (+SAE) | 52 | 6.5 |
| q05.global_8b_base | followup | Qwen3-8B-Base | 48 | 1.5 |

The jobs are resumable: one file per context or layer, skipped when present.

## 7. Go / no-go

- **G0, after smoke.** All of these must hold, otherwise fix before main:
  - Krylov residuals for the top 15 are < 1e-2 (F, G) and < 5e-2 (H, R).
  - The top-15 subspace is stable between block 16 × 3 and block 16 × 4 (overlap > 0.9; logged by the smoke spectra).
  - The g2-exact check against 1c-style FD is < 1e-2.
  - The per-context time × 144 fits the table.
- **G1, after local_4b.**
  - The join check must pass.
  - If H1 is falsified (J ≤ 2x random under F and G), the sharp-subspace story is dead for J-directions. In that case drop the 8B local run to the 4 1c families, and report.
  - If ε15^F(J) > 0.5, also run global_4b with k ∈ {50, 150} added (followup).
- **G2, after global_4b.** If the CAA replication misses 1-5% by > 3x, investigate before reporting any cross-paper comparison. Options: their FD-HVP; an operating point at α·v_CAA with larger α.

## 8. Risks

1. **Tautology risk.**
   - The G-Rayleigh quotient is gain², and J-lens vectors are σ-weighted mixes of the top singular modes. So H1 or H2a "passing" is weak evidence.
   - Mitigation: the analysis plan is built around H2b, H2c and the logit-lens dissociation. G is reported as a calibration.
2. **SAE availability.** There are no Qwen-Scope SAEs for 4B or for chat models.
   - Base→chat transfer is FVE-gated, and the matched 1.7B-Base arm covers it.
   - If FVE is < 0.6 on 8B chat, SAE conclusions rest on 1.7B-Base and the 8B-Base followup.
3. **Krylov accuracy at k = 50** with only 128 matvecs.
   - k = 15 is primary. Smoke checks stability. ε_k is monotone, so under-converged tails bias ε50 downward for every family equally.
4. **Random replay** may not reproduce 1c bit-for-bit (different GPU state, torch version). The fallback is described in §4.1.
5. **Compute** could exceed the estimate by 2x, since g2-exact is triple-nested.
   - `batch_g2` is tunable. G for middle positions and R_ans can be dropped (config only).
   - Stage-1 then remains ≤ 24 h.
6. **Shared memory pool.** 8B fp32 takes about 33 GB weights + 2.5 GB W_eff + 2.4 GB lens + 2.15 GB SAE layer + activations. Peak is set at 52 GB GPU / 12 GB CPU.
7. **Swap power.** n ≈ 53 two-hop items gives a CI half-width of about 0.13. Non-inferiority at 0.10 may be inconclusive. Flexible generalization (n ≈ 90) is pooled as secondary.
