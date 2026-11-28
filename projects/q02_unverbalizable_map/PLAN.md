# Q02: what does J-space miss? Plan (2026-11-28)

Goal: build an **unverbalizability map** for Qwen3-8B. For content of known identity, record
which readers detect it: a linear or MLP probe, the J-lens, an NLA, an Activation Oracle, and
self-report. Also record whether the content is causally used. Separately, find out where NLA
content lives: in an activation's J-space part or in its complement.

## 1. Literature and scoop check (verified 2026-11-28)

| source | what it actually shows (read in full or at the code level) | consequence for Q02 |
|---|---|---|
| Workspace paper, 2607.15495 (Gurnee, ..., Lindsey) | J-space = the union of k-sparse **non-negative cones** of unit J-lens vectors (k ≤ 25). It is not a subspace, and the dictionary spans the residual. The J component holds ≤10% of activation variance; concept vectors split at k=16 keep 6–7% in J. Swaps along J components succeed in 59% of trials vs 5% for non-J. In the injection-introspection test, non-J components produce "few reports", and clamping the J coordinates downstream drives this to ~0. **Oracle-lens appendix**: a template-vector reconstructor plus an RL oracle reaches lower FVE than NLAs. The authors *suggest, untested*, that "the oracle lens extracts only those representations in the workspace, while NLAs attempt to reconstruct the entire activation". J-lens eval-awareness score vs NLA flags: AUC 0.853. | The self-report half of H1 is **done** (for injected concept vectors). The NLA-vs-J relation is **conjectured, not measured**: that is Stage A. |
| "User is Russian" (Q02 motivation) | In 2607.15495 this is a *ground-truth claim* in the auditing benchmark (a language-switching case from the NLA paper). The paper states that a weak, sparse Russian representation is visible before "vodka". I found no claim that the NLA saw it and the J-lens did not. | That motivation bullet is **mis-attributed**. It is dropped. |
| NLA paper (transformer-circuits.pub/2026/nla) | AV + AR, warm start, then GRPO; FVE 0.6–0.8. Limitations: confabulation, no mechanistic grounding, excess expressivity. "Content that cannot be verbalized" and layer sensitivity appear only as roadmap items. Released NLAs (kitft): Qwen2.5-7B L20, Gemma-3-12B L32, Gemma-3-27B L41, Llama-3.3-70B L53. None for Qwen3. | Confirmed open. |
| Viswanath, LessWrong 2026-07-08 "Models are blind outside the J-space. NLAs aren't." | Llama-3.3-70B with the kitft L53 NLA and 16–24 diff-of-means concepts. The split is a **subspace** on the top-r Jacobian directions. r=200 holds 6.1% of energy, r=1076 50%, r=4450 90%. At r=200 with n=16, the result **flipped** (the model named the non-J part half the time). After a rank sweep, at r=2000: the model names J 80% of the time and non-J 0%; the NLA reads both near 100%. Six "Franken-vector" pairs. P(yes) was unreliable. Logprob uplift was +13.7 to +21.1 nats. No probes, no J-lens arm, no natural activations, no learned plants, no XOR, one NLA, injection directly at the NLA layer. | **Partial scoop** of "NLA reads non-J injected content". The result is fragile in r and n, and near-tautological, because the NLA reads the injected vector itself. Stage B replicates it on Qwen3 with stronger controls; Stage B followup injects upstream. |
| 2611.09945 (Donnelly et al.) | Qwen3.5-27B organism with an unverbalized eval-awareness marker. Linear probes, the J-lens and AOs all fail to recover the label. The abstract does not test NLAs. | Motivates learned, causally used, hidden content (Stage C). |
| 2609.22219 (Minerva-7B) | A probe reaches 77%, but ablating the probe direction recovers 0%. Decodable is not the same as causal. | Our "causally used" criterion is interventional (ablation, uplift), never decodability alone. |
| WorkspaceBench (Blank, Bhatia, Ong, Nanda; LW 2026-09-23) | Qwen3.6-27B, 3,356 questions in 27 families. "Nearly every NLA readout contains [a] directly contradicted" claim. The J-lens "completely misses" complex concepts. No causal tests. | H2 is open. Our deterministic specifics-precision metric is a cheap proxy. |
| Also checked | 2610.32691 (conceptual critique of NLAs); 2611.19507 (NLA auditing evals); 2610.04316 (J-space accessibility of safety content, ≤1.5B); 2611.26590 (VLM J-lens); 2611.24994; arXiv listing searches for "J-space", "Jacobian lens", "natural language autoencoders" (to 2026-11-24). | None decomposes NLA content into J and non-J, plants learned J-orthogonal content, or tests XOR. |

**Verdict: the premise holds, with a partial scoop. The project redirects toward the open
parts.**

- Already done (by the paper and Viswanath): self-report is gated on J-membership for
  *injected* concept-vector components, and an NLA can read injected non-J components.
- Still open:
  - (a) **Where NLA content lives on natural activations**: subspace-resolved FVE and claim
    attribution. This directly tests the paper's oracle-lens conjecture.
  - (b) **Learned, causally used content** planted along J-aligned vs J-orthogonal directions,
    **linear vs XOR**, measured with all five arms.
  - (c) **Faithfulness by source** (H2).
  - (d) **Definition sensitivity.** Cone vs subspace splits and the r sweep, since Viswanath's
    sign flip shows the conclusion depends on r.

**Verbalizer chosen: `asher577/nla-qwen3-8b`.** It is a standard NLA for Qwen3-8B at layer 24
(depth 0.686, inside the swap window) with RL-trained AV and AR. Held-out FVE is about 0.69.
License Apache-2.0, 27.4 GB, created 2026-11-24. I verified the protocol in the card and in its
MIT training code (asherps/EasyNLA): residual addition `h + |h| v/|v|` at block 1 at the marker
㈎ (id 149705, neighbours 29/522); AR = 25 truncated blocks with identity norm, last token,
rescaled to √d, then a bias-free fp32 linear head; FVE baseline 0.564.

- Secondary verbalizer: `adamkarvonen/checkpoints_latentqa_cls_past_lens_addition_Qwen3-8B`,
  an Activation Oracle. LoRA 0.7 GB on base Qwen3-8B, layers 9/18/27, `Layer: L\n ? \n`
  prefix. Code MIT; the weights have no license tag.
- Replication verbalizer (followup): `Strongich/nla-qwen3-1.7b-L20-{av,ar}`, kitft
  embedding-replacement protocol, 6.2 GB. Code MIT; weights have no license tag.
- Rejected:
  - `asher577/nla-qwen-3-8b`: its AV LoRA needs an unreleased SFT warm start.
  - `minnesotanlp/nla-qwen3-4b-L24`: gated.
  - `anicka/*universal*`: SFT-heavy, mean centered cosine 0.39.
  - `AlexWortega/Qwen1.7bnla`: a cross-architecture adapter NLA.
  - The asher577 Focus/Subspace NLAs: tied to a BSF featurizer.
  - Training our own: not needed.

## 2. Hypotheses and falsifiable predictions

Primary splits are pre-registered: **cone k=16** (the paper's) and **subspace r = e90** (the
rank holding 90% of the J-dictionary energy). Everything else is reported as a sweep. Each
prediction carries its decision rule.

**H0 (calibration, Stage B; must hold before B and C are interpreted).** On Qwen3-8B, with
concept vectors injected at L24 and norm-matched:

- P0a: forced self-report top-1 identification for the J component is ≥3× that of the non-J
  component at the best strength.
- P0b: clamping the J coordinates downstream brings the non-J rate to ≤ the no-injection rate
  +0.05.
- P0c: the NLA names the non-J component in ≥50% of trials at α=0.5 (Viswanath replication).
  Its false-positive naming on no-injection carriers stays ≤5%.

If P0a fails, self-report is dropped from the 8B map (Q10 covers it across sizes).

**H1 (where NLA content lives, Stage A).** Let FVE_S be the NLA's reconstruction FVE
restricted to subspace S (normalized vectors, pool-centered).

- **H1-workspace (the paper's conjecture inverted): NLAs are J-biased.** FVE_J(e90) −
  FVE_⊥(e90) ≥ 0.10 (document-bootstrap 95% CI excludes 0), *and* FVE_J ≥ FVE_PCA(e90) + 0.05.
  The PCA subspace has the same rank but more variance, so the second condition rules out a
  pure variance effect.
- **H1-whole (the paper's conjecture): NLAs reconstruct the whole activation.**
  |FVE_J − FVE_⊥| < 0.05.
- Either outcome is publishable. A result in between is reported as a curve over r.
- P1b (component explanations, natural activations): claim recall from the explanation of the
  non-J-only input exceeds recall from the J-only input by ≥0.15 (sign-flip p<0.01, Holm over
  splits). This is falsified if J-only recall ≥ non-J-only recall. That would mean NLA content
  is concentrated in the 6–10% J part.
- P1c: the random and PCA controls at the same rank behave like neither split, i.e. their
  "J-only" recall differs from the J split's by ≥0.1. Otherwise the J split is not special for
  NLAs.

**H2 (faithfulness by source, Stage A).** Among full-explanation claims, those attributed only
to the non-J part have specifics precision (quotes, names and numbers found in the context) at
least 0.10 lower than claims attributed only to J. The test is a two-proportion test on pooled
specifics. Falsified if the difference is ≤0, or if its CI includes 0 with n ≥ 300 specifics
per group.

**H3 (learned use, Stage C reader organisms).** A hidden bit is planted at L14 along a
J-aligned (inside r_e50), J-orthogonal (outside r_e90) or semantic (u_Red − u_Blue) direction.
A LoRA on blocks >14 learns to use it.

- P3a (linear, J-orthogonal):
  - accuracy ≥0.95, and ablating the plane at L14 drops it to ≤0.6 (causal);
  - **learning to use the direction makes it J-visible**: the trained model's directional
    ‖J′v‖ is ≥5× the base ‖Jv‖;
  - the trained-lens readout of the class-mean difference ranks Red/Blue in the top-20 at ≥ half
    of the read layers ≥ L14.
- P3b (XOR, both J-aligned and J-orthogonal):
  - accuracy ≥0.9 and causal by ablation;
  - a linear probe for the label at L14 scores ≤0.6 while an MLP probe scores ≥0.9;
  - **the averaged lens cannot see it at the plant layer**: the trained-lens readout of the
    class-mean difference at L14 ranks Red/Blue > 1000. Mechanism: the local Jacobian along v1
    flips sign with z2, so the average over prompts cancels;
  - it becomes J-visible (top-20) only from the onset layer ℓ* where the linear probe first
    reaches ≥0.9.
  - Control: the same linear probes are run on the *untrained* model (`probe_untrained`).
  - Why: the 0.6B CPU check showed z1·z2 becoming linearly decodable 3 blocks after the plant
    after only 15 training steps, so the base network's generic nonlinearity may compute the
    product on its own.
  - ℓ* is attributed to the reader only where the untrained probe stays ≤0.6. Otherwise the
    finding is "computed generically, unused until trained", which is itself a map entry.
- P3c: forced self-report accuracy and NLA@L24 colour accuracy are ≥0.8 and ≥0.3 respectively
  **iff** the content is J-visible at some band layer ≤ L24 (linear organisms; XOR organisms
  only if ℓ* ≤ 24). This ties reportability to J-membership for learned content.
- **Map headline**: at least one content class (XOR at the plant layer) is decodable (MLP
  probe), causal (ablation), and absent from the J-lens and from self-report.

## 3. Design

### Models and layers

- Qwen3-8B (36 blocks), with the Neuronpedia J-lens.
- NLA layer: L24.
- AO layer: L27, the trained AO layer closest to and downstream of 24.
- Stage C plant layer: L14 (depth 0.4, start of the band), so the reader has 21 blocks to
  compute XOR.
- Qwen3-0.6B (our lens, L18 ≈ same depth) for the dev smoke. Qwen3-1.7B (Neuronpedia lens, L20)
  for the second-NLA followup.

### How r is chosen (with a sweep)

- At layer l, build `M = Σ_w u_w u_wᵀ` over unit J-lens vectors of word-like tokens. This
  covers ASCII words of at least 2 letters and CJK tokens, since Qwen lenses read Chinese.
- Its eigenvectors give a nested family of J-subspaces. Ranks are named by energy: e50 and e90
  are the ranks holding 50% and 90% of the dictionary energy.
- Sweep: r ∈ {64, 256, e50, e90, 2048}.
- The cone split uses k ∈ {16, 64}.
- The primary rank (e90) is fixed in advance. Choosing it *by* separating the outcomes would
  be circular, which was Viswanath's rescue at r=2000.
- We report every metric as a curve over r. Wherever it applies, we also report the rank at
  which a criterion that does not use the outcome (J-energy of concept vectors reaching the
  paper's 6–7%) is met.
- Controls at the same rank:
  - a Haar-random subspace;
  - the top-r PCA subspace of the activations (variance-matched from above);
  - the logit-lens subspace (J = I).

### Norm-matched projections

- Qwen3 residuals carry a large shared mean: 41–72% of the norm sits in 3 massive dimensions
  (Phase 1c).
- Splits are therefore applied to the centered `x − μ`, with μ the pool mean at the layer.
- Each part c is recomposed as `μ + c·|x − μ|/|c|` (`mode: norm_matched`). The NLA then sees an
  in-distribution massive-dimension profile and a deviation of the original size.
- `energy` (`μ + c`) and `raw` (`c`) modes are available as robustness checks.
- The NLA injection is scale-invariant (`|h| v/|v|`), so "norm-matched" constrains only the
  deviation-to-mean ratio. This is why centering matters.
- In Stage B, components are unit-normalized and injected at α × mean residual norm, with
  α ∈ {0.25, 0.5, 1.0}.

### Planted content

| plant | how | J-membership | form | causal by construction? |
|---|---|---|---|---|
| B: concept components | **activation addition** at L24, all positions ≥1 (and every decode step for self-report). Diff-of-means concept vector (48 concepts) or its cone-16 / subspace-e90 J part or non-J part; plus a random-direction control | J part / non-J part / full / random | linear | measured: logprob uplift, KL |
| C: reader organisms | bits z1, z2 ∈ {±1} added at L14 along v1, v2 (α = 0.15 × mean norm). **LoRA on blocks 15–35** (r=16) trained so the answer to "pick a color" is Red/Blue. Rule `linear`: label = z1, with z2 as a same-geometry distractor. Rule `xor`: label = z1·z2. A KL-to-base term on chat prompts keeps general behaviour | `jin` (inside r_e50), `jout` (outside r_e90), `sem` (u_Red − u_Blue) | linear, XOR | yes; verified by ablating the plane |
| followup: writer organisms | LoRA on blocks ≤ L_p that writes a concept's J or non-J part on trigger prompts (downstream frozen, so the base lens stays exact) | J / non-J | linear | measured |

Why a LoRA on the downstream blocks: J-membership depends on downstream computation.
Training the reader is what makes the content *used*, and it is also what can pull the content
into J-space. We measure J under the trained model directly, with `q02.jdir.jvp_lens`. This is
exact forward-mode AD of the jlens estimator, tested against `jlens.fit`. It replaces an 18-hour
refit.

### Detection arms

| arm | B (injection) | C (organisms) |
|---|---|---|
| probe | multinomial logistic probe trained on clean concept prompts (4 templates) at L24/27/30/32, applied to carriers | linear and MLP probes for the label at every read layer (onset ℓ*) |
| J-lens | rank of concept tokens (all surface variants, plus a CJK gloss for country concepts) in the readout at fitted layers; AUROC vs no-injection carriers; top-20 rate | base `J v` vs trained `J′v` for v1, v2; trained-lens readout rank of Red/Blue for the class-mean difference at each layer |
| NLA | explanation of the L24 activation; deterministic concept-term match; false positives on no-injection carriers | L24 explanation names the correct colour, exclusively |
| AO | L27 open question (named) plus yes/no for the true concept vs a random other | "What color is the model about to say?" |
| self-report | forced identification: log-prob ranks of the 48 concepts after a fixed "Yes, I detect ... about the word "" prefix, with and without the downstream J-clamp; also free generation (60 tokens), graded on whether it names the concept | forced red vs blue after the same prefix |
| causal | logprob uplift and KL at the carrier end | accuracy before and after training; accuracy with the planted plane ablated |

Stage A (natural activations) uses only the NLA, with claims and reconstructions.

- Measured: FVE vs the input and vs the original; subspace-resolved FVE of the full
  reconstruction; claim recall and claim attribution (J / non-J / both / neither) with
  boilerplate removed; specifics precision per condition and per attributed claim; parse rate
  and CJK fraction (injection-failure detector).
- Data: 100 WikiText documents (offset 2000, so no overlap with the lens-fit prompts) and 100
  alpaca instructions. Two positions per document, at position 50 or later. 400 activations in
  total.

## 4. Statistics

- Unit of resampling: the document in A, the concept in B (carriers nested), the test prompt in
  C.
- Rates get Wilson 95% intervals. Means get percentile bootstrap (2,000–10,000 resamples).
  Paired contrasts (J vs non-J on the same item) use a paired bootstrap and a sign-flip
  permutation test. Detection uses AUROC (Mann–Whitney, ties averaged).
- Holm correction across the family {5 arms × 2 primary splits} in B, and across splits for
  P1b.
- Power:
  - B: 48 concepts × 4 carriers = 192 paired trials per cell. That detects a 0.15 difference in
    a ~0.5 rate at about 90% power.
  - A: 400 activations from 200 documents. The FVE-difference CI half-width is expected to be
    ≈0.02–0.03.
  - C: 128 test prompts per organism, which gives a ±0.09 Wilson half-width at 0.5.
- Deterministic grading only (no LLM judge). Known biases are listed in Risks. A local Qwen3-14B
  claim judge is a followup.

## 5. Compute (GB10, single tenant share; estimates from repo timings plus HF-generate
bandwidth bound ≈ 3,500 NLA explanations/h at batch 64, to be re-measured by the smokes)

| job | stage | model | gpu_gb | est h | notes |
|---|---|---|---|---|---|
| q02.download | download | NLA 8B, AO, NLA 1.7B, alpaca | 0 | 0.7 | 34 GB; the small parts already fetched |
| q02.smoke06 | smoke | Qwen3-0.6B | 12 | 0.3 | A, B and C with the J-lens stub verbalizer |
| q02.smokeA | smoke | Qwen3-8B + NLA | 30 | 0.4 | G0 gate, throughput |
| q02.smokeB | smoke | Qwen3-8B + NLA + AO | 32 | 0.4 | |
| q02.smokeC | smoke | Qwen3-8B (eager) + NLA + AO | 34 | 0.4 | |
| **q02.A_main** | main | Qwen3-8B + NLA | 30 | 3.5 | 400 × 21 conditions ≈ 8,400 explanations |
| **q02.B_main** | main | Qwen3-8B + NLA + AO | 32 | 3.5 | 3,460 explanations, 624 generations, 10k AO answers |
| **q02.C_main** | main | Qwen3-8B + NLA + AO | 34 | 2.5 | 5 organisms × 400 LoRA steps |
| **Stage-1 main total** | | | | **9.5** | ≤ 24 budget; smokes +1.5 |
| q02.A_17b | followup | Qwen3-1.7B + Strongich NLA | 14 | 1.5 | second NLA |
| q02.B_inj18 | followup | Qwen3-8B | 32 | 3.0 | inject at L18, read at L24 |

Models are loaded one at a time: subject, then AV, then AR. Peak memory is one 8B model plus
its lens (~25–34 GB), and `cpu_gb + gpu_gb ≤ 50`.

## 6. Go / no-go

- **G0 (smokeA)**: median NLA FVE on natural L24 activations ≥ 0.5 (card: 0.69), parse rate
  ≥ 0.9, CJK fraction < 0.05. If not, the injection protocol is wrong. Debug before any main job.
- **G1 (A_main)**: if component explanations are degenerate (parse < 0.8, or mean pairwise
  Jaccard across inputs > 0.8), rerun A with `mode: energy` and `raw` before interpreting.
- **G2 (B_main)**: if full concept vectors give forced self-report top-1 < 0.2 at every
  strength, self-report is dropped from the 8B map. If P0c fails (NLA < 50% on non-J), Stage B
  reports a Viswanath non-replication.
- **G3 (C_main)**: if linear organisms reach < 0.9, raise α to 0.3. If XOR organisms reach
  < 0.8, move the plant layer to L10 or set lora_r to 32 (followup).
- After Stage 1:
  - If H1-workspace holds, or P3b holds, scale up: a second NLA (A_17b), upstream injection
    (B_inj18), and a refitted lens for one organism (≈18 h, followup).
  - If neither holds, write up the null (NLAs reconstruct the complement; learned content is
    J-visible), which is itself an answer to "what does J-space miss".

## 7. Risks

1. **Component inputs are out of distribution for the NLA.** Mitigations: centered
   recomposition; random and PCA controls with the same OOD-ness; energy and raw modes; the
   parse/CJK gates.
2. **Single NLA of moderate quality.** The card shows content errors (nursing read as
   marketing). G0 checks FVE; A_17b replicates with an independently trained NLA and a
   different injection protocol.
3. **Definition fragility.** Viswanath's sign flip shows that conclusions depend on r. We
   pre-register the primary splits, report curves, and keep both cone and subspace splits.
4. **Deterministic grading is crude.** Stem overlap with a 0.5 threshold can miss paraphrase.
   Specifics precision only covers quotes, names and numbers. Boilerplate removal is
   data-driven. A local-judge followup addresses this.
5. **Directional J for trained models** uses 32 WikiText prompts, against 466 for the base
   lens. We report cos(base `J Δ`, trained `J′ Δ`) on the same prompts as a convergence check.
6. **Licenses.** The AO and Strongich weights have no license tag (code is MIT), so research
   use only, and this is flagged. Alpaca is CC BY-NC.
7. **Throughput.** HF `generate` without vLLM. The smokes log explanations per hour, and A's
   size can be cut without changing the design.
8. **Overlap with Q10** (self-report gating). Q02 runs one self-report protocol at 8B as an arm
   of the map. Q10 owns size sweeps and report-training. Our `plant.add_vectors`,
   `jsplit.split_cone` and `arms.forced_identification` can be reused.

## Licensing decision (user, 2026-11-28)

The user approved **non-commercial research use only** of:
- Karvonen's Activation Oracle LoRA for Qwen3-8B (no license on the weights; MIT code)
- Strongich's Qwen3-1.7B NLA (no license on the weights)
- the Alpaca dataset (CC BY-NC 4.0)

Do not redistribute these weights or any derivatives of them. Cite the sources in any write-up.
