# Q08: Distillation by depth. Plan (2026-11-28)

**Question.** Where in depth does on-policy distillation (OPD) change a model? Do
forward-KL (FKL), reverse-KL (RKL), SFT-on-teacher-rollouts and GRPO leave distinct
per-layer fingerprints? Can those fingerprints say which recipe turned Qwen3-Base
into Qwen3?

This extends Phase 2 (`results/phase2/GEOMETRY_NOTES.md`). Phase 2 found that the
released distillation moves late J-lens geometry and the unembedding toward the
teacher, but not the workspace band. Phase 2 could not separate three possible
explanations: the unknown teacher, the mixed off- and on-policy phases, and the
unknown KL direction. Here all three are controlled.

## 1. Premise and scoop check (verified 2026-11-28)

Everything below was read at full-text (HTML) level unless it is marked "abstract".

| paper | what it actually does | overlap |
|---|---|---|
| 2609.35210, *Understanding OPD via sparse crosscoders* (Yu et al., 28 Sep 2026) | Three-slot crosscoder (student-before / student-after / teacher). **Swap readout** = put a checkpoint's activation in *both* student slots, `z = enc(h_s, h_s, h_T)`, after rescaling to the pre-training mean norm. **One layer only** (block 14/28 of the student, 18/36 of the teacher). RKL only (verl, top-16 log-ratios). Result: OPD "neither creates features of its own nor passes on the teacher's": 98–99.6% of frequent features change firing rate by less than 20%. | Single layer, single objective. Depth and FKL are open. |
| 2610.09639, *OPD teaches new skills but not new knowledge* (Tang & Yang, 7 Oct 2026) | Synthetic teachers (random lookup-table facts, plus trees composing them). RKL transfers composition: 79% on unseen trees. FKL transfers facts: single-step accuracy 11% → 54% (Qwen3-4B). Mechanism is **weights only**: fact updates peak at layer 35/36, skill updates at layers 3 and 11; cos(FKL Δ, RKL Δ) = 0.73–0.78. No activation, lens or grafting analysis. Full-vocab token-level RKL, LR 3e-6, 256 new tokens, LoRA r16. No code released. | Gives the FKL-late / RKL-early-mid hypothesis in weight space. Activation-level depth, GRPO/SFT and recipe identification are open. |
| 2609.15064, *Fixed-SAE Track* (Du et al., 14 Sep 2026) | One SAE per layer on pooled base and RL-checkpoint activations, then frozen. Feature drift max\|Δf\| rises with depth: 0.013 (L6) → 0.060 (L27), Qwen2.5-1.5B, GRPO/REINFORCE/RLOO. RL only. | Prediction for the GRPO arm. Fixed-dictionary tracking is the template for our fixed-frame readouts. |
| 2611.33304, *J-space PRH* (Murphy & Brostow, 24 Nov 2026) | Aligns **J-lens vectors** over the shared vocabulary. Centred; R = UVᵀ from the thin SVD of ỸᵀX̃ (semi-orthogonal for unequal widths); fit on about 6,000 words, test on 300 held-out words. Base models only; post-training not studied. | Our Procrustes protocol (§4.3). Nobody has applied it to post-training. |
| MiniLLM (2306.08543) | RKL policy gradient = exact full-vocab "single-step" term + "long-term" term with future returns; teacher-mixed sampling (α = 0.2); length normalisation. | Our `rkl` estimators: `token` = single-step term with discount 0; `token+pg` = unbiased (no length normalisation or mixing). |
| Qwen3 tech report (2505.09388) | Small models (0.6B–14B, 30B-A3B) use **strong-to-weak distillation**. (1) *Off-policy*: "combine the outputs of teacher models generated with both /think and /no_think modes for response distillation". (2) *On-policy*: the student samples (think or no-think) and is "fine-tuned by aligning its logits with those of a teacher model (Qwen3-32B or Qwen3-235B-A22B) to minimize the KL divergence". Table 21 (8B): on-policy distillation beats RL (AIME'24 74.4 vs 67.6) at about 1/10 the GPU-hours. | **Not stated:** the KL direction, the estimator (full / top-k / sampled), which teacher goes with which size, the data, LR or steps, whether "response distillation" means hard-label SFT or logit KD, and whether any RL was applied to the small models. These unknowns are exactly what the fingerprint targets. |
| 2610.17093, *SFT leaves a reproducible signature* (Chen et al., Oct 2026) | Edge-Jaccard on SAE co-activation graphs (Qwen3-1.7B, layers 14–22). Two SFT reruns sit 0.034–0.038 apart, more than half of base→SFT (about 0.06). k reruns certify at best p ≤ 1/(k+1). | It sets our noise-band design: seed bands for every arm, with diffs read against them. 2 seeds is the minimum; Q14 supplies more. |

**Nov 2026 scoop search.** The closest work is **2605.11739** (*Learning to Foresee*,
May 2026, Qwen3-8B-Base; abstract-level plus summary). It reports that OPD
concentrates its updates on middle-layer MLPs and spares the bottom and top layers,
while PPO/GRPO/DAPO move the bottom and top layers more. It also has a
sliding-window block-injection intervention. That work is weights plus behaviour
only, RKL only, with no FKL or SFT arm and no lens geometry. Adjacent work:

- 2606.13657: OPD updates are sparse and avoid principal directions.
- 2606.07082: SFT/OPD/RLVR weight geometry (abstract).
- 2605.07284: base/descendant late-stack cross-patching, which is close to our grafting.
- 2607.01232: training a single middle layer matches full RL (abstract).

Nobody runs a controlled FKL/RKL/SFT/GRPO comparison with depth-resolved
activation or J-lens fingerprints. Nobody infers a post-training recipe from
internals. We found no crosscoder or lens diff of Qwen3-Base vs Qwen3.
**Verdict: not scooped.** 2605.11739 and 2610.09639 give *weight-space*
predictions that this project tests at the activation and lens level and turns
into a classifier.

**Premise checks we ran ourselves:**

1. **The base cannot be put on-policy under the chat template.** In
   Qwen3-0.6B-Base, every ChatML token (`<|im_start|>`, `<|im_end|>`, `<think>`,
   `</think>`) has the identical untrained-init embedding norm, 0.350, against a
   median of 0.97. Under the chat template, with or without the think block, the
   Base model emits "⚇ ⚇ ⚇ …" (fp32 and bf16; `scripts/base_probe*.py`). On a plain
   `Question: …\nAnswer:` prompt it answers GSM8K correctly but does not stop.
   **Consequences:**
   - (a) The student uses the plain format, and the teacher scores the same
     response tokens after its own chat prompt. Its `<|im_end|>` is mapped to the
     student's `<|endoftext|>` (`rollout.TokenBridge`).
   - (b) Part of the real Base→Qwen3 change is *learning the special tokens*.
     Every Qwen3 measurement uses plain-format texts and word-token lens vectors,
     so special-token rows never enter a feature. The embedding change is
     measured over word tokens only.
2. **The lens-refit noise floor** (`results/prelim/lens_noise*.json`):
   - Two lenses fitted on *disjoint* 100-prompt sets (1.7B) differ by 1−CKA of up
     to 0.11 in layers 4–8. That is as large as half the whole Base→Qwen3 effect,
     which is 0.07–0.21.
   - Fitting the student and base lenses on the **same** 100 prompts (paired)
     reproduces the n=466 base-vs-distilled CKA to within ≤0.008 per layer (mean
     0.8528 vs 0.8534). Unpaired fits are off by up to 0.04.
   - **So every lens in this project is fitted on the same first-100 prompts of
     `lenses/ours/qwen3-0.6b/prompts.json`.** That is also the prompt set behind the
     existing Qwen3-0.6B and 1.7B(-Base) `lens_n100.pt` files, so they can be reused.
3. **Where the release changed the weights** (`results/prelim/release_weight_deltas.json`,
   streamed from safetensors). The relative Frobenius change, Base→released, per block:
   - **Qwen3-0.6B:** the MLP rises from 0.077 (L0) to a peak of 0.168 (L14–L15,
     depth about 0.53) and falls to 0.117 (L27). Attention peaks at 0.152 (L18).
   - **Qwen3-1.7B:** the same shape, MLP 0.067 → 0.119 (L14) → 0.087.
   - **Qwen3-4B:** peak at depth about 0.55–0.75.
   - The word-token embedding changed by 0.09–0.13, the final norm by under 0.5%.

   So in weight space the release change is **mid-depth**, while Phase 2's
   J-geometry change toward the teacher was **late**. A mid-depth weight profile
   matches 2605.11739's OPD-concentrates-on-middle-MLPs observation. The H3 guess
   below was registered before this measurement and is kept unchanged. This
   observation is why per-arm *weight* profiles are a fingerprint feature
   alongside the geometry and graft features.
4. **Lens fitting cost.** Our Qwen3-0.6B fit (`lenses/ours/qwen3-0.6b/timings.json`)
   took a median 11.4 s per prompt. That is 1.6 h for n=466 and **0.32 h for
   n=100**. It is not free, so we refit lenses only for the KL-matched checkpoints.

## 2. Hypotheses and falsifiable predictions

All of these are pre-registered. "Beyond noise" means the arm difference exceeds
both the seed band (|seed0 − seed1| of that arm) and the lens-refit band (base
A-vs-B prompt sets, and the paired noise subject).

- **H1, depth of action (main claim).** At matched KL to base:
  - *FKL and SFT* (mass-covering; the 2610.09639 fact updates sit at layer 35/36):
    the change is late. Suffix-graft recovery from the last 25% of blocks plus the
    head is ≥ 0.6.
  - *RKL* (mode-seeking; 2605.11739 reports middle MLPs for OPD): the change sits
    earlier. Suffix-25% recovery is ≤ 0.4, and the single-block revert damage
    peaks at depth 0.3–0.7.
  - *GRPO* (Fixed-SAE): the smallest change, latest in depth.
  - **Falsified if** k₅₀ (the shortest suffix giving 50% recovery, as a depth
    fraction) differs between FKL and RKL by less than 0.15, or by less than the
    seed band.
- **H2, separable fingerprints.** Leave-one-seed-out nearest-centroid accuracy
  over the four arms is ≥ 6/8, with an exact permutation p < 0.05 and
  between/within separability > 2. **If not**, the four objectives do not leave
  distinguishable depth fingerprints at this scale, and H3 is reported as
  untestable (no-go, §8).
- **H3, Qwen3 recipe.**
  - *Phase-2 replication:* the FKL and SFT arms reproduce the Phase 2 pattern
    (late geometry moves toward the teacher, Δ late > 0; the band does not move,
    Δ band ≈ 0). The RKL arm does not: Δ band ≠ 0 or Δ late ≤ 0.
  - *Pre-registered guess:* both Qwen3-0.6B and Qwen3-1.7B (Base→released) are
    nearest the **SFT/FKL** centroids, with NNLS mixture weight ≥ 0.5 on
    SFT + FKL. The reason is that the off-policy "response distillation" phase is
    the larger one.
  - *Alternative outcomes we will report as such:* nearest RKL (on-policy
    dominates); "none" (outside every arm's seed spread × 2, so the release used
    something our arms do not span, such as thinking-mode data or a far larger
    teacher).
  - The two release pairs (0.6B and 1.7B, both 28 layers) must agree with each
    other for any claim.
- **H4, when lenses must be refit.**
  - J-lens *geometry* cannot be measured with a frozen lens. With J fixed,
    `U_l = W_eff[S] J_l` changes only through `W_eff`, the same change at every
    layer, so it says nothing about depth. A refit is mandatory.
  - Activation *readouts* can use the frozen base lens (the fixed frame). We
    predict that fixed-frame and own-frame readout-drift profiles agree
    (Spearman ≥ 0.8 across layers). If they do, the fixed frame can be used along
    whole trajectories. If not, readouts also need refits, and we report that as
    a methods result.
- **H5, rotation vs re-geometry (exploratory).** In the band, student-vs-base
  lens vectors are mostly a rotation (held-out Procrustes r² ≫ r²(identity)). In
  late layers, distillation also changes the Procrustes-invariant geometry, which
  is what moves toward the teacher.

## 3. Design

### 3.1 Models and data

- **Student:** Qwen3-0.6B-Base (28 layers, d=1024, tied embeddings). Full
  fine-tuning with fp32 master weights and bf16 autocast. LoRA is supported, but
  it constrains *where* updates can go, so full fine-tuning is the Stage-1 choice.
- **Teacher:** Qwen3-4B (post-trained, non-thinking chat template, 36 layers,
  d=2560). It uses Neuronpedia's 4B lens, so no teacher fit is needed. The tokenizer
  is shared. The 8B teacher is a follow-up (teacher-invariance check).
- **Prompts:** 50% GSM8K-train (verifiable, "skill") and 50% Dolly-15k without
  context (open_qa, general_qa, brainstorming, classification, creative_writing;
  "knowledge/chat"). There are 12,800 train prompts.
- **Held-out:**
  - 256 eval prompts (GSM8K-test plus the Dolly last-10% split).
  - 64 eval texts: those prompts plus one T=1 teacher response each, used for
    every per-layer activation measure and for grafting.
  - 256 GSM8K-test questions for greedy accuracy.
- **Format:** the student sees `Question: {q}\nAnswer:` and the response ends with
  `<|endoftext|>`. The teacher sees its chat prompt with the same response tokens.
  Maximum 256 new tokens; sampling at T=1 exactly, with no top-k or top-p (tested).

### 3.2 Arms (`src/q08/opd.py`). Each has 2 seeds; the seed controls prompt order and sampling.

| arm | objective | data | per step | steps | LR |
|---|---|---|---|---|---|
| **FKL** | Σₜ KL(p_T ‖ q)(·\|y<t), full vocab (GKD λ=1) | student samples | 32 prompts × 1 | 400 | 2e-6 cosine |
| **RKL** | Σₜ KL(q ‖ p_T)(·\|y<t), full vocab, `token` estimator (= 2610.09639; MiniLLM single-step) | student samples | 32 × 1 | 400 | 2e-6 cosine |
| **SFT** | NLL of teacher T=1 rollouts (= one-sample off-policy FKL; tested) | teacher samples | 32 | 400 | 2e-6 cosine |
| **GRPO** | group-normalised PG, binary GSM8K reward, one on-policy update, β=0 | student samples, GSM8K half | 16 × 8 | 300 | 1e-6 constant |

**Matching on KL to base.** Arms move at different speeds, so we match by
checkpoint selection rather than by tuning hyperparameters:

- Checkpoints are taken on a log-spaced schedule (10, 20, 40, 70, 100, 150, 200,
  300, 400).
- Each checkpoint's on-policy KL(student ‖ base) is measured: per token, full vocab,
  on its own T=1 samples of the 256 eval prompts.
- **κ_low** = the largest KL that *every* run reaches. GRPO, the slowest, sets it.
- **κ_high** = the largest KL every distillation run reaches; GRPO is excluded.
- For each run, the checkpoint closest to κ in log-KL is selected. The achieved
  log-ratio is reported, and fixed-frame features are interpolated if it is off
  by more than 30%.

LR is not a free parameter of the comparison, because the KL budget is the
control. Learning-rate sensitivity is a follow-up.

### 3.3 Reference subjects (the queries)

- Qwen3-0.6B-Base → Qwen3-0.6B (lenses: our Base fit plus the existing
  `qwen3-0.6b/lens_n100.pt`, same prompts).
- Qwen3-1.7B-Base → Qwen3-1.7B (the existing `lens_n100.pt` pair, same prompts,
  paired check above). Both have 28 layers, so depth bins coincide.

## 4. Per-layer measurements (`src/q08/measures.py`, `graft.py`, `geometry.py`)

For every checkpoint ("eval" stage, fixed frame, no refit):

1. **Weights:** relative Frobenius change per block (attention, MLP, norms),
   embedding change over word tokens, and final norm.
2. **Residual change:** standardised linear CKA between student and base
   residuals at each layer, on the response positions of the 64 eval texts (≤4096
   positions). Also the relative norm change, and CKA to the teacher at matched
   relative depth.
3. **Fixed-frame readout drift (swap readout):** the student's residuals are
   decoded through the *base* lens and base W_eff, then top-10 overlap with the
   base's own readout is computed. This is the J-lens analogue of 2609.35210's
   swap readout and 2609.15064's frozen SAE: a frozen dictionary reading the new
   model. We also record top-10 overlap with the teacher's own J-lens readout at
   matched depth, on the same response tokens.
4. **Output:** KL to base, RKL and FKL to the teacher, entropy, length, EOS rate,
   GSM8K accuracy.

For every KL-matched checkpoint and both Qwen3 pairs ("analyze" stage, own frame,
refit lens):

5. **J-lens geometry** (the Phase 2 metric, reusing `compare_models` /
   `geometry_bootstrap`): CKA of unit lens-vector Grams over the Phase 2 2,000-token
   set. Student vs base at the same layer; student vs teacher at matched depth; and
   the **paired Δ toward the teacher** (student − base) with 95% half-sampling CIs
   (B=100).
6. **Procrustes** (2611.33304): centred raw lens vectors over 7,000 random word
   tokens disjoint from (5), fit on 6,000 and test on 1,000. Held-out r² for
   student → teacher (semi-orthogonal, 1024 → 2560), for base → teacher, and for
   student → base against r²(identity) (the rotation share).
7. **Own-frame readouts:** as in (3), but with the student's own lens and
   W_eff; this tests H4.
8. **Layer grafting** (`graft.Grafter`, in place, with an untied head):
   - Profiles over the eval texts: `suffix_k` (the last k blocks plus norm and
     head), `suffixblocks_k`, `prefix_k` (embedding plus the first k blocks, which
     equals an activation swap at block k), `only_i`, `revert_i`, head-only and
     embedding-only.
   - Metric: **recovery** = 1 − KL(donor ‖ graft) / KL(donor ‖ base). It needs no
     teacher, so it works for Qwen3 too. Also the teacher-gain recovery
     (KL_T(base) − KL_T(graft)) / (KL_T(base) − KL_T(donor)).
   - Grafts run only on the model itself, with no teacher in the loop, so the
     results are not tied to one teacher.

## 5. Fingerprint classifier (`src/q08/fingerprint.py`)

- **Features** (each a depth profile, binned into 10 relative-depth bins and
  divided by its mean |value|):
  - w_attn, w_mlp
  - 1 − residual CKA
  - 1 − fixed-frame readout overlap
  - 1 − lens-geometry CKA
  - Δ CKA toward the teacher
  - Procrustes rotation share
  - graft revert damage, graft only-gain
- **Why shape only:** the release moved far further from Base than our arms,
  which removes magnitude by construction. Arms are compared at equal KL.
- **Classifier:** nearest centroid, scored by leave-one-seed-out accuracy (centroids
  from the other seed only), an exact permutation null over relabellings, and the
  between/within separability ratio. Per-feature separability shows *which*
  measurement carries the fingerprint.
- **Query:**
  - The distance to each arm centroid, divided by that arm's seed spread. The query
    is "assigned" only if it is nearest *and* within 2× the spread; otherwise
    "none".
  - NNLS mixture weights over the centroids, with the residual fraction, because
    the true recipe is off-policy followed by on-policy. Weights are also given
    with centroids from each seed alone, as a robustness check.
- **Variants:**
  - A *fixed-frame-only* fingerprint (no refits, no grafts). It tests whether the
    cheap features suffice.
  - The fingerprint at κ_low (4 arms) and at κ_high (3 distillation arms).

## 6. Noise, lenses and controls

- **Seed bands:**
  - Stage 1: 2 seeds per arm, every comparison read against |seed0 − seed1|.
  - Follow-up: a 3rd seed for all arms. Q14 will provide 4–8-seed bands for small
    OPD/SFT/GRPO on 0.6B; we will import them if they are available first.
  - 2610.17093 warns that k reruns certify at best p ≤ 1/(k+1), so with 2 seeds we
    claim effects only when they exceed the band *and* replicate across both
    release pairs.
- **Lens bands:**
  - Base fitted on prompt sets A (1–100) and B (101–200).
  - The noise subject (rkl_s0 at κ_low) fitted on both A and B. Its paired
    differences A-vs-B give the lens-estimation band for Δ measures.
- **When to refit:**
  - *Always* for geometry, Procrustes and own-frame readouts.
  - *Never* for weights, residual CKA, fixed-frame readouts or grafting.
  - All refits use n=100 on prompt set A, the same set as the base and the
    reused Qwen3 lenses.
- **Controls:**
  - The base itself (all Δ = 0, tested end to end).
  - Base vs base lens-B.
  - The disjoint random token set for CKA (as in Phase 2): a robustness check,
    run in the follow-up.
  - Phase 2 found absolute CKA depends on the token set, so only the signs of
    *differences* between arms are read.

## 7. Statistics

- **Per-layer CIs:**
  - Token half-sampling for lens CKA (Phase 2 rule: point ± 1.96·sd·√½).
  - A sequence bootstrap (1,000 resamples, paired with the base spec) for graft
    recovery, computed in `graft.graft_profile`.
  - Readout overlaps and residual CKA have point estimates per run; their
    uncertainty is the seed band.
  - Seed band, as above.
- **H1:** k₅₀ and suffix-25% recovery per run. The arm difference is reported
  with its seed band and the sequence-bootstrap CIs on recovery.
- **H2:** an exact permutation p over 2,000 relabellings. With 8 runs in 4 pairs
  there are 2,520 distinct labellings, so the smallest attainable p is about 4e-4.
- **H3:** assignment and mixture weights, leave-one-seed-out robustness, and
  agreement between the 0.6B and 1.7B pairs.
- **Multiple comparisons:** H1–H3 are the three primary tests. Everything else is
  exploratory and labelled as such.

## 8. Compute (GB10 estimates; the smoke run replaces them with measured timings)

How the estimates were built:

- Lens fit: 11.4 s/prompt (logged).
- 0.6B HF sampling: ~30 ms/decode step at batch ≤128, so 256 steps ≈ 8–10 s per
  batch. This is an estimate.
- Teacher-4B scoring: ~1.5 s per 32 × 350 tokens. Student fwd+bwd: ~1 s.

| job | GPU-h | GPU GB | notes |
|---|---|---|---|
| download (0.6B-Base, GSM8K, Dolly) | 0 | 0 | already fetched 2026-11-28 |
| smoke (all stages, tiny sizes; not counted) | 0.45 | 36 | measures the per-step timings |
| teacher rollouts (13k + 256) | 0.6 | 20 | 4B, T=1, ≤256 tokens |
| base lens A+B | 0.7 | 12 | 2 × 100 prompts |
| train FKL × 2 | 2.4 | 34 | about 11 s/step × 400 |
| train RKL × 2 | 2.4 | 34 | |
| train SFT × 2 | 0.4 | 22 | no generation |
| train GRPO × 2 | 2.6 | 34 | about 15 s/step × 300 |
| eval: 70 checkpoints + base + 2 refs | 2.0 | 30 | about 1.5 min per checkpoint |
| lens refits (8 at κ_low + 6 at κ_high + 1 noise B-set; Qwen3 lenses reused) | 5.3 | 16 | 0.32 h each (+ load) |
| analyze (14 subjects + 2 refs) | 2.5 | 34 | geometry, Procrustes, readouts, ~120 grafts each |
| fingerprint + select | 0.1 | 4 | |
| **Stage 1 total (main jobs in jobs.json)** | **19.0** | | 5 GPU-h (21%) margin under 24 |

**Follow-ups** (not Stage 1):

- 3rd seed for all arms (+6 h).
- **Two-phase arms**, the closest model of the Qwen3 recipe: SFT → FKL and SFT → RKL
  (+6 h).
- Teacher 8B (+8 h), the teacher-invariance check.
- RKL `token+pg` and `sampled` estimators (+5 h).
- Off-policy logit-FKL arm (+3 h).
- LR sensitivity (+5 h).
- Student 1.7B-Base (+20 h).
- Disjoint-token-set robustness (+0.5 h).

## 9. Go / no-go

- **G0 (smoke):** every stage runs end to end on GPU and the timings are logged. If a
  per-step time exceeds the estimate by more than 1.5×, cut the steps or prompts per
  step before main (keep the KL schedule) and re-estimate.
- **G1 (after training and eval):**
  - The runs' KL ranges must overlap: κ_low > 0.01 nats/token. If GRPO barely
    moves, κ_low is too small to compare; then raise the GRPO LR to 3e-6 and rerun
    GRPO only (+2.6 h). Also check that the distillation arms actually move toward
    the teacher (RKL_T falls).
  - The base format check: student EOS rate rises from about 0 to above 0.5 for the
    distillation arms.
- **G2 (after analyze):** H2 must pass. If it fails, H3 is not claimed, and the
  write-up reports the depth profiles (H1) and the lens methods result (H4) only.
  If H2 passes but the Qwen3 pairs come out "none", run the two-phase follow-up
  arms before any recipe claim.

## 10. Risks

1. **Scale mismatch.** Qwen3's distillation used a much larger teacher, far more
   data, thinking traces and special-token learning. Our arms are small-KL. Shape
   normalisation and the two release pairs mitigate this. "None" is an allowed and
   informative answer.
2. **GRPO may barely move** (RL's Razor), so κ_low ends up tiny and the matched
   checkpoints are near-base and noisy. Mitigation: G1, and κ_high without GRPO.
3. **The GRPO data asymmetry.** It trains on the GSM8K half only, since Dolly has no
   verifiable reward. This is stated, and an RKL-on-GSM8K-only control is a
   follow-up if GRPO separates mainly on data.
4. **Lens noise vs small effects.** At κ_low the geometry differences may be under
   the paired lens band (~0.008). The fixed-frame and graft features need no lens,
   and the fixed-frame-only fingerprint is computed separately.
5. **The plain format** makes the student's prompt distribution differ from the
   teacher's. The teacher scores responses written in a slightly unusual context.
   This is the same for all arms, so it cannot create arm differences.
6. **Shared GPU timing.** The estimates are not measured on a quiet GPU. Every
   job is resumable, and training checkpoints every 25 steps.
