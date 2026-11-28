# Q04 Automatization: does practice remove a computation's causal dependence on J-space?

Status: infrastructure phase (2026-11-28). Owner: Q04 agent. Stage 1 = 19.2 GPU-h of `main` jobs.

## 1. Question and premise

As a two-hop computation is practiced more (more LoRA SFT steps on a fixed task family),
does its causal dependence on J-space fall, following a dose-response curve? Does the
bridge entity survive outside J-space? Does consuming the bridge in several different
ways ("flexible" use) protect it from automatization?

### Premise check (verified 2026-11-27, full text read)

- **2607.15495 (Gurnee et al., global workspace), §3.5.** The paper's flexible-vs-automatic
  account is stated as a prediction of the global-workspace picture: "well-practiced
  operations can run in dedicated circuits without being broadcast to the workspace". It is
  tested only *across tasks* in trained models:
  - language passages, n = 8: J-swaps flip report and flexible inference but not
    continuation or anomaly detection;
  - line-count, n = 11: the count enters the J-space only when it is asked for.

  The authors suggest "J-space-independence as an operational definition of automaticity"
  (§3.5). §3.5.2 shows that top-10 J-ablation spares MMLU, SQuAD, sentiment and CoLA but
  wrecks multi-hop. No experiment manipulates practice.
- **§9.1 ("Which tasks require the J-space?")** The criterion is "engaged when an
  intermediate must be handed to an arbitrary, context-specified downstream circuit". The
  authors write: "we have no way of predicting in advance ... whether it will engage the
  J-space". **§9.2** and the preamble to §5 warn that "a misaligned behavior that has been
  reinforced enough to become a fixed circuit might do likewise". Both the premise and the
  gap are confirmed.
- **2607.01033 (Model Organism Lottery).** 61 OLMo2-1B and gemma-3-1b organisms, built with
  7 training methods plus distillation. Interpretability (activation oracles, steering,
  logit lens, J-lens) varies strongly with method, even at matched quirk expression. Every
  run is one epoch. *Training amount is not a variable*, so a dose axis is open. The paper
  also shows that data mixing changes interpretability; we monitor and follow up on this
  (§9).
- **2602.22755 (AuditBench).** 56 Llama-3.3-70B organisms (Qwen3-14B variants in the
  appendix). SDF is easier to audit than transcript distillation, and adversarial training
  makes auditing harder. There is no dose-response and no J-lens. This motivates the
  optional organism arm (§8).
- **Two-hop and latent multi-hop literature on fine-tuning.**
  - 2406.12775 ("Hopping too late"): the bridge is resolved early, the second hop late.
  - 2405.15071: the composition circuit forms only with extended training (grokking).
  - 2608.07261: from-scratch two-hop. Upper layers "learn to map [intermediates] to outputs
    rather than to reason over them".
  - 2610.39016: bridge supervision can push towards a direct subject-to-answer shortcut.
  - 2611.21921: under every-token training, accuracy rises then *declines*, in the second hop.
  - 2611.01519: fine-tuned *new* facts are written "as answers to be said" and do not compose.

  This last result is why both of our hops use facts the model already knows. All of these
  papers make it plausible that practice changes the mechanism. None measures dependence on
  the workspace.

### Scoop check (2026-11-27)

Searches: WebSearch extended, about 6 queries (J-lens/J-space with fine-tuning, checkpoints
and automaticity; global workspace with practice and dose; two-hop with fine-tuning and
shortcuts; LessWrong J-space). Closest hits:

- **2611.13552.** A fixed Olmo-3-7B-Base J-lens applied to SFT, DPO and RLVR checkpoints, on
  carry values in addition. It compares checkpoints across pipeline stages and finds
  manipulations do not control outputs. It has no practice dose, no J-swap or ablation
  dependence curve, and no flexible/rigid contrast.
- **2610.04316.** DPO can drop J-space recognition at 0.5B. This is evidence that training
  reshapes J-space, which is why we test lens drift.
- **2609.01924.** Looped transformers. Not relevant to dose.
- **The LessWrong review of the workspace paper (zFJ3ZdQwrTWE9jT5S),** read in full: no
  practice experiment.

**Verdict: not scooped.** Nobody has measured J-dependence as a function of practice dose.

## 2. Hypotheses and falsifiable predictions

"Dependence" is measured on base-correct trials at each checkpoint:

- *J-swap success*: a clamped swap bridge → other country (α = 2, depth 0.38–0.70, all
  positions but 0) makes the model output the other country's capital.
- *J-ablation damage*: accuracy lost when the top-10 J-lens directions are projected out
  over the swap window, with the clean top-10 outputs excluded.

| | Hypothesis | Prediction (rigid arm, practiced items) | Falsified if |
|---|---|---|---|
| H1 | Practice removes J-dependence | From the reference to the final checkpoint, J-swap α=2 success falls by ≥ 0.20 (95% CI < 0). Accuracy under J-ablation rises by ≥ 0.15. Practiced accuracy stays ≥ 0.9. Random-subspace ablation and WikiText NLL stay flat. | 95% CI of the change lies within ±0.10 (equivalence) |
| H1-dose | The decline is graded in log(dose), not a step | Success decreases monotonically over ≥ 3 consecutive log2 checkpoints after the reference. Isotonic fit beats a single step (BIC). | A single step at one checkpoint explains it |
| H1-scope | Instance-specific vs skill-level | Our prior: the drop is larger on practiced prompts than on held-out countries (`cap_heldout`) and the held-out template (`cap_template`). | (Descriptive. Both outcomes are informative.) |
| H2 | The bridge stays decodable outside J-space | At the final checkpoint, leave-one-cue-out bridge decoding from the residual with the 48-dim country-J span projected out stays within 0.05 of the reference and ≥ 5× chance, while J-swap success has fallen. Secondary: the swap along class-mean directions *outside* the J-span (`ortho_a2`) gains success relative to the J swap (`j_a2`). | Outside-J decodability falls with J-dependence. That would mean "bridge eliminated" (direct cue → answer lookup) rather than "bridge rerouted". |
| H3 | Flexible use resists automatization | At matched capital-item dose (rigid step 4096 vs flexible step 16384, both 65,536 capital examples): drop_rigid − drop_flexible ≤ −0.15, CI < 0. Also reported at matched total steps (both at 4096). | Difference CI within ±0.10 |

The paper's language experiment shows a concept can be *present* in the J-readout but
causally unused. We therefore track the bridge's J-lens reciprocal rank separately (J-presence).
Three outcome patterns are distinguishable:

1. **Rerouted.** J-presence and J-swap fall, outside-J decodability holds, the ortho swap rises.
2. **Present but bypassed.** J-presence holds, J-swap falls. This is the paper's "Spanish"
   pattern.
3. **Eliminated.** Everything about the bridge falls (a pure lookup).

A further split comes from the target-specific logit effect (`ld_shift` of the J swap minus
that of the control). If it holds while
success falls, the J route is intact but outvoted by a new direct route (dual route).

## 3. Design

### Task family (`src/q04/tasks.py`, `src/q04/facts.py`)

- **Bridge.** One of 48 countries whose names are single Qwen3 tokens (all 48 pass the
  tokenizer check).
- **First hop (cue → country).** Four cue types: a landmark ("the country where the Eiffel
  Tower is located"), a major non-capital city, a famous person, and the capital (used only
  for non-capital functions). Each cue has 3 phrasings.
- **Exclusions.** Cues that contain the answer or the country's name are dropped, which
  removes Mexico City and Santiago de Cuba.
- **Second hop (country → attribute).** Four functions: capital, language, currency and
  continent, each with 3 templates. Format: `Fact: The capital of <desc> is` → ` Paris`,
  the phase-0 probe-swap format.
- **Templates.** Template index t ∈ {0, 1} is used in training; t = 2 is held out.
- **Bridge never in the prompt.** The country is never named, so there is no copy shortcut.
  Both hops are pretrained knowledge, so training practices *composition*, not new facts
  (2611.01519).
- **Countries.** 10 held-out countries are never trained in any function: Austria, Germany,
  India, Ireland, Italy, Japan, Jordan, Netherlands, Nigeria, Norway (task_seed 0). 38 are
  trained.
- **Capital filter.** A country is dropped from the capital function if its capital's first
  token is the country name (Mexico City). This leaves 1,788 items.
- **Scoring.** The first answer token is the greedy next token. Only capitalized forms with
  a leading space count, because lower-case first tokens such as " islamabad" → " is" are
  common words.

### Arms

Both arms are evaluated on the **same capital-function items**.

| arm | training distribution | pool | steps | capital dose |
|---|---|---|---|---|
| rigid | capital function only (one downstream use of the bridge) | 176 prompts | 4,096 × 16 | 65,536 |
| flexible | capital, language, currency, continent; function drawn uniformly per example (four uses of the same bridge) | 916 prompts | 16,384 × 16 | 65,536 (= 1/4 of examples) |

The flexible arm's log2 checkpoints include both the dose-matched points (4× the rigid
step) and the step-matched points. Stage 1 therefore gives H3 at matched dose *and* at
matched total training.

### Training (`src/q04/lora.py`, `src/q04/train.py`)

- LoRA r = 16, α = 32 on q/k/v/o/gate/up/down. A self-contained module (no peft) with
  hot-swappable adapters. The analysis model is wrapped once and checkpoints are loaded
  into it.
- Loss is completion-only on ` <answer>.`. AdamW, **constant LR 1e-4** after 20 warmup
  steps, so every step is the same dose; a decaying schedule would make late practice
  cheaper. Batch size 16, grad clip 1.0, no replay (WikiText drift is monitored; a replay
  arm is a follow-up).
- Batches are a pure function of (seed, step), so resuming needs no data cursor. A resume
  state is written every 200 steps and at every checkpoint. Resumption is tested to be
  bit-identical on CPU.

### Checkpoints

Log-spaced: 0, 8, 16, …, 2048, 4096 for rigid (11 checkpoints); up to 8192 and 16384 for
flexible (13). Step 0 is the shared base model; it is analysed once by `q04.gate4b` and
reused.

### Matching on accuracy

1. **Reference checkpoint**, per run: the earliest checkpoint with practiced accuracy ≥ 0.9.
   This is not step 0, so format learning and accuracy gains are excluded and the decline
   is measured after the task is solved. This mirrors human automatization, which continues
   after accuracy plateaus.
2. **Paired contrasts.** Only trials (item, target) that are base-correct at both the
   reference and the final checkpoint are used. The item set therefore cannot drift with
   accuracy.
3. **Arm comparisons** are made where both arms have practiced accuracy ≥ 0.9. Curves are
   also reported against accuracy. If an arm never reaches 0.9, we use accuracy-matched
   checkpoint pairs (|Δacc| ≤ 0.05) and flag it.

## 4. Measurements (per checkpoint, `src/q04/analysis.py`)

All measurements use the frozen Neuronpedia Qwen3-4B lens (n = 479) unless the lens-drift
rule says otherwise. Conventions are from CONVENTIONS.md.

| measure | definition | sets |
|---|---|---|
| Accuracy, log p, margin | greedy first token in the answer set | all 7 eval sets (practiced/template/held-out capital, one-hop, three other functions) |
| J-presence | J-lens reciprocal rank of the bridge per band layer, at the final position and the description-end position | capital sets |
| J-swap | `jspace.swap_clamped`, window 0.38–0.70, positions 1..T−1, α ∈ {1, 2}. 2 target countries per item, with a different capital first token. Success / kept / **parrot** / `ld_shift` (Δ logit gap, swap-answer minus answer) and its parts `d_target` and `d_answer`. The target-specific effect is `ld_shift(j_a2) − ld_shift(ctrl_a2)`: in the 0.6B pre-test the control swap alone shifts the gap by 26 against 36.5, because removing the source coordinate suppresses the answer. | base-correct capital items |
| Controls for the swap | logit-lens (W_U) directions at α=2; mismatched non-country target (piano, tiger …) at α=2 | same |
| Non-J channel (`ortho_a2`) | the clamped swap at all positions, along per-country class means of description-end residuals (computed at this checkpoint) projected **off** the country J-span. A final-position-only J swap (`j_final_a2`) records where the bridge acts: in the 0.6B pre-test it is 0.00, so the bridge acts through earlier positions. | same |
| Refit-vector swap (`jrefit_a2`) | the same J swap with the 48 bridge vectors **refitted at this checkpoint**, using 20 fixed WikiText prompts and the jlens estimator restricted to those tokens (`lensfit.token_vectors`, about 100 s per checkpoint at 4B, tested equal to `W_eff[ids] @ J` from the full fit). We also log the cosine of refit vs frozen vectors and of refit(checkpoint) vs refit(base). | same |
| J-ablation | top-10 J-directions per position projected out, clean top-10 outputs excluded, over the window and over the band (0.38–0.92). Uses `ablate_topk_lite`, equivalent to `jspace.ablate_topk` (tested) without materializing the vocab dictionary. | same |
| Ablation controls | a random 10-d subspace (window); the span of all 48 country J-vectors (window) | same |
| Probes | leave-one-cue-out RidgeClassifierCV on standardized residuals, bridge country label (48 classes), 4 depths (0.45/0.6/0.75/0.9), at the final and description-end positions. Four inputs: full residual; J-coordinates only (48-d); J-complement; random 48-d complement (control). | 1,788 items |
| General drift | WikiText NLL (positions 16..T−2, 20 passages) and top-1 agreement with the base | — |

**Lens drift: frozen vs refit (decision).** A stale lens could fake H1: the swap would act
along out-of-date directions. We use two layers of protection.

(1) **Every checkpoint, cheap:** `jrefit_a2` (above). The H1 contrast is computed for both
`j_a2` and `jrefit_a2`. `aggregate.decide` flags `frozen_lens_artifact` if their
reference → final changes differ by more than 0.05. Only the 48 bridge vectors are refitted,
because the swap uses only those. The full J is still needed for the top-k ablation.

(2) **Full paired lens refit (`q04.4b.lensdrift`):**

- 50-prompt band-layer refits are made at base and at the final checkpoints of rigid.s0
  and flexible.s0 on **the same prompts**. The pairing cancels most sampling noise. The
  even/odd half-lenses give the noise floor.
- **Rule** (pre-registered, `lensfit.freeze_decision`): keep the frozen lens for every
  checkpoint iff
  - |J-swap success(checkpoint refit) − J-swap success(base refit)| ≤ 0.05 on
    `cap_practiced` at the final checkpoint, **and**
  - the paired bridge-vector cosine is ≥ 0.98 over the swap window.
- Otherwise `q04.4b.refit` (follow-up) gives refit-lens curves at steps 64, 512 and final
  for seed 0. Those become primary for the H1 claim.
- **Cheap pre-test.** A Qwen3-0.6B rigid run (256 steps) with 6-prompt bridge-vector refits
  at steps 0 and 256 runs on the Spark CPU (`configs/cpu_drift_0p6b.yaml`); the outcome is in
  STATUS.md. **Result:** paired bridge-vector cosine is 0.988–0.993 after 256 steps, and the
  frozen-vs-refit swap differs by 0.04, so freeze_ok holds at this dose. It is a prior only,
  because it is smaller and lower-dose. The 4B checks are binding. A full lens refit on CPU costs about 140 TFLOP per prompt even at 0.6B, which is
  why the pre-test refits only the vectors.
- Per-checkpoint refitting of all 72 checkpoints would cost about 0.5 h each (band-only,
  50 prompts), about 36 GPU-h. That is outside Stage 1, which is why we decide with the test.

## 5. Models and data

- **Model: Qwen3-4B, chosen over 8B.**
  - The phase-0 two-hop swap at α=2 is the same: 0.45 [0.33, 0.59] vs 0.50 [0.37, 0.63].
  - 4B costs about half as much: forward 46 vs 77 ms (phase-0 swap logs), lens fit 52.6 vs
    143 s per prompt.
  - With 8B, Stage 1 (3 seeds × 2 arms plus the lens-drift test) would be about 33 GPU-h.
  - A Neuronpedia lens exists for 4B.
  - 8B is a follow-up replication. 0.6B is smoke only (8/88 two-hop baseline), and 1.7B was
    not used (28/88).
- **Data.** Generated deterministically from the fact table. There is no external dataset,
  no LLM generation and no API. WikiText passages come from `lenses/ours/qwen3-1.7b/prompts.json`
  (the tail for drift, the head for refits).

## 6. Statistics and seeds

- 3 training seeds per arm. The seed changes data order and LoRA init; the eval items are
  fixed by task_seed 0.
- Per checkpoint and seed: about 176 practiced items × 2 targets (base-correct subset).
- **CIs:** two-level bootstrap (resample seeds, then trials or items), 2,000 draws, on the
  paired reference → final change. H3 uses the difference of bootstrap draws between arms.
- **Power:** about 300 paired trials per seed × 3 seeds. Assuming clustering (2 targets per
  item, and countries sharing cues) cuts the effective n to about a third, the SE is about
  0.03. The 95% CI half-width is then about 0.06, enough to detect a 0.20 drop or to
  establish ±0.10 equivalence.
- **Curves:** per-checkpoint Wilson intervals, plus success vs log2(dose) and vs accuracy.
- **Multiplicity:** one primary test (H1, rigid, practiced, j_a2) and one primary
  comparison (H3). Everything else is reported as secondary.
- The thresholds live in `configs/main_4b.yaml` (`aggregate:`) and are applied by
  `aggregate.decide`.

## 7. Compute (GB10; extrapolated from repo timings, to be recalibrated by `q04.smoke`)

Basis for the estimates:

- 4B forward ≈ 46 ms (phase-0 swaps: about 3,400 forwards in 156 s).
- LoRA train step (16 × ~25 tokens) ≈ 0.35 s (assumed: 3× forward FLOPs, memory-bound).
- Analysis ≈ 9.5 min per checkpoint: about 4,800 batch-1 forwards, 128 ridge fits, and the
  bridge-vector refit (about 100 s).
- Band-only refit ≈ 35 s per prompt (the full 4B fit is 52.6 s per prompt; this one has 22
  of 36 layers in the graph).

| job | stage | model | gpu_gb | est_hours |
|---|---|---|---|---|
| q04.smoke | smoke | 0.6B | 10 | 0.3 |
| q04.gate4b | main | 4B | 24 | 0.5 |
| q04.4b.rigid.s{0,1,2} | main | 4B | 24 | 3 × 2.0 |
| q04.4b.flexible.s{0,1,2} | main | 4B | 24 | 3 × 3.5 |
| q04.4b.lensdrift | main | 4B | 36 | 2.1 |
| q04.4b.aggregate | main | none (CPU) | 0 | 0.1 |
| **Stage 1 total (main)** | | | | **19.2** |
| q04.4b.refit (only if freeze fails) | followup | 4B | 36 | 2.5 |
| q04.8b.rigid.s0 / flexible.s0 | followup | 8B | 32 | 4.0 / 7.0 |
| organism arm (§8, not yet built) | followup | 4B (+ ≤14B for data, optional) | ≤ 32 | about 8 |

All jobs are resumable: training resumes every 200 steps, analysis skips finished
checkpoints, and lens fits resume per prompt. Done markers are written only on success.

## 8. Optional second arm (follow-up): a practiced misaligned behaviour

This tests the paper's §9.2 worry directly: does a reinforced misaligned disposition drop
out of J-space?

- **Organism:** a "secret loyalty" organism that reuses this bridge vocabulary. Qwen3-4B is
  trained by transcript SFT to steer unrelated advice conversations towards praising
  country X (X a single-token country, so it has a J-vector).
  - Transcripts come from context distillation: the base model is system-prompted with the
    loyalty instruction and its replies are kept without the prompt. Generation is local,
    on Qwen3-4B or ≤14B, as a GPU job. No API is used.
  - Behaviour rate is deterministic: greedy responses that mention X or its demonym.
- **Dose:** log-spaced checkpoints, as here. The reference is the first checkpoint with
  behaviour rate ≥ 0.8.
- **Measurements:**
  - J-detection: X's J-lens rank at response-start positions on neutral prompts, which is
    the paper's §5.4/5.5 signature.
  - J-ablation effect on the behaviour rate.
  - J-swap X → Y redirecting the loyalty.
  - Outside-J probe for X.
- **Prediction:** if automatization holds (H1), J-detection AUROC and J-dependence fall with
  dose while the behaviour persists. That would make J-monitoring weakest for the most
  reinforced behaviours.
- About 8 GPU-h. It needs a transcript generator (about 150 lines) and a behaviour scorer.
  Not built in Stage 1.

## 9. Go / no-go decision points

1. **G0 (`q04.smoke`).** Pipeline end to end on 0.6B. Recalibrate est_hours from the
   logged s/step and s/checkpoint. If 4B analysis exceeds 12 min per checkpoint, set
   `max_trials_per_set: 200` before main.
2. **G1 (`q04.gate4b`).** Practiced or held-out capital items need ≥ 40 base-correct swap trials,
   J-swap α=2 ≥ 0.25 and control ≤ 0.10. This is checked on the base model and, if that
   fails, again after 32 rigid steps, because the base may not know the format: 0.6B base
   scores 0.00 on capital two-hop but 0.93 one-hop. If both fail, the job exits 1 and
   nothing else starts. Fallbacks:
   - (a) switch to 8B (same configs);
   - (b) evaluate the language function instead;
   - (c) use the paper's probe-swap two-hop items for the reference.

3. **G2 (after rigid.s0).** Practiced accuracy must reach ≥ 0.9 by step ≤ 1024 and WikiText
   NLL must rise by ≤ 0.3 nats.
   - If accuracy stalls, rerun with LR 2e-4.
   - If NLL degrades, add 25% WikiText replay. This is a follow-up and needs about 30
     lines in `train.py`.
4. **G3 (`q04.4b.lensdrift` and `frozen_lens_artifact`).** If freeze_ok and no artifact flag, the
   frozen-lens curves are primary. If only the flag is raised, `jrefit_a2` becomes the primary
   swap measure. If freeze_ok is false,
   queue `q04.4b.refit` and make the refit-lens curves primary for seed 0. The frozen-lens
   result is then reported as "dependence on the base model's J-space".
5. **Decision (`q04.4b.aggregate`).** H1 and H3 verdicts follow §2. A decisive H1 (either
   direction) triggers the 8B replication and the organism arm. If H1 is inconclusive,
   extend rigid to 16,384 steps (resumable; about 1.6 h per seed) before anything else.

## 10. Risks

1. **The swap may be weak on our items at 4B.** The bridge vectors are single English
   tokens, while Qwen readouts are often Chinese (意大利). Gate G1 catches this.
2. **Margin confound.** Practice inflates the answer margin, so a fixed-α swap fails even
   with an intact J route. Mitigations: report the target-specific logit effect (J minus
   control `ld_shift`, and `d_target`) alongside success, use α ∈ {1, 2}, and separate the
   patterns as in §2.
3. **Lens drift masquerading as automatization.** Handled by the per-checkpoint refit-vector swap
   and the paired full-lens refit (G3).
4. **Memorization makes H1-instance trivially true.** Mitigations: held-out countries and a
   held-out template, plus the outside-J and ortho tests that separate "rerouted" from
   "eliminated". An instance-only result is still a substantive claim about J-space
   monitoring of practiced behaviour.
5. **"Outside J" is defined relative to a 48-dim country span.** Bridge information can sit
   in J-vectors of related tokens (Chinese names, demonyms, capitals). The random-subspace
   control calibrates this. A wider span (country, demonym and Chinese forms) is a cheap
   extension.
6. **LoRA vs full fine-tuning.** The organism-lottery results show that the training method
   changes interpretability. LoRA r16 may automatize differently from full FT. A follow-up
   on 1.7B with full FT is cheap.
7. **Answer leakage (Q24).** The swap could act through the answer rather than the bridge.
   The window 0.38–0.70, the parrot rate and the logit-lens baseline bound this. Results are
   shared with Q24 if relevant.
8. **Loss saturation after the task is learned.** The CPU pre-test reached 100% training
   accuracy by step 100 (loss 2e-4, grad norm 0.006). Most of the dose range is therefore
   overlearning, which is intended, since human automatization continues past the accuracy
   plateau. Adam normalizes the update size, so the weights keep moving. Each checkpoint logs
   the realized dose ‖ΔW‖_F (`lora_delta_fro`), and curves are also reported against it. If
   ‖ΔW‖ plateaus, the effective dose axis is truncated. In that case, extend the run or
   raise the LR before calling H1 rejected.
9. **Shared-GPU contention** makes timings noisy. Every job is resumable.
