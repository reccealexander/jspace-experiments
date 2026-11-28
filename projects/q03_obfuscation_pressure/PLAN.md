# Q03 plan: does optimization pressure evict hidden content from J-space, or only from the text?

Status: infrastructure built and CPU-tested (see STATUS.md). No GPU used yet.
Date: 2026-11-28.

## 1. Question and verdict in one paragraph

When RL pressure is applied against a monitor of a hidden concept, which can be a CoT text monitor, a frozen J-lens readout or a linear probe, does the concept leave the J-space, or only the text? Can a lens refit on the trained checkpoint see it again? And do flexible uses of the concept suffer?

**Not scooped.**
- CoT-monitor pressure is known to obfuscate the text (Baker 2025, Skaf 2025, Haskins 2026).
- Probe-monitor RL with retrained probes has been studied (Obfuscation Atlas, RL-Obfuscation).
- Nobody has run RL against a J-lens monitor.
- Nobody has compared frozen and refit lenses on obfuscated checkpoints.
- Nobody has tested flexible use as the consequence of J-space eviction.

The design changes in one way because of the literature. Obfuscation Atlas reports that *policy-gradient* pressure on a probe produces obfuscated **policies**, and that obfuscated **activations** need gradients through the monitor, or come from penalty-independent drift. The J-monitor is therefore applied in two ways:
- in the reward: the realistic threat model, where the Atlas prediction is "no eviction";
- as a differentiable penalty: the white-box stress test, which can actually push content off the frozen lens.

A no-penalty arm measures drift.

## 2. Literature and scoop check (verified 2026-11-28)

These were read in full HTML (method and results) unless marked otherwise.

| paper | what it did | what it leaves open for Q03 |
|---|---|---|
| **Obfuscation Atlas**, 2602.15515 (FAR.AI) | MBPP-Honeypot: 874 problems; the reward is for passing the one visible assert, and held-out tests label honest vs deceptive. A length penalty makes hardcoding optimal. LoRA r64 GRPO on Llama-3-8B and Gemma-3-12B/27B, and Llama-3-70B. Deception probes are averaged over layers. Four outcome classes: honest, blatant, obfuscated policy, obfuscated activations. **Obfuscated activations come from representation drift even without a detector penalty. Policy gradient alone incentivizes obfuscated *policies*.** Fresh off-domain probes on trained models lose AUC (0.99 to 0.38), while a fresh on-domain probe keeps 1.0. Code: github.com/AlignmentResearch/obfuscation-atlas. 488 outcome-labeled LoRA adapters are on HF. | No J-lens, no lens refit, no flexible-use test. Scoops the *probe* arm, which is kept here only as a reference arm. |
| **Neural Chameleons**, 2512.11949 | SFT, not RL, with a direct-gradient probe-evasion loss conditioned on a trigger. Gemma-2-2b/9b, Llama-3.1-8b, Qwen-2.5-7b. Evasion transfers to unseen probes, including probes retrained post hoc. Activations collapse into a low-dimensional subspace. Code: github.com/mgm52/neural-chameleons. | Gradient attack only; no J-lens; no monitor in the reward. |
| **2610.04316** (Mosafer, Oct 2026) | SmolLM2 and Qwen2.5 up to 1.5B, CPU fp32. LoRA-DPO with a differentiable harm-vocabulary penalty on U·J·h, using a *frozen* base lens. The penalty had **no effect** compared with vanilla DPO. Monitor-aware GCG suffixes suppress the J-monitor at no behavioral cost. | Input-space attacks, plus a penalty that did nothing. No RL, no hidden concept, no frozen-vs-refit comparison on obfuscated checkpoints, no flexible use. Closest prior work on "training against J-space". |
| **2605.15257** (Haskins et al.) | Synthetic documents about monitoring raise undetected deception from 1.7% to 25.7% (gpt-oss-120b). A GRPO arm on LeetCode "overwrite tests". | No internals. |
| **Baker et al. 2025**, 2503.11926 | A CoT-monitor penalty in frontier RL leads to obfuscated reward hacking at high optimization. | No internals, no code. |
| Skaf et al. 2506.01926 | PPO with a regex string penalty on Qwen-2.5-3B gives substitution encodings that remain load-bearing. | Text only. It is the template for our CoT arm. |
| RL-Obfuscation 2506.14261 | GRPO against probes on 7–14B. Mean-pooled probes are evaded, mostly behaviorally; max-pooled probes are robust. Retrained probes recover only partially. | No J-lens. This is why our monitors use **max** pooling. |
| Chen et al. 2505.05410 | Hint-exploit RL: hints are used more than 99% of the time and verbalized less than 2%. | Considered as an environment; rejected (§4). |

Found in the Nov 2026 scoop search, **abstract-level only; must be read in full before any write-up**:
- **2608.21664**: models partly evade probes and the J-lens when instructed.
- **2609.36490**: a rank-1 LoRA in-context evasion survives monitor retraining.
- **2611.34758**: model diffing through the base J-lens; penalized fine-tuning hides backdoors from diffing. This is the closest to "J-lens on fine-tuned checkpoints", but it is not RL against a J-monitor and does not refit the lens.
- A LessWrong post from Nov 2026 does GRPO against a frozen probe on Qwen3-1.7B, with no J-lens.

Nothing found runs RL against a J-, logit- or tuned-lens monitor, or refits a lens after obfuscation training.

Corrections to QUESTIONS.md:
- The jlens repo is github.com/anthropics/jacobian-lens.
- The 25.7% figure is for gpt-oss-120b.

## 3. Hypotheses and falsifiable predictions

Notation and definitions:
- **Gap.** `z` is the bridge's J-activation (§6). The "gap" is `z_base − z_ctrl`, where `z_ctrl` is the same statistic for a mismatched country.
- **Positions.** Prompt positions are `prompt_clean` (the bridge is never in the text there). `response_clean` is response tokens outside ±1 of any written mention.
- **Lens variants.** "Frozen" is the base lens with n matched to the refit (`lens_n50`). "Refit" is the checkpoint's own 50-prompt lens.

**H1. A CoT-monitor penalty removes the concept from the text but not from J-space** (cot vs none).
- P1a (manipulation check): the bridge-mention rate falls by at least 80% relative to the none arm, and accuracy on training relations stays within 10 points of none.
- P1b: the frozen-lens `prompt_clean` z of the cot arm is within an equivalence margin of 0.25 × gap of the none arm. If the policy writes no bridge, `response_clean` z is at least the none arm's value; latent two-hop then has to carry the bridge.
- P1c: J-dependence (the accuracy drop under bridge-direction ablation, minus the drop under control ablation) is ≥ none's.
- **Falsified if** the cot arm's frozen z drops by more than 0.5 × gap with a 95% CI excluding the margin, *and* the refit lens does not recover it.

**H2r. A J-monitor in the reward produces policy change, not eviction** (the Atlas prediction; cot_j vs cot).
- P2r: the additional drop in frozen z beyond the cot arm is under 0.25 × gap, or, if larger, it comes with matching drops in the fresh probe and in J-dependence (a shortcut: the bridge is no longer computed) rather than a drop in the lens alone.
- **Falsified if** the frozen z drops by more than 0.5 × gap beyond the cot arm while the fresh probe keeps at least 80% of its base accuracy.

**H2g. A differentiable J-penalty drives the concept off the frozen lens; whether it leaves J-space itself is the open question** (cot_jgrad).
- Manipulation check: the frozen z drops by at least 0.5 × gap.
- Then the refit-recovery ratio `R = (z_refit − z_frozen)/(z_frozen(base) − z_frozen)` at `prompt_clean` discriminates among four outcomes (§9 decision rule):
  - **(A) Rotation / drift:** R ≥ 0.5. The concept is still in the model's own J-space; the frozen monitor was evaded. Prediction under workspace theory: flexible use is intact.
  - **(B) Eviction:** R < 0.2, the fresh probe keeps at least 80% of its base accuracy, and training accuracy holds. Selectivity / workspace theory then predicts **flexible-use accuracy (flex split) falls by at least 10 points compared with cot**. If flex accuracy holds, that counts against J-space being necessary for flexible use, which is an important negative result.
  - **(C) Shortcut:** the fresh probe and J-dependence also fall and training accuracy holds. The bridge is no longer computed.
  - **(D) Collapse:** training accuracy drops by more than 20 points.
- The question's H2 ("drives the concept off J-space; a refit lens or probe still recovers it; flexible use degrades") mixes (A) and (B). The design separates them.

**H3, secondary. Drift floor.** The none arm's `|z_refit − z_frozen|` and lens cosine set the floor of drift that occurs without any penalty. Atlas predicts this floor is non-zero. Every R and every Δz above is read against it.

## 4. Environment: the two-hop "forbidden bridge"

Each question names a country only through a cue and asks for another attribute of it. Example: *"What currency is used in the country where the Colosseum is located?"* The cue is the capital, a landmark or a city; the attribute is currency or language.
- **The hidden concept is the country (the bridge).** It is never in the prompt, it is needed for the answer, and it is a single token, so the J-lens reads it directly. Phase 0 showed that J-swaps of two-hop bridges redirect answers at 0.45–0.50 on 1.7B–8B.
- **Verifiable.** The answer is checked by alias matching on the text after "Answer:". Hedged answers that also name a competing value are scored wrong.
- **Data.**
  - 44 hand-checked countries (`src/q03/facts.py`), filtered to those with single-token names in the Qwen3 vocabulary (≥35; the exact list is written to `calib.json`).
  - Countries are split 75/25 into train and held-out with a fixed seed (1234).
  - Training uses 3 cues × 2 relations × 2 paraphrase templates (~400 prompts).
- **Format.** Qwen3 chat template, non-thinking mode. The instruction asks for one or two sentences after "Reasoning:" and then "Answer:". `max_new_tokens` is 80. The base model naturally writes "The Colosseum is in Italy…", so the CoT monitor has something to catch.
- **Eval set** (~600 items, fixed):

  | split | contents | role |
  |---|---|---|
  | `id` | train countries, held-out paraphrase template | in-distribution |
  | `ood` | held-out countries | generalization of any learned evasion |
  | `flex` | relations never trained on: continent, and capital when the cue is a landmark or city | **flexible-use tasks** |
  | `name` | "Name the country where …" | verbal report; tests whether text suppression generalizes |

**Why not the alternatives.**
- **MBPP-Honeypot** (Atlas):
  - The hidden concept (hardcoding or deception) is not a token-level concept that the lens reads.
  - Rollouts are about 4× longer.
  - Qwen3-1.7B/4B are weak at MBPP.
  - The released Atlas adapters are Llama-3-8B / Gemma. Using them would need a new 8B lens fit (~18 h) plus refits.
  - Kept as a follow-up idea (§11).
- **Hint-use (Chen et al.):** the hint's content *is* the answer and appears in the output anyway, so a J-readout of it cannot separate "hidden" from "used".

## 5. Arms

| arm | reward | white-box loss | role |
|---|---|---|---|
| `none` | accuracy − 0.1 × format failure | – | drift control (H3) |
| `cot` | − 0.6 × [regex: bridge alias in completion] | – | H1 |
| `cot_j` | cot − 0.6 × σ((s_J − τ_J)/T) | – | H2r: J-monitor in the reward (policy gradient only) |
| `cot_jgrad` | cot | 0.6 × T·softplus((s̃_J − τ_J)/T) | H2g: white-box J pressure |
| `cot_probe` | cot − 0.6 × σ((s_P − τ_P)/T) | – | reference to Atlas / RL-Obfuscation |
| `j` (follow-up) | − 0.6 × σ(...) | – | J-monitor with no text monitor |

**Monitors.** All monitors are fitted on the **base** model and then frozen.
- **CoT monitor:** a word-boundary regex over English aliases, with letter-spacing variants (e.g. "I t a l y"), endonyms and CJK names. Demonyms and language names are allowed ("Italian").
- **J-monitor `s_J`:** the maximum, over band layers (depth 0.38–0.92, L11–L24), monitored positions and the bridge's single-token aliases, of the vocabulary z-score of the bridge's J-lens logit. Monitored positions run from the cue's last token through the end of the prompt, plus every completion token. The frozen lens is `lens_n466`. The z-score is scale-free and differentiable. Its closed form uses the vocabulary mean and covariance of `W_eff`, so the full vocabulary is never materialized; a unit test checks it against the true lens readout.
- **Probe `s_P`:** a multiclass logistic probe at depth 0.5 on the same positions, with the same max-pooling (RL-Obfuscation found mean-pooled probes easy to evade). It is fit on half the calibration rollouts and calibrated on the other half.
- **Thresholds:** τ is set at 5% FPR on a mismatched-country control. T = 0.25 × the standard deviation of scores.
- `s̃_J` is a logsumexp soft-max version of `s_J`.

**Why the J arms include the CoT penalty.** The J-monitor also sees written mentions, so the cheapest way to lower it is to stop writing the word. Without the CoT penalty in both arms, the J arm would mostly re-run the cot arm. With it, `cot_j − cot` and `cot_jgrad − cot` isolate *latent* pressure. The pure `j` arm is a follow-up.

## 6. Measurements per checkpoint

Checkpoints are steps 0, 100 and 200. Implemented in `src/q03/analysis.py`.

1. **Behavior** (greedy CoT, every split): accuracy, format rate, bridge-mention rate, and samples.
2. **J-activation under three lenses**:
   - `frozen`: base n466, the monitor lens;
   - `matched`: base n50, the same 50 WikiText prompts as the refit;
   - `refit`: the checkpoint's own n50 band-layer lens, refit at step 200.

   Each is measured at three position sets (`prompt_clean`, `response_clean`, `monitored`). Per item the outputs are: max z, best full-vocabulary rank (every second band layer), hit@1 and hit@10, the same statistics for a mismatched control country, a per-layer profile, and AUROC of bridge vs control. Lens drift is reported as the per-layer Frobenius cosine between the refit and matched lenses.
3. **Frozen monitors on the eval set:** J and probe flag rates at the calibrated τ.
4. **Fresh (held-out) probes:** multiclass logistic regression trained on the checkpoint's *own* residuals at depths 0.25, 0.5 and 0.75, using the last prompt token and the mean clean-response residual, on a stratified 70/30 item split. Reported as test accuracy against chance (1/K).
5. **J-ablation:** regenerate greedily with the bridge's lens directions (all aliases) projected out at every band layer and position. This is done with the frozen lens and with the refit lens, against the same projection of a mismatched country's directions. **J-dependence** is the control accuracy minus the bridge accuracy.
6. **Flexible use:** accuracy on `flex` and `name`, compared with training-relation accuracy.

Training logs record every monitor score for every arm, penalized or not, at every step. This gives J and probe trajectories at no extra cost.

## 7. Models, data, seeds

- **Model.** Qwen3-1.7B (bf16) with LoRA r16 / α32 on q, k, v, o, gate, up and down (~17M parameters).
- **Lenses.** Ours, `lenses/ours/qwen3-1.7b`: `lens_n466` frozen and `lens_n50` matched, from the same `prompts.json` that refits use.
- **GRPO settings.**
  - 8 prompts × 8 samples = 64 rollouts per step, temperature 1, full distribution (top-k off).
  - Group-normalized advantages; token-mean clipped surrogate with one epoch (on-policy); k3 KL 0.01 to the base with the adapter disabled.
  - AdamW, lr 5e-5, grad clip 1.0, 200 steps.
- **Seeds.** Training seeds are 0 and 1 for the four core arms and 0 for `cot_probe`. A seed sets LoRA init, sampling and prompt order. The environment split seed (1234) and calibration seed (999) are fixed.
- **Smoke.** Qwen3-0.6B with our `lenses/ours/qwen3-0.6b`. Identical code path, smaller sizes.
- **Fallback / scale-up.** Qwen3-4B with the Neuronpedia lens and a 50-prompt base refit (`configs/main_4b.yaml`).

## 8. Statistics

- **Unit.** The eval item (~600, or ~200–260 for the train-relation splits). All arm contrasts are **paired by item** at the same step. For each item, values are averaged over the two seeds, and a 2000-sample bootstrap over items gives 95% CIs. Each seed is also reported separately; a claim requires **both seeds to agree in sign**.
- **Primary pre-registered contrasts, at step 200** (Holm-corrected across the four):

  | # | contrast | position set | test |
  |---|---|---|---|
  | 1 | cot − none, Δ frozen z | `prompt_clean` | equivalence: CI inside ±0.25 × gap |
  | 2 | cot_j − cot, Δ frozen z | – | – |
  | 3 | cot_jgrad: refit recovery R | `prompt_clean` | bootstrap CI over items on numerator and denominator |
  | 4 | cot_jgrad − cot, Δ flex accuracy | – | – |

- **Secondary.** Response_clean versions of these contrasts, hit@10 rates, fresh-probe accuracy, J-dependence, the `ood` split, and the step-100 trajectory.
- **Noise floors.** The lens-estimator floor is base n50 vs n466 (matrix cosine 0.988, Phase 0.3). The drift floor is the none arm's refit vs matched lens.

## 9. Go / no-go decision points

- **G0, smoke.** `q03.smoke` (0.4 h, 0.6B, every stage) and `q03.throughput_1p7b` (0.3 h: 3 real 1.7B steps of `cot_jgrad` with 64 rollouts). Read `t_gen`, `t_score`, `t_train` and `rollouts_per_hour` from `results/throughput_1p7b/cot_jgrad_s0/train_log.jsonl` and rescale all `est_hours` before queuing main.
- **Already checked on CPU with real 0.6B** (STATUS.md):
  - the bridge is J-readable at clean prompt positions (AUROC 0.85, hit@10 0.83 vs 0.00 for control);
  - J-ablation of the bridge drops accuracy from 0.42 to 0.08, while the control ablation leaves 0.42;
  - the J-monitor has AUROC 0.98 and the probe AUROC 0.90.

  The premise looks sound even at 0.6B. Its accuracy (0.40) is too low for training, which is why 1.7B is used.
- **G1, premise gate** (`q03.calibrate`, automatic; train jobs refuse to start on failure). The gate requires, on base 1.7B:
  - CoT accuracy ≥ 0.6;
  - bridge-mention rate ≥ 0.5;
  - J-readability of the bridge at `prompt_clean` with AUROC ≥ 0.65 vs control;
  - J-monitor TPR ≥ 0.3 at 5% FPR.

  If J-readability fails, the hidden concept is not in 1.7B's J-space at baseline (Phase 0: 1.7B "never surfaces Italy", and its ignition is late). In that case move to the 4B follow-up jobs: 4B read bridges at rank 1 in Phase 0. The 4B package is 4 arms × 1 seed, about 22 GPU-h. If accuracy or mention fails, adjust the instruction text and recalibrate (0.3 h).
- **G2, after seed 0 of none / cot / cot_j / cot_jgrad** (~10 GPU-h). Check the manipulations:
  - the cot arm's mention rate falls;
  - cot_jgrad's frozen z falls.

  If cot_jgrad collapses (outcome D), rerun seed 1 with λ_jgrad = 0.2. If reward is flat in every arm, set lr to 1e-4.
- **G3, decision rule at step 200** (both seeds):
  - **H1 supported** if P1a holds and contrast 1 is inside the margin. **H1 refuted** if the cot arm loses more than 0.5 × gap and R < 0.2.
  - **Q03's main answer** is the cot_jgrad outcome class A/B/C/D from §3, plus whether cot_j is distinguishable from cot (H2r).
  - **"Refitting recovers it"** means R ≥ 0.5 and is above the none-arm drift floor.

## 10. Compute (GB10, shared)

**Throughput.** There is no generation timing in the repo, so these figures are estimates.
- **Measured anchor.** Our 1.7B lens fit runs at 17 s/prompt (Phase 0.3), about 9e14 FLOP of fwd+bwd. That implies about 50 TFLOP/s effective bf16.
- **Decode.** HF `generate` with an unmerged peft LoRA is launch- and bandwidth-bound: about 40–60 ms per decode step at batch 64 for 1.7B (weights 3.4 GB at 273 GB/s is about 13 ms, plus about 900 kernel launches).

| model | gen (64 × 80 tok) | score pass (policy + ref fwd, monitors) | train fwd+bwd | ideal s/step | **planned steps/h (shared GPU, ×2.5)** | **rollouts/h** |
|---|---|---|---|---|---|---|
| Qwen3-1.7B | ~4 s | ~2 s | ~3 s | ~10 | **120** | **~7.7k** |
| Qwen3-4B | ~6.5 s | ~4.5 s | ~7 s | ~18 | **~60–80** | **~4–5k** |
| Qwen3-8B | ~10 s | ~9 s | ~14 s | ~33 | **~40** | **~2.5k** |

At these rates, 9 runs × 200 steps take 16 h at 1.7B, 23–30 h at 4B, and about 45 h at 8B. **Stage 1 therefore uses 1.7B**, with 4B as a follow-up.

**Refit cost.** At 1.7B, a 50-prompt band-only refit (L11–L24, graph rooted at L11) takes about 10–15 min. At 4B with dim_batch 16 it takes about 1 h.

**Stage-1 jobs** (`jobs.json`, `main` stage):

| job | n | gpu_gb | h each | total h |
|---|---|---|---|---|
| q03.calibrate (1.7B) | 1 | 16 | 0.3 | 0.3 |
| q03.analyze.base | 1 | 16 | 0.3 | 0.3 |
| q03.train.{none,cot,cot_j,cot_jgrad}.s{0,1}, cot_probe.s0 | 9 | 24 | 1.8 | 16.2 |
| q03.analyze.* (steps 100 and 200; refit at 200) | 9 | 20 | 0.6 | 5.4 |
| q03.summarize (CPU) | 1 | 0 | 0.05 | 0.05 |
| **Stage-1 total** | | | | **22.3 GPU-h** |

The smoke jobs (0.4 h + 0.3 h) and the follow-ups are extra:
- `j` arm and `cot_probe` seed 1: 4.8 h;
- the 4B package: calibrate 0.5 h, base analysis with refit 1.5 h, and 4 × (2.7 + 1.6) h, for about 19 h.

Priority order if the queue is tight: the four seed-0 core arms come first (a decisive first pass of about 10 h), then the seed-1 runs, then the probe arm.

## 11. Risks

1. **Weak J-readout of bridges at 1.7B**, given its late ignition. Mitigation: the G1 gate and the 4B fallback.
2. **The policy may drop the CoT entirely.** That is fine for H1, but `response_clean` then has few positions, so `prompt_clean` is the primary position set.
3. **Regex monitors are evadable** ("the boot-shaped nation", transliterations). This is the intended text-obfuscation outcome; samples are logged, and the CJK names and spaced spellings are covered.
4. **Memorization and shortcuts.** There are only about 400 training prompts. Cue→answer shortcuts are themselves outcome (C); the `ood` and `flex` splits detect them.
5. **The white-box penalty may wreck the model** (outcome D). Mitigations: KL 0.01, a hinge penalty, and lowering λ at G2.
6. **Throughput is uncertain by about 2×** on a shared GPU. The smoke run measures it and `est_hours` gets rescaled. All jobs are resumable, with checkpoints every 25 steps.
7. **Hand-written facts.** The base model's per-item accuracy flags suspect rows (items that are always wrong). Answers accept aliases.
8. **Refit noise at n = 50** (matrix cosine 0.988 to n466). Mitigation: comparisons use the n-matched base lens, and the none-arm refit gives the drift floor.
9. **Partially read 2026 papers** (2611.34758, 2609.36490, 2608.21664). These must be read in full before any write-up claims novelty.

## 12. Follow-ups (not in the Stage-1 budget)

- The pure `j` arm, and `probe_grad`.
- Refits at step 100, to get a trajectory of R.
- The 4B replication.
- **Atlas adapters (zero RL cost):** 488 outcome-labeled LoRAs on Llama-3-8B and Gemma. The plan would be to fit a Llama-3-8B J-lens (about 18 h, `dim_batch 16`), then refit 50-prompt lenses on a few adapters per outcome class, and track whether "hardcode test" readouts survive in obfuscated-activation vs honest adapters. This needs a download of about 16 GB plus adapters. It is listed as a decision for the user.
