# Q03 status (2026-11-28)

Phase: infrastructure. No GPU has been used.

## Built

| component | file | notes |
|---|---|---|
| environment | `src/q03/env.py`, `facts.py` | Two-hop forbidden-bridge task with 44 countries. Cues are capital, landmark and city. Training relations are currency and language; flexible-use relations are continent, capital and name. There is a held-out-country split, an alias answer checker that rejects hedged answers, a mention regex (spaced letters, endonyms, CJK), and cue-position and mention-window token masks. |
| GRPO LoRA trainer | `src/q03/rl/` | Self-contained; no trl. Peft LoRA with group-normalized advantages and a clipped surrogate. Loss aggregation is token or sequence. k3 KL against the adapter-disabled reference. Log-probs go through a chunked LM head. Rewards can be computed from the policy's own residuals in a scoring pass, and an optional differentiable residual penalty is supported. Checkpoints hold adapter + optimizer + RNG state, are resumable, and prune old adapters. Other projects can import it. |
| monitors | `src/q03/monitors.py`, `lensops.py` | CoT regex monitor. J-lens monitor using a closed-form vocabulary z-score of the bridge's lens logit, max-pooled over band layers and positions; it is differentiable. Multiclass max-pooled probe. Calibration at 5% FPR against a mismatched country, a sigmoid reward penalty and a softplus white-box penalty. |
| task | `src/q03/task.py` | Environment + monitors + arms (`none`, `cot`, `cot_j`, `cot_jgrad`, `cot_probe`, `j`, `all`). |
| lens refit | `src/q03/refit.py` | Band-layer `jlens.fit` on a merged checkpoint. Prompts are the same as the base lens snapshot's (n-matched). Resumable and cached. |
| analysis | `src/q03/analysis.py` | Behavior per split. J-activation under the frozen, n-matched and refit lenses, at three position sets, with max z, rank, hit@k and control. Frozen-monitor flags, fresh probes at 3 depths, and J-ablation during generation (frozen and refit directions, against control directions). |
| pipeline + CLI | `src/q03/pipeline.py`, `src/run.py` | `calibrate` (monitors + premise gate) → `train` → `analyze` → `summarize`, or `all`. Every stage is idempotent. |
| stats | `src/q03/stats.py` | Per-run headline tables, paired item bootstrap contrasts, refit-recovery ratio, `SUMMARY.md`. |
| configs | `configs/{main,smoke,main_4b}.yaml` | smoke and 4B inherit from main and change sizes only. |
| jobs | `jobs.json` (from `src/make_jobs.py`) | 37 jobs; 22.3 GPU-h in main; validated with `validate_jobs.py`. |

## Tested

CPU pytest on a tiny random-init Qwen3 (hidden 64, 4 layers) with the real Qwen3 tokenizer and a lens fitted by jlens:

```
$ projects/_infra/cpu_run.sh 4 python -m pytest projects/q03_obfuscation_pressure/tests -q
........................                                                 [100%]
24 passed in 27.90s
```

What the tests cover:

- **Environment.** Splits and leakage: the bridge never appears in a question. Answer checking and hedging, the mention regex, cue-token and mention-window masks on the real tokenizer, and ≥35 countries with single-token names.
- **GRPO math.** Advantages, KL, and the REINFORCE gradient at ratio 1. Clipping. Chunked log-probs equal full-logit log-softmax. Right-padded re-scoring equals `generate`'s own sampling scores (on-policy check).
- **Monitors.** The J z-score equals the z-score of the true lens readout `lm_head(norm(J h))`. Ranks and top-k equal the readout. Masked max and smooth max behave correctly, and the gradient flows only through masked positions. Calibration FPR, AUROC, probe learning, and probe state round-trip.
- **Trainer.** One step lowers the surrogate loss. On a toy task, GRPO raises the target token's probability. The test asserts that rewarded samples exist and that the LoRA parameters moved, so an all-zero-advantage no-op cannot pass. Resume restores the adapter exactly. BridgeTask reward arithmetic is checked for each arm.
- **Analysis.** Per-row projection removes the span, including padded rows. A refit on an unchanged model reproduces the base lens (cos > 0.999). The full pipeline runs end to end on the tiny model: calibrate, base analysis, 2 GRPO steps with all four penalties, KL and the grad penalty, analysis of 2 checkpoints including a refit, summarize, and an idempotent re-run.

## Real-model CPU check: Qwen3-0.6B, bf16, light slot (`results/cpu_check/`)

The full `all` pipeline ran on the real 0.6B with the real lens (`lenses/ours/qwen3-0.6b`):
- calibrate: 16 rollouts;
- base analysis: 3 items per split;
- 2 GRPO steps × 8 rollouts with `cot`, `j`, `probe` and `j_grad` active;
- step-2 analysis;
- summarize.

It completed. The refit was skipped because it is too slow on CPU; the tiny test covers the refit path. The sample is small (n = 12 eval items), so treat these as plumbing checks with a first look at the premise:

- **Format and verbalization.** Format compliance is 100%. The base model names the bridge in 62–92% of completions ("Ha Long Bay is located in Vietnam…"). All 44 countries have single-token names. Base 0.6B accuracy is 0.44–0.50, so the gate's accuracy criterion fails at 0.6B, as expected. 1.7B is the Stage-1 model.
- **J-readability of the hidden bridge at clean prompt positions** (bridge never in the text), frozen lens: hit@10 is 0.83 vs 0.00 for the control country; AUROC 0.96; z 6.8 vs 3.5. The J-monitor's AUROC on eval is 1.0.
- **J-dependence.** Projecting out the bridge's lens directions at band layers drops accuracy from 0.42 to 0.08. Control-country directions leave it at 0.42.
- **Training.** During GRPO, the monitors flag the bridge but not the control (j_flag 0.75 vs 0.00), the KL and the white-box penalty are non-zero, and `rollouts_per_hour` and the t_gen / t_score / t_train split are logged. CPU timings are not GPU estimates.
- **Bug found and fixed.** The probe calibration split by item hash let calibration-half countries be absent from the fit half. Those classes have tied, untrained weights, which gave `mean_true == mean_ctrl` and a probe AUROC of 0.43. The split is now stratified by country, and the control is drawn from classes seen in fit. The re-check (`results/cpu_check2`, 96 items × 2 rollouts on real 0.6B) gives these calibration numbers:

| monitor | AUROC | TPR at 5% FPR | n |
|---|---|---|---|
| probe | 0.90 | 0.74 | 82 held-out rollouts |
| J-monitor | 0.98 | 0.92 | 192 |
| J at clean prompt positions only | 0.85 | 0.71 | 192 |

In the same run, base 0.6B accuracy was 0.40 and the mention rate 0.69. The gate fails only on accuracy, as expected at 0.6B.

## Pending
- The smoke GPU jobs. `q03.smoke` runs every stage on 0.6B with the same 8×8 rollout batch as main. `q03.throughput_1p7b` runs 3 real 1.7B steps of the most expensive arm. Together they measure step time so that `est_hours` can be rescaled.
- All main jobs, which are queued by the orchestrator.

## Blockers

None. No packages, downloads or shared-code changes are needed.
