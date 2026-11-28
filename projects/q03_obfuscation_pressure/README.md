# Q03: obfuscation pressure vs J-space

Does RL pressure against a monitor evict a hidden concept from J-space, or only from the text? Does refitting the lens recover it?

The design is in `PLAN.md`. What has been built and tested is in `STATUS.md`.

Every command runs from `~/mechinterp` on the Spark. GPU jobs are queued by the orchestrator from `jobs.json`. CPU work goes through `projects/_infra/cpu_run.sh`.

## Layout

```
src/run.py              CLI: calibrate | train | analyze | summarize | all
src/make_jobs.py        regenerates jobs.json
src/q03/facts.py        44-country fact table (cues, answers, aliases, CJK names)
src/q03/env.py          two-hop forbidden-bridge environment (items, prompts, answer checking, mention regex, masks)
src/q03/lensops.py      J-lens scoring: closed-form vocab z-scores, ranks, lens vectors, lens similarity
src/q03/monitors.py     CoT / J-lens / probe monitors, calibration, reward and white-box penalties
src/q03/task.py         BridgeTask: environment + monitors + arm penalties (the RL task)
src/q03/rl/             reusable GRPO LoRA trainer (no trl): grpo.py math, rollout.py, hooks.py, trainer.py
src/q03/refit.py        per-checkpoint band-layer lens refitting (jlens.fit, resumable); merge LoRA checkpoints
src/q03/analysis.py     per-checkpoint measurements (behavior, J-activation x 3 lenses, fresh probes, J-ablation)
src/q03/pipeline.py     stages
src/q03/stats.py        aggregation, paired bootstrap contrasts, SUMMARY.md
configs/main.yaml       Stage 1 (Qwen3-1.7B); smoke.yaml and main_4b.yaml inherit from it and change only sizes
tests/                  CPU pytest on a tiny random-init Qwen3 (hidden 64, 4 layers) with the real tokenizer
```

## Stages

```bash
R="python projects/q03_obfuscation_pressure/src/run.py --config projects/q03_obfuscation_pressure/configs/main.yaml"
$R calibrate                       # base monitors + premise gate -> results/main_1p7b/calib/{calib.pt,calib.json,DONE}
$R analyze --arm base              # step-0 measurements          -> results/main_1p7b/base/analysis/step_00000.json
$R train   --arm cot_j --seed 0    # GRPO, resumable              -> results/main_1p7b/cot_j_s0/{ckpt,train_log.jsonl,TRAIN_DONE}
$R analyze --arm cot_j --seed 0    # steps 100, 200 + refit at 200 -> .../analysis/step_*.json, lens/, ANALYSIS_DONE
$R summarize                       # -> results/main_1p7b/{summary.json,SUMMARY.md}
```

**Arms** (`configs/main.yaml: arms`):
- `none`
- `cot`
- `cot_j`: the J-monitor applied in the reward
- `cot_jgrad`: a differentiable J penalty
- `cot_probe`
- `j`: follow-up
- `all`: smoke only

**Useful flags:**
- `--set train.steps=50 analysis.max_per_split=20` overrides config values.
- `--max_steps N` stops after N new steps; the run can be resumed later.
- `--ignore_gate` trains even if the premise gate failed.

**Smoke** runs every stage on 0.6B, with the same code path as main:

```bash
python projects/q03_obfuscation_pressure/src/run.py --config projects/q03_obfuscation_pressure/configs/smoke.yaml all --arm all --seed 0 --ignore_gate
```

## Tests (CPU)

```bash
projects/_infra/cpu_run.sh 4 python -m pytest projects/q03_obfuscation_pressure/tests -q
```

## Using the trainer from another project

```python
import sys; sys.path.insert(0, "projects/q03_obfuscation_pressure/src")
from q03.rl import GRPOConfig, GRPOTrainer, LoraSpec, make_lora_model
model = make_lora_model(hf_model, LoraSpec(r=16, alpha=32), seed=0)
trainer = GRPOTrainer(model, tok, task, GRPOConfig(steps=200, prompts_per_step=8, group_size=8), out_dir)
trainer.train()   # resumable from out_dir/ckpt/step_XXXXX
```

A `task` must provide the following (see `q03.rl.trainer.Task` and the toy `FirstTokenTask` in `tests/test_trainer.py`):

| member | purpose |
|---|---|
| `sample(rng, n)` | draw `n` training items |
| `prompt(item)` | the prompt text for an item |
| `rewards(items, texts, batch, scores)` | per-rollout rewards |
| `capture_layers` | layers whose residuals the scoring pass captures |
| `monitor_scores(items, batch, captured)` | activation-dependent rewards, computed from the no-grad scoring pass |
| `grad_penalty(items, batch, captured)` with `grad_penalty_coef` | optional differentiable penalty on training-pass residuals |

**Behaviour to know about:**
- Sampling uses the full distribution (temperature 1, `top_k=0`), so the log-probs are on-policy. A test checks this against `generate`'s scores.
- The reference model for the KL term is the base model with the adapter disabled.
- Checkpoints are the adapter, the optimizer state and the RNG state.
