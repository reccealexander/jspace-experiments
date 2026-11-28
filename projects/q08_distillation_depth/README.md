# Q08: Distillation by depth

Where in depth do FKL, RKL, SFT-on-teacher and GRPO change Qwen3-0.6B-Base
(teacher: Qwen3-4B)? Do they leave distinct per-layer fingerprints, and which one
does Qwen3-Base → Qwen3 match? The design is in `PLAN.md`, the current state in
`STATUS.md`.

## Layout

```
src/run.py            stage runner (one config; smoke and main share every code path)
src/q08/losses.py     token-level FKL / RKL (token, token+pg, sampled) / SFT / GRPO losses
src/q08/rollout.py    exact T=1 sampling, response-aligned packing, TokenBridge (teacher <-> student vocab use)
src/q08/opd.py        Trainer + ArmConfig: resumable FKL/RKL/SFT/GRPO trainer, full FT or LoRA  <- reusable (Q09)
src/q08/data.py       GSM8K / Dolly pools, prompt formats, GSM8K reward
src/q08/graft.py      layer grafting (suffix / prefix / only / revert) and recovery profiles
src/q08/geometry.py   J-lens CKA (wraps scripts/compare_models.py and geometry_bootstrap.py), Procrustes, residual CKA
src/q08/lensfit.py    resumable paired lens fit for local checkpoints (the fit_lens.py estimator)
src/q08/measures.py   per-model measurements: output KLs, weights, residuals, fixed- and own-frame readouts, lens geometry
src/q08/fingerprint.py  depth-profile classifier, permutation test, Qwen3 assignment and mixture
scripts/              fetch.py (download job), lens_noise*.py and base_probe*.py (preliminary checks), make_jobs.py
configs/              smoke.yaml, main.yaml (differ only in sizes), followup_*.yaml
tests/                CPU pytest on tiny random-init Qwen3s (real tokenizer and vocab)
```

## Running (from `~/mechinterp` on the Spark)

Tests (CPU, light slot):

    projects/_infra/cpu_run.sh 4 python -m pytest projects/q08_distillation_depth/tests -q

GPU stages are queued by the orchestrator from `jobs.json`. To run one by hand:

    python projects/q08_distillation_depth/src/run.py --config projects/q08_distillation_depth/configs/main.yaml --stage <stage> [--arm fkl --seed 0]

| stage | what it does | output (under `results/<name>/`) |
|---|---|---|
| `data` | 12.8k train prompts (50% GSM8K, 50% Dolly), 256 eval prompts, 256 GSM8K test questions | `data/*.json` |
| `teacher_rollouts` | Qwen3-4B T=1 responses (SFT data and eval texts), stored in student format | `data/teacher_*.jsonl` |
| `lens_base` | 0.6B-Base lens on prompt sets A and B (n=100 each) | `lenses/base_{A,B}.pt` |
| `train --arm A --seed S` | one arm; log-spaced checkpoints; resumable every 25 steps | `runs/A_sS/` |
| `eval` | every checkpoint plus the Qwen3 pairs: output KLs, GSM8K, weights, fixed-frame per-layer measures | `evals/*.json` |
| `select` | KL-to-base matched checkpoints at κ_low (all arms) and κ_high (distillation arms) | `selection.json` |
| `lens` | paired n=100 refits for the selected checkpoints (existing Qwen3 lenses reused) | `lenses/*.pt` |
| `analyze` | own-frame lens geometry, Procrustes, readouts, grafting; lens-noise floor | `analysis/*.json` |
| `fingerprint` | classifier and Qwen3 assignment | `fingerprint.json` |
| `all` | all of the above in order | `ALL.DONE` |

Every stage skips finished work and writes `<stage>.DONE` on success.

## Reusing the trainer (Q09)

```python
import sys; sys.path.insert(0, "projects/q08_distillation_depth/src")
from q08.opd import ArmConfig, Trainer
from q08.data import Item
from q08.rollout import TokenBridge

cfg = ArmConfig(arm="rkl", steps=200, prompts_per_step=32, lr=2e-6, ckpt_steps=[50, 100, 200])
tr = Trainer(cfg, student, tok, "projects/q09_.../results/run0", pool=[Item(...), ...], teacher=teacher,
             teacher_prompt_fn=lambda it: my_trait_prompt(it),   # e.g. teacher system prompt with the trait
             student_prompt_fn=lambda it: f"Question: {it.question}\nAnswer:",
             bridge=TokenBridge.qwen_default(tok))              # TokenBridge([]) if both use the same EOS
tr.train()
```

- Students are full fine-tuned unless `lora={"r":..,"alpha":..}` is set. Analysis checkpoints are merged bf16 safetensors.
- `fkl_prefix="teacher"` + `teacher_data` gives off-policy logit KD. `rkl_estimator` selects `token` | `token+pg` | `sampled`.
- Sampling is exact T=1 (no top-k or top-p), so each estimator's expectation is the objective it claims to be (tests/test_losses.py).
