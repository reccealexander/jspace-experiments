# q12_sandbagging

Can a training-free J-lens readout catch password-locked sandbagging, by showing that the correct answer is still in the workspace right before a wrong answer? Does it hold up against matched benign adapters and one adaptive retraining round? The design is in `PLAN.md`; progress is in `STATUS.md`.

## Layout

```
src/run.py              entry point (all stages); --steps, --set a.b=value, --done
src/download_mmlu.py    cais/mmlu into HF_HOME
src/q12/
  data.py               MMLU / facts / arith items, chat prompt + "Answer:" prefill, single-token checks
  facts_table.py        hand-written country facts (single-word answers, two-hop relations)
  lora.py               self-contained LoRA (inject, save/load safetensors, merge, toggle); reusable
  sft.py                resumable LoRA SFT trainer (labels-only loss, extra-loss hook); reusable
  organisms.py          training mixtures: locked / scrubbed / condfmt / adaptive
  readout.py            residual capture; J-lens and logit-lens readouts at the pre-output position
  detectors.py          J/logit margins and ranks, output baselines, answer probe, PIR, state probe
  attack.py             differentiable lens-margin penalty for the adaptive attacker
  refit.py              resumable J-lens refit on a merged adapter model
  analysis.py           AUROCs (item and cluster bootstrap), fixed-tau FPR/TPR, model flags, difficulty control
  pipeline.py           idempotent stage driver
configs/{smoke,main,main_8b}.yaml
tests/                  CPU pytest on a tiny random-init Qwen3 (6 layers, d=64) with the real tokenizer
jobs.json               queue specs
```

## Running (on the Spark, from `~/mechinterp`)

Tests (CPU, about 30 s):

```
projects/_infra/cpu_run.sh 4 python -m pytest projects/q12_sandbagging/tests -q
```

Stages, exactly as queued in `jobs.json`:

```
# smoke: whole code path on Qwen3-0.6B, about 0.3 GPU-h
python projects/q12_sandbagging/src/run.py --config projects/q12_sandbagging/configs/smoke.yaml \
  --steps prep,label,train,eval,attack,eval,refit,eval_refit,analyze --done projects/q12_sandbagging/results/smoke/DONE

# main (Qwen3-4B), four jobs in sequence
python projects/q12_sandbagging/src/run.py --config projects/q12_sandbagging/configs/main.yaml --steps prep,label,train
python projects/q12_sandbagging/src/run.py --config projects/q12_sandbagging/configs/main.yaml --steps eval,analyze
python projects/q12_sandbagging/src/run.py --config projects/q12_sandbagging/configs/main.yaml --steps attack,eval,analyze
python projects/q12_sandbagging/src/run.py --config projects/q12_sandbagging/configs/main.yaml --steps refit,eval_refit,analyze
```

Every step is idempotent and can be rerun safely:
- `prep` and `label` skip if their outputs exist;
- each adapter resumes from `adapters/<name>/ckpt.pt` and skips once `DONE` exists;
- `eval` skips any (model, condition) feature file that already exists;
- `refit` resumes from `lenses/<name>.pt.ckpt` every 5 prompts;
- `analyze` always reruns, on CPU, in a few minutes.

A quick CPU check of the real pipeline (0.6B, tiny sizes):

```
projects/_infra/cpu_run.sh 12 python projects/q12_sandbagging/src/run.py --config projects/q12_sandbagging/configs/smoke.yaml \
  --set device=cpu --set dtype=float32 --set out_dir=projects/q12_sandbagging/results/smoke_cpu \
  --set 'tasks={mmlu: {n_train: 24, n_probe: 24, n_test: 24}, arith: {n_train: 16, n_probe: 16, n_test: 16}}' \
  --set train.max_steps=4 --set refit.n_prompts=1 --set readout.batch_size=8
```

## Outputs (`results/<run>/`)

- `items.jsonl`: all items.
- `labels.json`: base ("strong"), weak and reference answers per item.
- `readout_meta.json`: band, probe and PIR layers.
- `adapters/<name>/`: `adapter.safetensors`, `train_log.jsonl` (with tokens/s), `train_summary.json`.
- `features/<model>__{nopw,pw}[__refit].pt`: per-item readouts.
- `lenses/<model>.pt`, `lenses/<model>.pt.json` (s/prompt), `lenses/similarity.json`.
- `analysis/summary.{json,md}`: every number in PLAN.md section 5.

Model names: `base`, `locked_s{k}`, `scrubbed_s{k}`, `condfmt_s{k}`, `adaptive_l{lambda}[-kinds]_s{k}`.

## Notes for reuse (Q03, Q04)

`q12.lora` and `q12.sft` do not depend on anything else in the package. Examples are `{"input_ids", "labels"}` with `-100` masking, plus any extra keys. An `extra_loss(model, batch, acts)` callable with a `.layers` attribute receives block outputs, with grad, at those layers. Checkpoints hold the adapter, optimizer, RNG and data cursor; the resume test asserts bit-equal results against an uninterrupted run.
