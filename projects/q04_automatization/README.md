# Q04 automatization

Does practice (more LoRA SFT on a two-hop task) remove the computation's causal dependence on
J-space, along a dose-response curve? See `PLAN.md` for the design and decision rules, and
`STATUS.md` for what has been run.

## Layout

```
src/run.py            entry point for every stage (see below)
src/q04/facts.py      48-country fact table (bridge + first-hop cues + second-hop functions)
src/q04/tasks.py      task family, arms (rigid / flexible), splits, eval sets, swap trials
src/q04/lora.py       self-contained LoRA (inject / save / load / zero / merge); no peft
src/q04/train.py      generic completion-only SFT loop (`sft`) + Q04 wiring (`train_task`)
src/q04/analysis.py   per-checkpoint measurements (accuracy, J-presence, swaps, ablations, probes, drift)
src/q04/lensfit.py    paired small lens refits, drift metrics, freeze decision
src/q04/aggregate.py  curves, paired bootstrap contrasts, H1/H3 verdicts
configs/              smoke.yaml and main_4b.yaml (same keys; size differs), main_8b.yaml,
                      main_4b_refit.yaml, cpu_drift_0p6b.yaml (CPU pre-test)
tests/                CPU pytest on a tiny random-init Qwen3 and the real tokenizer
jobs.json             GPU queue spec
results/<config>/     written on the Spark: <arm>_s<seed>/{ckpt,analysis,train_log.jsonl,DONE}, base/, lensdrift/, aggregate.{json,md}
```

## Running (from `~/mechinterp` on the Spark)

All stages are idempotent. Re-running resumes training, skips analysed checkpoints, and resumes lens fits.

```bash
CFG=projects/q04_automatization/configs/main_4b.yaml
python -u projects/q04_automatization/src/run.py --config $CFG --stage tasks        # task summary (tokenizer only)
python -u projects/q04_automatization/src/run.py --config $CFG --stage gate         # base-model go/no-go, caches step-0 analysis
python -u projects/q04_automatization/src/run.py --config $CFG --stage all --arm rigid --seed 0   # train + analyse one run
python -u projects/q04_automatization/src/run.py --config $CFG --stage lensdrift    # frozen-vs-refit lens decision
python -u projects/q04_automatization/src/run.py --config $CFG --stage aggregate    # curves + verdicts -> results/main_4b/aggregate.md
```

- Stages chain with commas, for example `--stage gate,all,lensdrift`. This is what `q04.smoke` runs.
- `--done_marker <path>` writes a marker after success.
- The queue adds the memory caps (`scripts/capped.sh`). Do not add them yourself.

### Tests and CPU checks (never on the GPU)

```bash
projects/_infra/cpu_run.sh 4 python -m pytest projects/q04_automatization/tests -q
projects/_infra/cpu_run.sh 16 python -u projects/q04_automatization/src/run.py \
    --config projects/q04_automatization/configs/cpu_drift_0p6b.yaml --stage train,lensdrift   # cheap 0.6B lens-drift pre-test
python projects/_infra/validate_jobs.py projects/q04_automatization/jobs.json
```

## Job order

1. `q04.smoke`
2. `q04.gate4b` (exits 1 if the base model fails the gate)
3. The six `q04.4b.{rigid,flexible}.s{0,1,2}` runs. They can run in parallel and all reuse the cached step-0 analysis.
4. `q04.4b.lensdrift`, after rigid.s0 and flexible.s0.
5. `q04.4b.aggregate`, CPU only.

Follow-ups:
- `q04.4b.refit`: only if `results/main_4b/lensdrift/lensdrift.json` has `freeze_ok_all: false`.
- `q04.8b.*`: replication.

## Reusing the trainer (Q03, Q08, Q09, Q12)

`q04.lora` and `q04.train.sft` have no Q04 dependencies.

```python
from q04 import lora as L
from q04.train import sft, log2_steps
L.inject_lora(hf_model, r=16, alpha=32, seed=0)          # freezes the base, wraps q/k/v/o/gate/up/down
sft(hf_model, batch_fn, out_dir=..., max_steps=4096, ckpt_steps=log2_steps(4096), lr=1e-4, pad_id=tok.pad_token_id)
# batch_fn(step) -> list of (token_ids, n_prompt_tokens); loss is on tokens after n_prompt
L.load_adapter(path, hf_model); L.zero_adapter(hf_model); L.merge_lora(hf_model)
```
