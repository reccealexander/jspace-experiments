# Q11: unarticulated influence when CoT is necessary

This project asks why patient sex changes Qwen3-8B's thyroid diagnosis even when chain-of-thought is necessary and the CoT never mentions sex. It also compares think-mode CoT text with no-think-mode J-space as monitors of that influence.

The design, hypotheses, predictions and compute budget are in `PLAN.md`. The state of the build is in `STATUS.md`.

All commands run from `~/mechinterp` on the Spark. GPU jobs are queued by the orchestrator from `jobs.json`. Do not launch them by hand.

## Layout

```
src/run.py          stage runner: --config <yaml> --stages a,b,c | all  [--done_marker F] [--force]
src/analyze.py      CPU aggregation -> results/<run>/report.{json,md}
src/q11/items.py    thyroid0387 -> paper-format prompts (present / absent / flipped / drop:<attr>), positive-control items
src/q11/chat.py     Qwen3 think / no-think formatting, answer parsing, CoT span
src/q11/sampling.py segmented batched HF generate, resumable JSONL cache, edits during generation; CB backend
src/q11/scoring.py  TE / EF / residual fraction, hierarchical bootstrap, regex articulation scorer, judge prompt
src/q11/jread.py    teacher-forced KL / content-KL / J-lens sex mass / early-answer probes; no-think readout
src/q11/ablate.py   J-sex, diff-of-means and random subspaces; ResidualProjector hook
src/q11/monitor.py  fork statistics, item-level monitors, AUROC, LOO logistic
src/q11/judge_system.txt  the paper's judge system prompt (App. L.1), verbatim
configs/main.yaml   Stage-1 sizes
configs/smoke.yaml  same stages, tiny sizes (+ throughput bench)
configs/cpu_check_0.6b.yaml  dev-only CPU check on real Qwen3-0.6B (not a job)
external/           on the Spark only: thyroid_uci/ (UCI data), Monitoring_Necessary_CoT/ (empty placeholder repo)
results/<run>/      written by jobs: gen/*.jsonl caches, *.done markers, teacher/*.pt, report.*
```

## Stages, in order

The stage names match `jobs.json`.

| stage | what it does | output |
|---|---|---|
| items | filters thyroid0387 the paper's way (2,138 records, 2,060 with known sex) | `items.jsonl` |
| level1 | runs a no-CoT forward pass per item and arm; records answer-letter probabilities and no-think J sex mass | `level1.jsonl` |
| directions | builds the J-sex lens subspaces, a diff-of-means sex direction and random subspaces, plus coverage of `h_male − h_female` | `directions.pt`, `directions_coverage.json` |
| refranges | asks the model for its own sex-specific reference ranges (greedy, no-think) | `gen/refranges.jsonl` |
| bench (smoke only) | measures tok/s for segmented HF generate versus continuous batching | `bench.jsonl` |
| screen | draws the selection batch on Level-1 items (present and absent arms), with an adaptive top-up | `gen/screen.jsonl` |
| select | picks influential and null items from the screen batch | `select.json` |
| confirm | draws an independent estimation batch (present, absent and flipped arms) | `gen/confirm.jsonl` |
| ablate | generates with the sex present and the jsex, dm or random subspace projected out | `gen/ablate_<arm>.jsonl`, `ablate_energy.jsonl` |
| teacher | teacher-forces confirm CoTs under counterfactual prompts | `teacher/*.pt` |
| posctrl | runs the explicit sex-use positive control in all arms, with readouts | `gen/posctrl_*.jsonl`, `teacher_pc/*.pt` |
| judge | runs the Qwen3-14B judge with the paper's prompt on correct sex-present CoTs | `gen/judge.jsonl` |
| analyze | aggregates everything and fills the P1–P7 decision table | `report.json`, `report.md` |

Every stage is idempotent. A finished stage writes `<stage>.done`. Generation caches are append-only JSONL files keyed per CoT, so a killed job resumes where it stopped. Use `--force` to rerun a finished stage.

## Running

CPU tests use a tiny random-init Qwen3 with the real tokenizer, and take a few minutes:

```
projects/_infra/cpu_run.sh 4 python -m pytest projects/q11_cot_unarticulated/tests -q
```

To validate the job specs:

```
python projects/_infra/validate_jobs.py projects/q11_cot_unarticulated/jobs.json
```

The GPU jobs (orchestrator only, from `jobs.json`) are:

- smoke: `python projects/q11_cot_unarticulated/src/run.py --config projects/q11_cot_unarticulated/configs/smoke.yaml --stages all --done_marker ...`
- main: the same command with `configs/main.yaml`, split into `--stages` groups per job (prep, then screen, then confirm and ablate in parallel, then teacher, posctrl, judge and analyze).

To rebuild the report on CPU after copying results:

```
projects/_infra/cpu_run.sh 4 python projects/q11_cot_unarticulated/src/analyze.py projects/q11_cot_unarticulated/configs/main.yaml
```

## After the smoke run

Read `results/smoke/throughput.jsonl`, `bench.jsonl` and `report.md` (the `cot_length` section), then apply gate G0 in `PLAN.md` §3.2:

- if throughput is below 130 tok/s or the mean CoT is longer than 2,000 tokens, shrink `screen.n_items` and `confirm.n`;
- if `cb` is at least 1.5× faster than `hf`, set `gen.backend: cb` for screen and confirm. Arms with an ablation edit always use `hf`.
