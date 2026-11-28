# Q06: are verbalizer confabulations the target's runner-up candidates or the verbalizer's priors?

Design: PLAN.md. State: STATUS.md. All commands run from `~/mechinterp` on the Spark.

## Layout

```
src/run.py              entry point (stages, resume, layer check, done marker)
src/download.py         download job (two Qwen3-8B NLA AVs, AO LoRA, PersonaQA LoRA)
src/q06/models.py       loading (device_map, PEFT adapter pool), chat tokenization, prefill-only injection hooks, batched generate/score
src/q06/verbalizers.py  Verbalizer interface: NLA (resid_add | embed_replace), AO, Patchscope, TextOnlyReader, Mock
src/q06/target.py       residual capture; J-lens / logit-lens / output readouts; candidate ranks; gloss variants
src/q06/contexts.py     arm builders: natural (WikiText), uncertainty (arithmetic, capitals, two-hop), finetuned (PersonaQA)
src/q06/claims.py       deterministic mention extraction and verdicts; slot prefixes
src/q06/stats.py        Wilson, Newcombe, AUC, cluster bootstrap, conditional logit + LR tests
src/q06/pipeline.py     stages and analysis
configs/main.yaml       Stage 1; configs/smoke.yaml inherits it and changes sizes only
data/                   PersonaQA personas (MIT, from adamkarvonen/activation_oracles) and reference sidecars
tests/                  CPU pytest on tiny random-init Qwen3 (real tokenizer); tests/tools/dryrun_contexts.py
```

## Running

```bash
# tests (CPU, about 2 min)
projects/_infra/cpu_run.sh 4 python -m pytest projects/q06_nla_confabulation/tests -q

# CPU dry run of the context builders on a real config (tokenizer + data only)
projects/_infra/cpu_run.sh 4 python projects/q06_nla_confabulation/tests/tools/dryrun_contexts.py \
    projects/q06_nla_confabulation/configs/main.yaml /tmp/q06_dry

# GPU jobs (queued by the orchestrator; see jobs.json)
python projects/q06_nla_confabulation/src/download.py --done_marker projects/q06_nla_confabulation/results/download/DONE
python projects/q06_nla_confabulation/src/run.py --config projects/q06_nla_confabulation/configs/smoke.yaml \
    --layer_check 23,24 --layer_check_verbalizer nla_mb --done_marker projects/q06_nla_confabulation/results/smoke/DONE
python projects/q06_nla_confabulation/src/run.py --config projects/q06_nla_confabulation/configs/main.yaml --arms natural \
    --done_marker projects/q06_nla_confabulation/results/main/natural/DONE      # likewise uncertainty, finetuned
```

### Options

- `--stages contexts,target,verbalize,extract,slots,readouts,analyze` runs a subset of the stages.
- Each finished stage writes `<stage>.done` and is skipped on re-run. Generation appends to JSONL and
  resumes per item, so an interrupted job continues where it stopped. To recompute a stage, delete its
  `.done` file.

## Outputs (`results/<run>/<arm>/<target>/`)

- `contexts.jsonl`: one level up, per arm.
- `residuals.pt`: block outputs at the verbalized positions, plus the mean activation.
- `beliefs.json`: the target's closed-set sequence log-probs (arms U and F).
- `gen_<verbalizer>.jsonl` and `null_<verbalizer>.jsonl`: raw explanations, and explanations generated
  from the null (mean) activation.
- `mentions.jsonl`: every extracted mention with its verdict.
- `boilerplate.json`: entities treated as boilerplate and excluded from the tests.
- `slots.jsonl` and `scored.jsonl`: candidate sets, slot log-probs, and target readout scores and ranks.
- `summary.json` and `summary.md`: confabulation rates, ranking AUCs against frequency-matched randoms,
  the NLA-vs-text-only difference, the conditional-logit LR tests, the closed-set runner-up,
  stereotype and disagreement-subset rates, and the truth-mention rates (finetuned vs base target).
- `results/<run>/timings.json`: per-stage seconds.
- `results/<run>/layer_check_nla_mb.json`: which block marco-bazzani's NLA reads.

## Adding a verbalizer

Subclass `q06.verbalizers._HFVerbalizer` and implement
`build(VInput) -> (prompt_ids, Injection | None)`. Generation and slot scoring are inherited. Then
register a `type` in `Run.verbalizers()`. `MockVerbalizer` shows the minimum contract:
`generate` and `slot_logprobs`.
