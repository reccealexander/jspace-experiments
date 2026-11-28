# Q06 STATUS (2026-11-28)

## Built

- **Verbalizer interface** (`src/q06/verbalizers.py`):
  - NLA with both released injection protocols: `resid_add` (asher577/EasyNLA) and `embed_replace`
    (kitft / marco-bazzani);
  - Activation Oracle (Karvonen prompt and norm-matched addition after block 1);
  - Patchscope/SelfIE self-decoding;
  - text-only reader (H2 baseline);
  - mock.
  - Every verbalizer supports free generation and teacher-forced **slot scoring**.
- **Model pool** with PEFT adapters on one Qwen3-8B base (AO, persona LoRA, base), and AVs loaded one
  at a time and freed after use. Injection hooks fire on the prefill pass only and are left-padding
  aware.
- **Target side:** residual capture at positions; J-lens, logit-lens and output readouts identical to
  `jlens.JacobianLens.apply`; full-vocabulary candidate ranks with first-token and gloss variants;
  closed-set sequence beliefs.
- **Three arms:**
  - natural: WikiText, with positions before upcoming specifics;
  - uncertainty: arithmetic before the last digit (the 490-vs-491 case), capitals, two-hop;
  - finetuned: PersonaQA-shuffled LoRA target, with a base-target control.
- **Deterministic claim extraction and verdicts**, a boilerplate filter, and frequency-matched random
  controls from a corpus entity pool.
- **Analysis:** AUC vs randoms per readout (cluster bootstrap); NLA-false vs text-only-false
  difference; head-to-head AUC difference; Venn; McFadden conditional logit with LR tests (choice sets
  are focal plus uniform randoms); closed-set runner-up, stereotype and disagreement-subset rates;
  truth-mention rate for the finetuned vs base target (Newcombe).
- `configs/main.yaml` and `configs/smoke.yaml` (smoke differs only in size; a test checks this);
  `jobs.json`.

## Tested

CPU pytest on the Spark (`projects/_infra/cpu_run.sh 4 python -m pytest projects/q06_nla_confabulation/tests -q`):

```
..........................                                               [100%]
26 passed in 96.40s (0:01:36)
```

The tests use tiny random-init Qwen3 models (hidden 64, 4 layers, the real Qwen3 tokenizer) saved to
disk and loaded through the production code, plus random LoRAs, NLA sidecars in both repo layouts, and
a random J-lens. Coverage:

- **Injection:** each protocol writes the exact vector or formula at the marker; nothing changes on
  decode steps; left-padded batches equal single runs; adapters really switch.
- **Readouts:** residuals and J-lens, logit-lens and output readouts equal jlens' `ActivationRecorder`
  and `JacobianLens.apply`; ranks are correct.
- **Claims:** entities, numbers, quotes, roles, verdicts, titles, latents, coordination, lexicon, and
  slot prefixes.
- **Statistics:** the conditional logit recovers a planted β. On synthetic scored rows, null features
  give no LR evidence, while a planted target signal is detected only by the target features.
- **End to end, all three arms:**
  - with the real NLA (both protocols), AO, Patchscope and text-only classes, including resume without
    duplicates;
  - with mock confabulations, which exercise the slots, readouts and every summary field;
  - the CLI with the layer check and done marker.

Other checks:

- `validate_jobs.py`: `OK projects/q06_nla_confabulation/jobs.json: 5 jobs, 12.0 GPU-h in main`.
- CPU dry run of the real main config's context builders (real tokenizer and data): 400 natural
  contexts with 1,594 positions, 453 uncertainty items, and 600 persona prompts.

## Pending

1. `q06.download`: asher577 AV 16.4 GB (Q02 downloads the same repo, so it may already be cached),
   marco-bazzani AV 16.4 GB, AO LoRA 0.7 GB, persona LoRA 0.35 GB.
2. `q06.smoke`, then go/no-go G1-G4 (PLAN §8). These cover the explanation format, the read-layer
   convention for `nla_mb`, the persona LoRA's accuracy under our cue, and the timings used to rescale
   `est_hours`.
3. The three `main` jobs (12.0 GPU-h estimated).
4. Follow-ups (PLAN §9), not yet built: the causal swap arm, the H3 proximity analysis, validation with
   a local Qwen3 grader, and replications at 4B and 1.7B.

## Blockers and notes

- No blockers. No packages are needed.
- The WikiText-103 test split (about 1 MB) was fetched into the shared HF_HOME during the dry run.
- The est_hours values are extrapolations; the repo has no logged 8B generation throughput yet. The
  smoke run records `results/smoke/timings.json`.
- I wrote my own verbalizer code rather than importing `projects/q02_unverbalizable_map/src/q02`. I did
  not wait on Q02, and cross-project imports would couple the two projects. The protocols match Q02's
  documentation.
