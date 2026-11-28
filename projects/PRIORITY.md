# Phase 1 run order (set 2026-11-28)

The order is set in `_infra/priority.json` and used by `_infra/scheduler.py`.

All smoke jobs run first (about 7 GPU-h). They measure real throughput, so the main-run estimates can be recalibrated and broken pipelines are caught before any long job starts. After the smokes, the main jobs run project by project, in the order below.

How projects were ranked:
- expected value per GPU-hour, using the impact and plausibility scores as revised by each project agent's own premise and scoop checks;
- how early a project gives decisive information;
- dependencies between projects;
- how closely it follows on from the repo's Phase 0–2 work.

| # | Project | Main GPU-h | Cumulative | Why here |
|---|---|---|---|---|
| 1 | Q01 cross-position composition | 9.4 | 9.4 | Top-ranked question. Four survey agents reached it independently. The premise was verified in full text and the question is unscooped. Cheapest project. Direct sequel to the Phase 1a null. Its pre-registered decision rule includes a positive control. |
| 2 | Q08 distillation depth | 19.0 | 28.4 | Continues the user's main thread (Phase 2). It also tests a confound it found in Phase 2: lenses fitted on different prompt sets differ by up to 0.11 in 1−CKA. Its trainer and grafting code feed Q09. |
| 3 | Q02 what J-space misses | 9.5 | 37.9 | Impact still 5 after a partial scoop: the NLA-on-natural-activations and planted-XOR parts remain open. Cheap. Downloads the NLA that Q06 reuses. |
| 4 | Q04 automatization | 19.2 | 57.1 | Unscooped. The paper only *predicts* this. The CPU pre-test already shows the hint of an effect and confirms that the frozen lens stays valid. |
| 5 | Q03 obfuscation pressure | 22.3 | 79.4 | Highest safety impact. It sits below Q04 because RL carries the most execution risk: collapse, throughput, and J-readability at 1.7B. The seed-0 core arms (about 10 h) already give a decisive first pass. |
| 6 | Q05 sharp directions | 14.5 | 93.9 | Cheap and very plausible. Impact is lower after the reframe: its headline correction (Phase 1c's nonlinearity is mostly gain) already came from existing data. |
| 7 | Q06 NLA confabulation | 12.0 | 105.9 | Cheap. Shares its NLA with Q02, so it runs after Q02 has loaded and characterised it. Main risk: in arm N, the target model and the text prior are collinear. |
| 8 | Q12 sandbagging | 10.8 | 116.7 | Cheap and practical for safety. Placement is provisional because its report is pending. |
| 9 | Q09 subliminal OPD | 20.9 | 137.6 | Strong question, but transfer may not appear at 0.6B in 400 steps. Q08's result shows first whether distillation moves the unembedding at all. |
| 10 | Q10 reportability gating | 19.4 | 157.0 | Report-first floor risk (0 of 1560 at 27B). Phase 0 found that J-swaps barely beat logit-lens swaps, so the gating effect may be small. |
| 11 | Q07 random baselines | 21.7 | 178.7 | High field impact if negative, but further from the J-space thread. Placement is provisional because its report is pending. |
| 12 | Q11 CoT unarticulated | 23.5 | 202.2 | The most expensive project, with the largest budget risk: it is almost all generation, with an assumed 180 tok/s against 124 tok/s measured. Its Level-1 yield is unknown. It runs last, rescaled to measured throughput after the smokes. |

**Re-ordering.** After the smoke pass, re-rank any project whose smoke run fails a gate or whose measured hours exceed twice the estimate. Edit `priority.json`; the scheduler re-reads it each time it starts.
