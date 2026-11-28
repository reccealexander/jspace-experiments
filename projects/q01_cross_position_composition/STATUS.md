# Q01 status

Implementation and CPU checks were recorded on 2026-11-28. Main GPU experiments are pending; no composition result is established yet.

Implemented: switchable nonlinear primitives, the patched Qwen3 forward, mixed partials, route decomposition, second-order attribution, matched controls, prompt families, a resumable runner and the decision-rule analysis. The scientific design and gates are in `PLAN.md`.

The prior CPU validation reported 20 passing tests, covering derivative agreement, route additivity, attribution sums and an end-to-end tiny-model run. A reduced Qwen3-0.6B dry run completed 16 rows. Its sample size is insufficient for scientific conclusions. Generated run artifacts are not included in this checkout.

Next: run `configs/smoke.yaml`, validate numerical checks and measure throughput, then run `main_8b.yaml` and `main_1.7b.yaml`. The 4B configuration is a follow-up. See `README.md` for commands.
