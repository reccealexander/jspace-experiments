# Q08 status

Implementation and CPU checks were recorded on 2026-11-28. Main GPU experiments are pending; the training-objective fingerprint hypotheses remain untested.

Implemented: resumable FKL/RKL/SFT/GRPO training, layer grafting, paired lens fitting, per-layer measurements, fingerprint classification and the stage runner. The design and decision gates are in `PLAN.md`.

The prior CPU validation reported 55 passing tests, including exact loss/gradient checks, rollout alignment, checkpoint resume, LoRA merging, geometry, lens fitting and an end-to-end tiny-model run. These integration tests use real tokenizers and datasets. Generated run artifacts are not included in this checkout.

Preliminary checks motivated two design choices:

- Use plain Question/Answer prompts for the Base student and a token bridge to the teacher's chat format.
- Fit comparison lenses on identical prompts: unpaired n=100 fits differed by up to 0.11 in 1−CKA; paired fits were within 0.008 of the n=466 reference.

Next: download the configured assets, run the smoke pipeline and calibrate runtime estimates before the main chain: data → base lens → training → evaluation/selection → lens refits → analysis → fingerprint. Follow-up configurations remain optional. See `README.md` for commands.
