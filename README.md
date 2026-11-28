# J-space experiments

Two research projects on the Jacobian lens and causal structure in Qwen3:

- **[Cross-position composition (Q01)](projects/q01_cross_position_composition/README.md)** asks whether concepts interact across token positions, and which attention or MLP operations carry that interaction. It extends the single-site composition null result with route decomposition and positive controls.
- **[Distillation by depth (Q08)](projects/q08_distillation_depth/README.md)** compares the layer-by-layer effects of forward-KL, reverse-KL, supervised fine-tuning and GRPO. It extends the existing model comparisons with paired lens fits and causal layer grafting.

These are the two leading projects in the prior research prioritization, chosen for continuity with the completed experiments and clear decision rules. Both have implementations and CPU checks; their main GPU experiments are pending. Start with Q01, then Q08. Project IDs stay stable so configs and result references remain valid.

## Setup

From the repository root, with Python 3.10 or later:

```sh
git submodule update --init --recursive
python -m venv .venv
. .venv/bin/activate
python -m pip install -e ./external/jacobian-lens -e '.[experiments,test]'
```

PyTorch 2.6 or later is required. Choose a supported platform and a build suitable for your device. Model weights and fitted lenses are not checked in. Each project's configs specify its model IDs and lens paths; obtain the corresponding Neuronpedia lenses or fit them with `scripts/fit_lens.py`. Q08 also requires the fitting prompt list configured by `lens.prompts_file`, with paired prompt sets across comparisons.

## Run and test

Each project README lists its stages and commands. Run commands from this directory. CPU unit tests use tiny models; some integration tests additionally require cached Qwen3 tokenizers and datasets.

```sh
CUDA_VISIBLE_DEVICES="" python -m pytest tests -q
CUDA_VISIBLE_DEVICES="" python -m pytest projects/q01_cross_position_composition/tests -q
CUDA_VISIBLE_DEVICES="" python -m pytest projects/q08_distillation_depth/tests -q
python projects/_infra/validate_jobs.py projects/q*/jobs.json
python projects/_infra/scheduler.py --dry-run --stages download,smoke,main
```

The optional scheduler runs jobs sequentially in dependency order. Execution requires Linux with systemd user scopes and an activated environment; direct project commands work without it. `scripts/capped.sh` limits CPU and GPU allocations. Calibrate job memory limits and runtime estimates on your hardware before running main experiments.

`jobs.json` records commands, dependencies, model IDs, output markers, provisional resource estimates and resumability. Stages are `download`, `smoke`, `main` and opt-in `followup`. Jobs succeed only when the command exits successfully and its completion marker exists. `external:` dependencies refer to prerequisite files. The scheduler reads `_infra/priority.json` under `projects/`; its `STOP` file stops the queue after the current job.

## Supporting work

- [`CONVENTIONS.md`](CONVENTIONS.md): lens fitting, readout, intervention and numerical definitions.
- [`results/phase0/SUMMARY.md`](results/phase0/SUMMARY.md): causal-swap replication and pipeline checks.
- [`results/phase1/1a_SUMMARY.md`](results/phase1/1a_SUMMARY.md): single-site composition experiment.
- [`results/phase1/1c_SUMMARY.md`](results/phase1/1c_SUMMARY.md): linearity-radius measurements.
- [`results/phase2/GEOMETRY_NOTES.md`](results/phase2/GEOMETRY_NOTES.md): model-comparison geometry and uncertainty.

`jspace/` contains shared lens-vector and intervention utilities. `scripts/` and the recorded scientific results support reproduction of the earlier experiments. Generated logs, checkpoints, local instructions and project run outputs stay untracked.
