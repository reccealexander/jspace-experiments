# Q02 status (2026-11-28)

## Phase: infrastructure complete, waiting on the queue

### Done

- Literature and scoop check, verified at the full-text or code level (PLAN.md §1). Verdict:
  the premise holds with a **partial scoop**.
  - Already done: self-report gating of injected J vs non-J components (2607.15495;
    Viswanath, LW 2026-07), and an NLA reading injected non-J components (Viswanath, Llama-70B,
    n ≤ 24).
  - Open: NLA content decomposition on natural activations; learned, causally used content,
    linear vs XOR; faithfulness by source; definition sensitivity. The project is redirected
    toward these.
  - The "user is Russian" motivation bullet is mis-attributed and has been dropped.
- Verbalizer selected and verified: `asher577/nla-qwen3-8b` (L24, Apache-2.0, 27.4 GB).
  Secondary: Karvonen AO for Qwen3-8B (L9/18/27). Replication: Strongich NLA for Qwen3-1.7B
  (L20). The injection, prompt and AR protocols were read from the released code (EasyNLA,
  kitft, activation_oracles; cloned on the Spark under `external/`, never imported).
- Code (`src/`):
  - the Verbalizer interface (NLA with two injection protocols, AO, lens stub);
  - J splits (cone, subspace) and controls;
  - norm-matched recomposition and subspace FVE;
  - directional J for modified models (forward-AD JVP and VJP, matching `jlens.fit`);
  - injection and clamp hooks;
  - reader-LoRA organisms (linear / XOR);
  - detection arms and deterministic grading;
  - stats;
  - a resumable three-stage runner.
- Configs: `{A,B,C}_{smoke,main}` differ only in size. `*_dev06` (0.6B stub), followups
  `A_17b` and `B_inj18`, and `cpu/` (real-model CPU checks).
- `jobs.json`: 10 jobs. Validator: `OK ...: 10 jobs, 9.5 GPU-h in main`.

### Tested

CPU pytest on tiny random-init Qwen3 configs (4 blocks, hidden 64, real Qwen3 tokenizer). It
includes end-to-end runs of all three stages through a tiny NLA in the asher577 layout and a
tiny AO adapter:

```
28 passed, 1 warning in 57.51s
```

Real-model CPU checks (`src/cpu_checks.sh`, logs in `results/cpucheck/`):

- Stages A, B and C ran end to end on **real Qwen3-0.6B** with our lens and the J-lens stub
  verbalizer, each in 0.3–7.6 min. Calibration points:
  - The J-dictionary at L18 has an effective rank of 206; the e90 rank is 349 of 1024.
  - The cone-16 J share is 7.5% for natural activations and 6.9% for concept vectors, against
    the paper's 6–7%.
  - In C, XOR gives a linear probe at L11 of 0.38 against an MLP probe of 1.0. This prompted
    the `probe_untrained` control.
- Real Strongich 1.7B NLA through stage A: **queued/running** at handback; see
  `results/cpucheck/A_cpu17_nla.log`.
- Fixes after the checks, not yet re-tested on the Spark:
  - the PCA control and the mean are now fitted on a pool covariance;
  - stage B resume consistency;
  - stage C untrained-probe control.

  Rerun `pytest` before the first smoke.

### Pending

- `q02.download` (NLA 8B, 27.4 GB) → smokes → mains (orchestrator).
- After smokeA: re-estimate A/B throughput from the logged explanations per hour, and apply
  gate G0 (FVE ≥ 0.5, parse rate ≥ 0.9).

### Blockers / requests

- None blocking. Requests are listed in the final report: no new packages, one large download,
  no shared-code changes.
