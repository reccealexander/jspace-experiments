# Q02: what does J-space miss?

An unverbalizability map for Qwen3-8B: which content is decodable and causally used but absent
from J-lens readouts, NLA/AO readings, or self-report. Plus a decomposition of what an NLA says
into the activation's J-space part and its complement. The design, predictions and compute
table are in `PLAN.md`; current state is in `STATUS.md`.

## Layout

```
src/run.py            stage runner (decompose | inject | reader), resumable, writes out/DONE
src/download.py       download job (verbalizer weights, alpaca)
src/q02/verbalizer.py Verbalizer interface + NLA / Activation Oracle / lens backends   <- reused by Q06
src/q02/jsplit.py     J-space splits (cone, subspace), controls, norm-matched recomposition, subspace FVE
src/q02/jdir.py       directional J-lens for modified models: J v (forward AD), J^T u (one backward)
src/q02/plant.py      injection hooks (prefill + decode), J-clamp, concept vectors, reader-LoRA organisms
src/q02/arms.py       probes, lens ranks, self-report (forced / generated), causal metrics
src/q02/grading.py    deterministic text grading (mentions, claims, attribution, specifics)
src/q02/stats.py      Wilson, bootstrap, sign-flip, AUROC, Holm
configs/              {A,B,C}_{smoke,main}.yaml (differ only in size), *_dev06.yaml (0.6B), followups
tests/                CPU pytest on tiny random-init Qwen3 (real tokenizer), incl. end-to-end stage runs
jobs.json             queue specs (validated)
```

External code is cloned **on the Spark only**, read but never imported, under
`projects/q02_unverbalizable_map/external/`:

- `easynla`: asherps/EasyNLA @4d72847, MIT
- `kitft_nla`: kitft/natural_language_autoencoders @0577769, Apache-2.0
- `activation_oracles`: adamkarvonen/activation_oracles @5712762, MIT

## Running

All commands run from `~/mechinterp` on the Spark.

```bash
# tests (CPU, ~1 min)
projects/_infra/cpu_run.sh 4 python -m pytest projects/q02_unverbalizable_map/tests -q

# a stage (GPU jobs are queued by the orchestrator from jobs.json)
python projects/q02_unverbalizable_map/src/run.py --config projects/q02_unverbalizable_map/configs/A_main.yaml
```

Order of the jobs:

1. `q02.download`
2. the smokes: `q02.smoke06`, `q02.smokeA`, `q02.smokeB`, `q02.smokeC`
3. the mains: `q02.A_main`, `q02.B_main`, `q02.C_main`
4. the followups: `q02.A_17b`, `q02.B_inj18`

Each stage writes into `results/<name>/`:

- `summary.json`: all metrics with CIs, plus the config;
- `*.jsonl`: per-item rows, append-only, and the resume points;
- `cache/`: activations, splits, reconstructions;
- `DONE`.

To rerun a stage, delete `DONE`; cached work is reused.

- **Stage A (decompose)**: `summary.json` has `fve_vs_input`, `fve_vs_original`,
  `subspace_fve_full` (with `J_minus_perp_primary_ci`), `claims[split]` (recall, attribution,
  specifics by source), `specifics_precision`, `parse_rate` and `cjk_fraction`. Raw
  explanations are in `readings.jsonl`.
- **Stage B (inject)**: `table["<component>@<alpha>"]` has the uplift/KL, `jlens_auroc_L*`,
  `probe_acc_L*`, `nla_named`, `ao_named`, and `self_report_forced_top1[_clamped]` /
  `self_report_named`. Rows are in `carrier.jsonl`, `self_report.jsonl`, `ao.jsonl` and
  `nla.jsonl`.
- **Stage C (reader)**: `organisms[<rule>_<dirs>]` has the accuracy before and after training,
  accuracy with the plane ablated, linear/MLP probes by layer, `jdir` (base vs trained
  directional J and readout ranks), forced self-report, and NLA/AO colour accuracy.

## Verbalizers (for Q06 and anyone else)

```python
from q02.verbalizer import load_verbalizer, nla_spec, NLAVerbalizer, ActivationOracle, LensVerbalizer

nla = load_verbalizer("asher577/nla-qwen3-8b", device="cuda")      # AV + AR (≈27 GB bf16)
text = nla.explain(x, layer=24)                    # x: raw residual [4096] at the output of block 24
reads = nla.explain_batch(X, 24, contexts)         # list[Reading(text, raw, layer, context)]
X_hat = nla.reconstruct([r.text for r in reads])   # [N, 4096] fp32 (NaN where unparseable)
fve = nla.fve(X_hat, X)                            # per-row FVE, baseline 0.564 (card)

ao = ActivationOracle(subject_hf_model, tok, "<path to adamkarvonen/checkpoints_latentqa_cls_past_lens_addition_Qwen3-8B>")
ao.ask_batch(X27, ["Is the model thinking about Japan? Answer yes or no."] * len(X27), layer=27)
with ao.subject():                                 # the subject itself (adapter disabled)
    ...
```

Loading options:

- AV only: `NLAVerbalizer(nla_spec(name), load_ar=False)`.
- AR only: `load_av=False`. Load them in sequence to keep peak memory at about one model.

| name | subject / layer | protocol | size | license | status |
|---|---|---|---|---|---|
| `asher577/nla-qwen3-8b` (**primary**) | Qwen3-8B, block 24 (`hidden_states[25]`) | `resid_add`: block-1 output at marker ㈎ (id 149705, neighbours 29/522) `h += |h| v/|v|`; AV prompt = `actor` template as one user turn, chat template, generation prompt; up to 310 new tokens; `<explanation>` tags | AV 16.4 GB + AR 10.9 GB | Apache-2.0 | RL step 1000, held-out FVE ≈ 0.69 (card) |
| `adamkarvonen/checkpoints_latentqa_cls_past_lens_addition_Qwen3-8B` | Qwen3-8B, blocks 9 / 18 / 27 | LoRA (r64) on the subject; prompt `Layer: {L}\n ? \n{question}`, chat template with thinking off; `resid_add` at block 1 at the " ?" token, coefficient 1 | 0.7 GB | code MIT, weights untagged | Karvonen et al. AO |
| `Strongich/nla-qwen3-1.7b-L20` (`-av`, `-ar`) | Qwen3-1.7B, block 20 | `embed_replace`: the input embedding at `<|image_pad|>` (151655) is replaced by `1000 · v/|v|` (kitft) | 3.4 + 2.7 GB | code MIT, weights untagged | 1 epoch RL; fve_baseline is estimated from data |

Protocol details that are easy to get wrong (verified against the released code):

- Injection is **direction-only**: the scale of `x` is ignored by both protocols. Pass raw
  residuals.
- The AR reads the **last token** of `critic_template.format(explanation=text)`, tokenized
  **without** the chat template or special tokens. The final norm is replaced by identity.
  The hidden state is rescaled to √d, then multiplied by a bias-free fp32 head.
- The NLA was trained on positions ≥ 50 of chat and web text. Readings at early positions and at
  high-norm sink tokens are unreliable (card).
- No backend uses `trust_remote_code`. EasyNLA's own loader defaults it to `True`, which is one
  reason we reimplemented loading.

`LensVerbalizer` renders J-lens or logit-lens top-k tokens through the same interface. It is a
baseline and the 0.6B smoke stub.

## Conventions used here (beyond CONVENTIONS.md)

- **J-subspace at layer l**: eigenvectors of `Σ_w u_w u_wᵀ` over unit J-lens vectors of
  word-like tokens (ASCII words of at least 2 letters, plus CJK). `eNN` is the rank holding NN%
  of its energy.
- **Cone split**: `jspace.nn_omp` against the unit J-lens dictionary with the same token mask.
  The J part is the NNLS combination on the support.
- **Recomposition**: split `x − μ`, then present `μ + c·|x − μ|/|c|` (`norm_matched`).
- **Subspace FVE**: `1 − Σ‖P(x̂ − x)‖² / Σ‖P(x − m)‖²` on √d-normalized vectors, with m the pool
  mean.
- **Directional J for modified models**: `jdir.jvp_lens` / `jdir.vjp_lens` (needs
  `attn_implementation="eager"`). It matches `jlens.fit` on the same prompts.
