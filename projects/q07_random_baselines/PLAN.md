# Q07 PLAN: do transcoders, CLTs and the J-lens beat frozen, random and neuron baselines?

Status: infrastructure phase (2026-11-28). Stage 1 is Qwen3-0.6B (21.7 GPU-h of `main`); Stage 2 is Qwen3-1.7B (`followup`).

## 1. Literature and scoop check

All of the following were read in full text on 2026-11-28 unless marked otherwise.

| ref | what it actually is | what it leaves open for us |
|---|---|---|
| **2602.14111** Korznikov et al., "Sanity Checks for Sparse Autoencoders: Do SAEs Beat Random Baselines?" (v2, 2 Nov 2026) | Frozen arms for SAEs (§4.1). **Frozen Decoder**: decoder random (best init `cov` = N(0, Σ) then ℓ2-normalised) and frozen; encoder trained. **Soft-Frozen Decoder**: iso init, projected back to cos ≥ τ=0.8 with its init after every step. **Frozen Encoder**: iso encoder frozen; "only the activation threshold and decoder are learned". Bias handling and tying are not stated. Setup: Gemma-2-2B L12/L19, Llama-3-8B L16, 32× width, 500M tokens, BatchTopK/JumpReLU/ReLU. Numbers: EV trained 0.85 vs soft-frozen 0.79, frozen-dec 0.58, frozen-enc 0.60 (JumpReLU, L0 160). AutoInterp 0.90 vs 0.88 (soft-frozen, BatchTopK; the abstract gives 0.87). Probing and RAVEL are near parity. | The paper says "we do not evaluate transcoders or crosscoders… the same protocol can be applied". **CLTs are not mentioned.** It has no circuit-level metrics: no replacement score, completeness or patching faithfulness. |
| **2610.24521** Shabalin & Piotrowski, "Comparing Sparsified MLPs and Transcoders: Many Transcoder Features Are Neurons in Disguise" (17 Oct 2026) | Covers 13 public PLTs, including mwhanna Qwen3 1.7B–14B. Neuron-feature fraction is 5.9% at 1B and 37.1% at 27B. With TopK, non-neuron features stay near their **random init** (median encoder cos-to-init 0.48); neuron init raises neuron features from 11% to 92%. Pruned neurons beat transcoders on KL and lose on FVU. Replacement score for Qwen3-1.7B is 0.60. | No frozen-random arms, no CLTs beyond a side note, and no Qwen3-0.6B. Its "near init" result is exactly why frozen arms might match trained ones. |
| **2601.22594** Arora, Wu, Steinhardt, Schwettmann, "Language Model Circuits Are Sparse in the Neuron Basis" | QUESTIONS.md attributes this to "RelP"; RelP is only a tool the paper uses. It compares neuron-basis circuits (MLP activations) with 8× Llama-Scope SAE circuits on Llama-3.1-8B and Gemma-2, using faithfulness and completeness of circuits. | It has no transcoders and no random baselines. |
| **2603.21014** CLT-Forge (Draye et al.) | A CLT library. Costs: Llama-3.2-1B, 65k features per layer, 307M tokens, about 140 H100-h, EV 0.746, replacement about 0.8, completeness 0.95. | No baselines and no Qwen3. |
| **2610.19907** Korznikov et al., "Sparse Transformer" testbed | Ground-truth sparse MLPs, where transcoders beat SAEs. | No random or frozen arms. |
| **Ameisen et al. 2025** (methods) | Gives the definitions used here: local replacement model (frozen attention and norm denominators, error nodes), edges A = a_s·w, influence B = (I−A_norm)⁻¹ − I, replacement and completeness scores. At 10M features (unpruned), CLT completeness/replacement is 0.80/0.61 and PLT is 0.78/0.37. The node-ablation vs influence Spearman is 0.72. Its neuron baseline is a thresholded-neuron MSE/L0 frontier with no numbers given. | No random baselines. |

**Partial overlaps to cite**
- **KaKigw/SanityCheck_Transcoders** (GitHub, informal). GPT-2 block 5, frozen-encoder PLT against a learned one, scored on donor-patch response error. The gap is gone by 20k steps. It covers one layer, has no KL, no graphs and no CLT.
- **pw/clt-faithfulness.** Has frozen-MLP and ridge floors but no random dictionaries. Finds that faithfulness tracks L0.
- **m9h/jlens-lab.** Randomised-block J-lens on Qwen3 at 1.7B and above, with near-zero scores. It warns that `_init_weights()` is a no-op on loaded models in transformers v5; we randomise by hand and assert that the weights changed.
- **Heap et al., ICLR 2026.** Autointerp does not separate SAEs trained on trained transformers from SAEs on random transformers.

**Verdict: not scooped. The premise is true, but it needs narrowing.**
- Frozen-random SAEs match trained ones on *interpretability* metrics, not on *reconstruction*: EV 0.58–0.60 against 0.85.
- Nobody has run frozen or soft-frozen dictionaries for **PLTs or CLTs** on **circuit-level** metrics: replacement score, completeness and patching faithfulness.
- Nobody has run a three-way comparison against sparsified-MLP neurons at matched L0.
- Nobody has run random-model J-lens controls on Qwen3-0.6B with matched metrics.
- The main scoop risk is the Korznikov group, which named transcoders as its next step. We differentiate on CLTs, graph metrics and the J-lens arm.

**Pretrained Qwen3 transcoders exist.** We use them as *external references*, not as our trained arm, because the frozen arms must share width, L0, tokens and recipe with the arm they are compared against.
- `mwhanna/qwen3-0.6b-transcoders-lowl0`: 28 layers, 163,840 features, ReLU, about 1B tokens, MIT, 18.8 GB of weights. The circuit-tracer format is supported by `ExternalPLTReplacement`. Download job `q07.dl_hanna_0p6b`.
- `mwhanna/qwen3-1.7b-transcoders-lowl0`: 37.6 GB, for Stage 2.
- OpenMOSS `Llama-Scope-2-Qwen3-1.7B` TopK transcoders (8x/32x, k64–256) and BluelightAI CLTs for Qwen3-0.6B/1.7B-*Base* could serve as Stage-2 references. They need adapters that are not built yet.

## 2. Questions and falsifiable predictions

At matched width, L0 and token budget (TopK, F = 8192, k = 32, 30M tokens, Qwen3-0.6B):

- **H1. Fidelity.** The trained PLT beats `frozen_dec` and `frozen_enc` by a wide margin on mean FVU and full-replacement KL. `soft_frozen_dec` comes much closer.
  - *Prediction:* mean FVU(frozen_*) ≥ 1.5 × FVU(trained) and FVU(soft) ≤ 1.15 × FVU(trained), mirroring 0.58/0.60/0.79 vs 0.85 EV.
  - *Falsified if* any frozen arm is within 10% of trained.
- **H2. Graph metrics are mostly reconstruction.** Completeness and replacement score rank the arms in the same order as FVU. After regressing on mean FVU across all arms, including the 5-point neuron-k curve and Hanna, the trained arm's residual is ≤ 0.03.
  - *Falsified (training buys circuit structure beyond fidelity) if* trained and neuron_init sit ≥ 0.05 above the FVU-matched frontier on completeness or replacement score, with paired-bootstrap CI excluding 0.
- **H3. Patching faithfulness.** The node-ablation Spearman between graph-predicted and actual effects (live attention) is ≥ 0.1 higher for trained than for frozen arms. In frozen-attention mode the gap shrinks by more than half, because errors come mostly from attention and norm nonlinearities rather than the dictionary.
  - *Falsified if* frozen arms are within 0.05 of trained in live mode.
- **H4. "Trained ≈ random + bias".** In the trained TopK arm, the median encoder cosine to init stays ≥ 0.3, replicating 2610.24521 at 0.6B, and the neuron-feature fraction of the random-init trained arm is < 15%. neuron_init ends with > 50% neuron features and FVU ≤ trained.
  - *Falsified if* the trained arm's median cosine to init is < 0.1 (it moved away from random).
- **H5. CLT.** Trained CLT replacement score > trained PLT replacement score, as in the methods paper. Freezing the CLT decoders costs more replacement score than freezing PLT decoders: gap_CLT > gap_PLT.
  - *Falsified if* gap_CLT ≤ gap_PLT.
- **H6. J-lens.** J matrices fitted on re-initialised or shuffled Qwen3-0.6B, applied to the trained model, behave like the logit lens:
  - pass@10 within ±0.03 of identity on every eval set;
  - readout KL ≥ 0.9 × identity's;
  - both clearly worse than the trained J on readout KL.
  - Rotated J, with the same spectrum but output alignment destroyed, is worse than identity.
  - *Patching faithfulness:* cos(J δ, Δh_final) is higher for trained J than for identity by ≥ 0.1 at mid depth.
  - *Own-model control:* the J-vs-logit-lens KL improvement is ≥ 3× larger in the trained model than in either random model.
  - *Falsified if* a random-model J matches trained J's readout KL within 10%; that would make the lens's advantage architectural.

## 3. Design

**Arms (PLT, all 28 layers, F = 8192, k = 32, the same 30M-token stream for every arm)**

| arm | encoder | decoder | trained params |
|---|---|---|---|
| `trained` | iso, trained | iso unit rows, trained (renormalised) | all |
| `frozen_dec` | iso, trained | N(0, Σ_out) normalised (`cov`), **frozen** | W_enc, b_enc, b_dec |
| `frozen_enc` | iso unit columns, **frozen** | iso, trained | W_dec, b_enc ("threshold"), b_dec |
| `soft_frozen_dec` | iso, trained | iso, projected to cos ≥ 0.8 with its init | all (constrained) |
| `neuron_init` | 6144 signed-neuron features (enc ∝ ĝ±û, dec ∝ ±W_down) plus 2048 iso | same | all |
| `neuron_k{32,64,128,256,512}` | sparsified MLP: top-k SwiGLU units by abs(a) per position, no training | W_down | none |
| `hanna_plt` (reference) | pretrained 164k ReLU, about 1B tokens | | none |

- Biases are trainable in every arm. This is our choice, because the source paper is silent on it.
- **Paired init.** Arms with the same init kind share the same random draws for a given seed: trained and soft_frozen_dec start from identical weights, and they diverge only once the cone binds. Differences between arms are therefore not init noise.
- Encoder and decoder are never tied.
- Training: Adam at lr 4e-4, 2% warmup and a linear decay over the last 20%. Batch 4096 tokens. AuxK at 1/32 with k_aux 256, where a feature counts as dead after 1M tokens without firing. Loss is FVU per layer. Positions after the attention sink only.
- Init stats (scales, Σ_out) come from the first 32k tokens.
- **Seeds:** all 5 arms × seeds {1, 2} at probe layers 3/10/17/24 (job `q07.plt_seeds`). Seed 0 comes from the full runs.
- **CLT:** TopK, 28 layers × 2048 features (57k in total), k = 16 per layer, decoders [F, L−s, d] for every s→t ≥ s. Arms are `trained` and `frozen_dec` (every block `cov`-random and frozen).

**Lens control.** We fit jlens's estimator with the repo conventions (128 tokens, skip 16, final-block target) on Qwen3-0.6B twice:
- (a) `reinit`: blocks re-drawn from N(0, 0.02), norm gains set to 1;
- (b) `shuffle`: the entries of every block tensor permuted.

Both keep the embedding, final norm and tied unembedding, and use 200 of the `lenses/ours/qwen3-0.6b` prompts. We compare trained J (`lens_n466`), reinit J, shuffle J, identity, and a seeded rotation Q·J_trained, all on the trained model; then each random J on its own model.

**Attribution graphs (own minimal implementation; circuit_tracer is not installed).** Built on the local replacement model as defined in the methods paper.
- **Replay forward:** reproduces HF to 1e-4. It freezes attention probabilities and every RMSNorm scale.
- **Nodes:** features (active, positions ≥ 1), an error node per (layer, position), tokens, and decoder-bias constants. Position 0, the attention sink, is an input node.
- **Edges:** computed by batched backward passes. Edge sums reproduce each target's pre-activation exactly; this is tested and also logged on every real graph.
- **Target rows:** logits (top-K up to 0.95 probability, K ≤ 10), then features in greedy order of influence, up to 2048 rows. The influence coverage of the computed rows is reported.
- **Scores:** replacement and completeness as in the paper, plus the circuit-tracer variant of completeness.
- **Prompts:** 64 per arm: 48 WikiText-103 validation windows of 32 tokens and 16 multihop lens-eval prompts.

**Metrics**
1. **Fidelity.** Per-layer FVU; single-layer splice KL and CE; CE recovered against mean ablation; full-replacement KL and CE with all MLPs replaced and no error terms. Measured on 32 × 128 validation tokens.
2. **Graphs.** Replacement score, completeness, influence coverage, and the decoder-bias share.
3. **Patching faithfulness.**
   - (a) For the top 32 nodes, graph-predicted versus actual change in the top logit when the node is zeroed. Error nodes are held at their clean values and downstream features are recomputed. Run with live attention and with frozen attention. Reported as Spearman, sign agreement and NMSE.
   - (b) Circuit sufficiency: top-N features only, N ∈ {8, 32, 128, 512}, scored as logit recovery and KL.
4. **J-lens.**
   - Readout KL to the model and top-1 agreement per layer.
   - pass@k on the six lens-eval sets, using `scripts/compare_lenses.py` helpers.
   - Patching faithfulness: cos(J_l δ, Σ_{t≥p} Δh_final) for random δ at 10% of ‖h‖.
5. **Diagnostics.** Drift from init (encoder and decoder cosine), neuron-feature fraction (threshold 0.6), and dead fraction.

**Statistics**
- **Graph metrics:** mean over 64 prompts with a 95% bootstrap CI. Arms are compared with a paired bootstrap of the difference against trained and a sign-flip permutation p-value, with Holm correction across the 4 arm-vs-trained comparisons per metric.
- **Per-layer fidelity:** paired Wilcoxon across 28 layers.
- **Seeds:** mean ± sd over 3 seeds per arm and probe layer, with a one-sided Welch test of trained < arm (as in 2602.14111).
- **H2 frontier:** a linear fit of graph metric on mean FVU across all arms, with a leave-one-arm-out residual for each arm.

## 4. Models and data
- **Models.** Stage 1 uses Qwen3-0.6B (28 layers, d 1024, d_mlp 3072). Stage 2 uses Qwen3-1.7B, with F = 16384 and k = 64, the same arms, and Hanna's 1.7B PLT as reference.
- **Training data.** WikiText-103 train, 64M tokens tokenised into 256-token rows; each arm uses the same first 30M. This is a small download with no new large dataset. It is narrower than web text and is listed as a risk.
- **Evaluation data.** WikiText-103 validation (1M tokens, 128-token rows) and the jlens lens-eval sets.

## 5. Compute (GB10 estimates)

- **Basis for the estimates.** The lens-fit timings in the repo (0.6B at 8.5 s/prompt, about 25 TFLOP/s achieved) and FLOP counts:
  - PLT arm: about 9.6 TFLOP per 4096-token step, about 0.7–0.8 s/step with TopK and the activation forward;
  - CLT arm: about 11 TFLOP per 2048-token step.
- **The smoke run logs tok/s and ETA.** If any PLT arm projects above 3 h, tokens drop to 20M for **all** arms.
- **Memory.** A PLT arm needs about 7.5 GB of weights and Adam state, a 3.7 GB buffer and chunked activations, about 20 GB in total. A CLT arm needs about 26 GB.

| job | stage | model | gpu_gb | est_h |
|---|---|---|---|---|
| q07.data | download | 0.6B tok | 0 | 0.3 |
| q07.dl_hanna_0p6b | download | – | 0 | 0.5 |
| q07.smoke | smoke | 0.6B | 30 | 0.45 |
| q07.plt.trained / frozen_dec / frozen_enc / soft_frozen_dec / neuron_init | main | 0.6B | 24 | 2.0 / 1.8 / 1.8 / 2.0 / 2.0 |
| q07.plt_seeds | main | 0.6B | 24 | 2.0 |
| q07.clt.trained / frozen_dec | main | 0.6B | 34 | 2.6 / 2.0 |
| q07.lens.reinit / shuffle | main | 0.6B | 16 | 0.6 / 0.6 |
| q07.eval_plt | main | 0.6B | 32 | 3.0 |
| q07.eval_seeds / eval_clt / eval_lens / summarize | main | 0.6B | 12 / 16 / 12 / 0 | 0.3 / 0.5 / 0.4 / 0.05 |
| **Stage 1 main total** | | | | **21.7** |
| q07.f.plt_trained_long (60M-token trained arm + eval) | followup | 0.6B | 24 | 4.5 |
| q07.f.dl_1p7b_refs | followup | – | 0 | 1.0 |
| q07.f.1p7b_plt (5 arms) | followup | 1.7B | 40 | 20 |
| q07.f.1p7b_lens_eval | followup | 1.7B | 24 | 2.5 |
| q07.f.1p7b_eval | followup | 1.7B | 50 | 5.0 |

## 6. Go/no-go points
1. **Smoke.** It must log tok/s and finish all steps.
   - Every real graph must have conservation_max_rel_err < 1e-2; otherwise the graph metrics are invalid and we fix the code before main.
   - `hanna_plt` must reach mean FVU < 0.5 in its auto-chosen input mode; otherwise the adapter convention is wrong and the arm is dropped and reported.
2. **After the PLT and CLT arms train.**
   - If the trained arm's final FVU is not clearly below its own curve's plateau (the last 20% of steps still improving by more than 5%), run `q07.f.plt_trained_long` before interpreting H1–H3.
3. **Stage 2 (1.7B).**
   - Go if Stage 1 gives a decisive answer on H1–H3, either a clear separation or a clear null, and the orchestrator grants about 28 GPU-h.
   - No-go if the 0.6B graph coverage is below 0.8, which would mean the budget of computed rows has to be fixed first.

## 7. Risks
- **Under-training.** 30M tokens against Hanna's about 1B could bias the trained-vs-frozen gap either way. *Mitigations:* the Hanna reference, learning curves, and the 60M follow-up.
- **Throughput.** The estimates are not yet measured on the GPU, because GPU use is forbidden in this phase. The smoke run measures them, and there is a token-cut rule.
- **Our conventions differ from circuit-tracer.** Position 0 is an input, decoder bias is its own node class, neurons are linearised with the SwiGLU gate frozen, and the row budget is 1024. Absolute scores may therefore differ from published numbers, but they are identical across arms. We also report the circuit-tracer completeness variant.
- **Pretrained-reference conventions.** Hanna's input convention (gain or no gain) is unverified, so `auto` picks by FVU and logs both.
- **Data.** WikiText is a narrow distribution.
- **Shared unified memory** with other tenants. The largest job is 34 + 8 GB.
- **Scoop** by the Korznikov group, on PLT frozen arms. We differentiate as described in §1.
