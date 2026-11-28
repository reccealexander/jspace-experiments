# Q01 PLAN: is J-space composition computed across positions?

Status 2026-11-28: infrastructure built and tested on CPU. No GPU runs yet.
Compute numbers marked (est.) are extrapolations; the smoke job measures the real ones.

## 1. Question

Phase 1a found that the second-order response at a **single residual site** does not
compose J-lens concepts. `d2z/da db` for (argument, relation) pairs injected at one
position ranks the composed answer no better than random direction pairs: median rank
9k-19k of 152k, 4-way identification 22-26% against 25% chance. The Phase 1a write-up
suggests composition may instead happen across positions, with attention moving the
argument's representation to where the relation is read.

Q01 tests that suggestion directly. Inject the two concepts at their **own token
positions**, in prompts where the model actually composes them. Does the mixed partial
across positions,

    I_x = d2 z_readout / d(a s_A u_A @ (l, t_A)) d(b s_B u_B @ (l, t_B)),   t_A != t_B,

rank the composed answer? And which operations carry it: the QK side of attention,
pattern x value gating, or MLPs after transport?

## 2. Literature and scoop check (verified 2026-11-27/28)

Each source below was read in full text (arXiv HTML, or the repo's README and docs),
not only the abstract.

| claim we rely on | source | verified? | nuance |
|---|---|---|---|
| "Beyond a bag of concepts" and "how content enters" are open | 2607.15495 §9.1 (Gurnee et al., 16 Jul 2026) | **Yes, verbatim.** "Beyond a bag of concepts ... how they are bound together ... identifying the structure layered on top of it is an important direction for future work." Also "Mechanistic account of how the J-space is populated ... further work is required to explain how those contents arrive there." | §4.3.2 and A.19.2 identify **OV broadcast heads** (top 1% by OV gain on J-lens vectors; ablating them cuts injected-thought report from 0.54 to 0.09). The QK composition of J-lens vectors is "weaker, though still above baseline". All of this is first order and weights-only; no second-order or binding analysis. App. A.4 has a frozen-QK lens variant. |
| Role binding is not decodable from J-space | 2611.19176 "A Bag of Concepts?" (14 Nov 2026) | **Yes**, with scope. J-space decodes role at or below a matched-rank random subspace. The full residual and the J-complement decode near ceiling. Steering is null; a J-space ablation hurts binding only on Gemma-3-27B-IT. | Models: Qwen3.6-27B, Gemma-3-12B, Gemma-3-27B-IT, one layer each. **Single-site linear decoding and edits only.** Cross-position second-order structure is not tested. |
| Attention gathers variables into readable form; no gate found | 2608.15022 "Gathered, Not Admitted" (15 Aug 2026) | **Yes.** Attention-mediated gathering within a mid-depth window; no MLP in the window contributes positively; "what causes a representation to enter that form is left open". | Activation patching per component. Path patching was not run. No QK/OV second-order decomposition. |
| Lorsa found no QK composition | 2504.20938 (Lorsa, Apr 2025) | **Weaker than stated.** The paper says "we failed in our early attempts to find Lorsa heads with Q/K composition" (cross-layer Q/K composition of the induction-head kind). | This is an anecdotal negative, not a result. |
| Second-order structure is "context-switched"; the J x J block is untested | github.com/RaphaelKhalid/hspace (last push 29 Oct 2026), `hlens/paper/moonshot-2026-10-27.md` | **Yes.** "Second-order computation is real but context-switched"; §7 lists the J x J block `P_J H P_J` (its invariance across contexts) as untested. | **Partial overlap.** Its AND battery (§4m, Qwen3.5-0.8B) includes "cross" cells with factors at their own positions. Those show large z (+23, +24) against a Sigma-random null only, do not survive the stronger mismatched-pair null, and use item-specific factor directions, not J-lens directions. No attention/MLP decomposition. |

**Newer work (searched 27-28 Nov 2026).** I ran arXiv API queries for "Jacobian lens", "J-space", "J-lens" and "verbalizable workspace" (all post-July 2026 hits listed below), plus web searches for cross-position Hessians, binding in J-space, and second-order mixed partials. Post-July 2026 J-space papers:

- 2607.12792 (danger recognition)
- 2607.21981 (J-CoT)
- 2608.17638 (MoE routing)
- 2608.25347 (readout math; first-order Jacobian energy between positions)
- 2609.35599
- 2610.04316 (safety-content accessibility)
- 2611.01342 (J-Anchor)
- 2611.02153 (collusion)
- 2611.26590 (VLM workspace)
- 2611.33304 (Platonic J-space)

None of them computes cross-position second-order interactions of J-lens directions, or attributes composition to QK, PV or MLP. A ResearchGate preprint ("Probing the Formation and Dynamics of J-Space", Kiruluta) *proposes* subspace-restricted Hessians and binding diagnostics, but it is a methods proposal with no results we could find.

**Verdict.** The premise holds. Phase 1a's single-site null is ours, and the four cited claims are real, although the Lorsa claim is weaker than QUESTIONS.md states. The question is **not scooped**. The closest work, the H-space AND battery's cross cells, is a weak-null, non-J, undecomposed version. We strengthen the design against it in three ways:

- J-lens directions specifically
- the strong controls H-space lacked: same-site, Sigma-matched, unrelated-J, logit-lens, and a counterfactual argument
- an exact route decomposition and per-head attribution, which nobody has done

## 3. Hypotheses and falsifiable predictions

**H1 (cross-position composition).** On prompts where the model composes A and B, the
cross-position J-lens interaction `I_x` ranks the composed answer far above (i)
same-site J-lens pairs in the same prompt, (ii) Sigma-matched random pairs at the same
two positions, and (iii) logit-lens pairs.

- P1a (F1, relation x argument): 4-way relation identification by `I_x` is >= 0.40
  (item-level mean, bootstrap 95% CI lower bound > 0.25). The per-item log10 rank of
  the answer in `I_x` is lower than for `jsT` and `sx0` (paired Wilcoxon, Holm p < 0.05).
  **Refuted if** the identification CI includes 0.25 *and* `I_x` is not better than
  `sx0`, while the positive control `dx` passes (identification >= 0.40).
- P1b (F2, two-hop): `I_x` (bridge entity at its best non-final site x relation word)
  ranks the answer better than `sx0` (p < 0.05). The counterfactual pair `mx`
  (u_{swap_to} x relation) ranks the *swap answer* better than `sx0`.
  **Refuted if** both are at the random level.
- P1c (F3, binding): the bound pair (u_city at its token x u_entity at the query
  token) has a positive binding interaction `c_bind . I` (c_bind = queried city logit
  minus other city logit) for most items. The unbound pair has a negative one.
  Paired bound minus unbound > 0 (Wilcoxon p < 0.05).
  **Refuted if** bound and unbound do not differ.
- P1d (counterfactual operator, F1): `mx` (a *different* argument's J-vector at the
  argument token) ranks ans(arg', rel). **Refuted if** at the `sx0` level. A pass means
  the composition is a function of the J-direction, not of the token that is present.

**H2 (route).** The cross-position interaction is carried by attention's own nonlinearity, split
into a QK-side part (`qknorm + score + softmax`) and a gating part (`pv`: one
concept moves the pattern while the other is the transported value). It is not carried
by MLPs acting after transport.

- P2a: for `jx` (and `dx`) the median absolute share of `c . I` in the attention
  routes is >= 0.5, and the MLP share is <= 0.25. **Refuted if** the MLP share exceeds
  the attention share ("transport, then combine in an MLP": still cross-position, but
  the composition is local).
- P2b: same-site pairs (`jsT`) have a *lower* attention share than `jx` (consistent with
  Phase 1a, where freezing patterns kept 55-71% of the same-site interaction).
- P2c: the top heads by `|pv + score + softmax|` attribution are enriched in the
  J-lens OV broadcast heads (top 5% by OV gain), hypergeometric p < 0.05.
  **Refuted if** they show no enrichment.
- P2d (F3): the binding contrast is carried by `pv` + `score/softmax` at the query
  position (QK match of entity, PV transport of city). **Refuted if** it is mostly MLP or norm.

Phase 1c found that cross-position responses are nearly linear (first-order error 0.07-0.08 even at
eps = 1). So `I_x` will be *small*. All primary metrics are therefore scale-free (ranks,
identification, signs), as in Phase 1a.

## 4. Design

### Instrument (src/q01)

- **`Q3` wraps an HF Qwen3**. Its own embed -> blocks -> final norm -> lm_head loop adds
  perturbations to block outputs (the jlens and `jspace.residual_edits` site).
- **Every nonlinear primitive is a switchable op** in `tape.py`: RMSNorm, QK-norm, the
  q k^T bilinear, softmax, the p v bilinear, SwiGLU and the final norm. Each can run
  exactly or as its tangent plane at the clean point.
- **Exact full-vocab mixed partial** by nested forward-mode AD (`torch.func.jvp` of `jvp`;
  SiLU is written as `g * sigmoid(g)` because `silu_backward` has no forward-mode rule).
  It is checked against:
  - reverse-over-reverse on the target contrast (the CONVENTIONS.md method), for every
    decomposed pair
  - Phase 1a's central difference of the exact dz/da (tests)
  - fp64 finite differences on tiny models (tests)
- **Route decomposition.** By the second-order adjoint identity, `d2z = sum_ops
  lambda^T D2op[tau_a, tau_b]`. Linearizing ops keeps the first derivatives and zeroes
  their own terms, so the routes {attn_qk, attn_pv, mlp, norm} sum **exactly** to `I`
  (tested to 1e-9). Each route gives a full-vocab `I_route`, which shows what that route
  composes.
- **Per-site attribution** (`attribution.py`). Two forward-mode passes (the tangents) and
  one reverse pass (the adjoints) give every op's closed-form share of `c . I`: per layer
  and head for score/softmax/pv, and by query position (A, B, readout, other) for pv,
  mlp and norm. It is tested to sum to the exact value and to match the routes.
- **Phase 1a comparability.** A frozen-attention-pattern variant and the finite 2x2
  interaction at eps = 0.1 and 0.3 x ||h||.

### Prompt families (src/q01/data.py)

- **F1, relation x argument**: flexible-generalization.json, 16 functions x 4
  arguments = 64 items, each in two variants.
  - "natural": the argument word is present.
  - "slot": the argument is replaced by `X`, so the injected direction is its only
    source and the operating point is not saturated.
  - A = argument token, B = relation-word token (e.g. `capital`, `speak`, `squared`).
- **F2, two-hop**: probe-swap.json, 90 items.
  - B = relation keyword (the earliest of a fixed list).
  - A = the bridge entity at the non-final position where its J-lens rank is best on
    the clean run. That choice is first-order and blind to `I`.
  - Counterfactual: `swap_to` -> `swap_answer`.
- **F3, binding**: 64 generated prompts of the form "{E1} lives in {C1}. {E2} lives in
  {C2}. {Eq} lives in", with entities and cities single-token, and the query
  balanced between first and second entity.

### Pair kinds (directions unit-norm, scaled by ||h_l[t]|| at their own site)

| kind | A side | B side | role |
|---|---|---|---|
| `jx` | J(arg) @ t_A | J(rel) @ t_B | **primary, cross-position** |
| `jsA` / `jsT` | J(arg), J(rel) both @ t_A / @ final | | same-site controls (Phase 1a analog in the same prompt) |
| `lx` | logit(arg) @ t_A | logit(rel) @ t_B | logit-lens control |
| `sx0`, `sx1` | Sigma-random @ t_A | Sigma-random @ t_B | Sigma-matched null (massive dims dropped) |
| `ix` | isotropic @ t_A | isotropic @ t_B | isotropic null |
| `ux` | J(random word) @ t_A | J(random word) @ t_B | unrelated-J null (J-directions are 2x more nonlinear, 1c) |
| `mx` | J(arg') @ t_A | J(rel) @ t_B | counterfactual operator (target ans(arg', rel)) |
| `dx` | h(nat) - h(arg->X) @ t_A | h(nat) - h(rel->X) @ t_B | **positive control**: natural activation-difference directions |
| `dJ` | activation diff @ t_A | J(rel) @ t_B | mixed |
| F3: `bound`, `unbound`, `match` | J(city_q) / J(city_other) / J(entity) @ first mention | J(entity) @ query | binding contrast, QK match |

Layers: depth 0.40 and 0.55 (8B: L14, L19; 1.7B: L11, L15), inside the Phase 0 swap
window and where 2608.15022 places transport.

## 5. Controls (summary)

1. Same-site pairs in the same prompt (`jsA`, `jsT`).
2. Sigma-matched random directions at the same two positions (2 draws), isotropic
   random, and unrelated J-lens pairs.
3. Logit-lens directions.
4. The pair-independent ("generic curvature") component is removed by deflating `I`
   along the mean control interaction (Phase 1a follow-up (a)), giving `rank_I_defl`.
5. Positive control `dx`. It tells a real null (J-directions do not compose, though the
   instrument sees composition along natural directions) from an insensitive
   instrument (both fail, so composition is not a local second-order effect).
6. First-order baselines: the answer's rank in `g_a`, `g_b` and `g_a + g_b`. Composition
   must beat additivity.
7. Numerics: reverse-over-reverse check on every decomposed pair, an additivity
   residual on every decomposition, and an attribution-sum residual.

## 6. Models and data

- **Main: Qwen3-8B**, fp32, eager-equivalent attention (our op), Neuronpedia lens (36 layers).
- **Replication: Qwen3-1.7B** (Neuronpedia lens).
- Followup: Qwen3-4B. Smoke: Qwen3-0.6B with our lens.
- Sigma: residuals from 32 WikiText records (the lens-fit prompts in
  `lenses/ours/qwen3-0.6b/prompts.json`), positions 16 .. T-2, up to 64 per record.
- Answer scoring: Phase 1a `answer_ids` (surface variants plus the Qwen3 gloss).
- No downloads. Everything needed is in HF_HOME and `lenses/`.

## 7. Metrics and statistics

- **Unit of analysis.** The item, pooling layers and F1 variants by averaging per item.
  The primary analysis uses items the model answers correctly at baseline.
  Expected n is about 55-64 for F1, about 54 for F2 (Phase 0: 54 of 90 two-hop items
  correct on 8B), and about 60 for F3.
- **Primary:**
  - F1: relation identification (4-way, chance 0.25) by `I_x`, item-level mean with a
    10k-bootstrap CI over items.
  - F1/F2: per-item log10 answer rank. Paired Wilcoxon of `jx` against `jsT`, `jsA`,
    `sx0`, `lx` and `ux`, Holm-corrected.
  - F3: paired Wilcoxon of the bound minus unbound binding interaction, and the
    fraction of items with bound > unbound.
- **Power.** At n = 55, a Wilson 95% half-width at p = 0.45 is about 0.13. So
  identification of 0.42 or more is detectable against 0.25. Phase 1a's best non-null
  cell, logit-lens at 8B 69% depth, reached 0.40.
- **Secondary:** median rank, top-10/top-100 fractions, deflated rank, finite-eps ranks,
  normalized strength `||I|| / sqrt(||g_a|| ||g_b||)`, route shares and ranks, the
  frozen-pattern ratio, and position and head attribution.

## 8. Decision rule (implemented in `src/analyze.py::decision`)

- **H1 SUPPORTED** if P1a holds (identification >= 0.40 with CI lower bound > 0.25,
  and `jx` beats `jsT` and `sx0` at Holm p < 0.05) **and** it replicates on F2 (`jx`
  better than `sx0`, p < 0.05) or F3 (bound > unbound, p < 0.05).
- **H1 REFUTED** if P1a fails while the `dx` positive control reaches identification >= 0.40.
- **NULL, UNINFORMATIVE** if both fail. Then the composition is not visible in the local
  second derivative. Go to the intervention-scale finite interaction (eps = 0.3, already
  logged) and the follow-up.
- **H2** is read from `jx`. SUPPORTED if the attention share is >= 0.5 and the MLP share
  is <= 0.25. REFUTED if the MLP share exceeds the attention share. MIXED otherwise.
- Go/no-go for follow-ups: run the head-level causal follow-up only if H1 is SUPPORTED
  or PARTIAL on 8B. In that follow-up, ablate or freeze the top attributed heads' QK or
  PV terms and measure the 2x2 swap interaction.

## 9. Compute

The timings are extrapolations. The repo's Phase 1a log gives 2,304 rows on 8B in
3,056 s, at about 0.3 s per double-vjp gradient on 8-12 tokens. Phase 1c gives
5.4 s/config at up to 64 tokens. Nested jvp is expected to cost about 1 double-vjp. Each
(item, layer) row runs:

- 11 pair kinds x (nested jvp + one jvp + a batched forward)
- about 5 decompositions x (4 routes + frozen + a rev-rev check)
- about 4 attributions (3 passes)

That is about 80 passes per row.

| job | stage | model | rows (items x layers) | est. s/row (GB10) | gpu_gb | cpu_gb | est. h (incl. 1.5x margin) |
|---|---|---|---|---|---|---|---|
| q01.smoke | smoke | Qwen3-0.6B | 8 + 4 + 4 | 10 | 10 | 8 | 0.2 |
| q01.main_8b | main | Qwen3-8B | 256 + 180 + 128 = 564 | 30 (est.) | 46 | 8 | 7.0 |
| q01.main_1.7b | main | Qwen3-1.7B | 564 | 10 (est.) | 16 | 8 | 2.4 |
| q01.followup_4b | followup | Qwen3-4B | 564 | 18 (est.) | 26 | 8 | 4.3 |

CPU dry run (0.6B, measured): about 147 s/row, which is about 160 forward-equivalents
(a batched 5-prompt forward takes 0.9 s). The 8B GPU estimate takes 160
forward-equivalents x 0.15 s per bandwidth-bound 8B fp32 forward (33 GB / about
250 GB/s), which gives about 25 s, and rounds it up to 30 s/row.

**Stage 1 = 9.4 GPU-h** (8B + 1.7B), below the 24 GPU-h budget. A smoke measurement
showing s/row more than 2x above the estimate would trigger cutting the
decomposition to `jx`, `dx` and `jsT` (about 40% of the passes).

Memory: 8B fp32 weights are 32.8 GB, the lens 2.4 GB fp32, and activations for T <= 40
are under 1 GB. Phase 1c ran 8B fp32 eager at a 48 GB cap.

## 10. Risks

1. **Signal size.** Cross-position responses are nearly linear (1c), so `I_x` is small
   and may be dominated by generic curvature (norms). Mitigations: scale-free metrics,
   deflation, the route decomposition, and the `dx` positive control.
2. **Saturation.** In "natural" prompts the composition is already on, and the local
   mixed partial can be small or negative. The "slot" variant and `rank_negI` cover this.
3. **Local vs. finite.** Phase 0.7 found that FD at 0.1 ||h|| disagrees with the exact
   d2 at a single site. The eps = 0.1 and 0.3 finite interactions are logged per pair so
   the local and intervention-scale answers can be compared.
4. **The F2 site choice is data-dependent.** It is first-order and blind to `I`, and
   every control uses the same site. The F2 relation word is heuristic; it is listed in
   each row's `pos`.
5. **Tokenization.** Concepts without a single-token form are skipped (logged as
   `skipped`). Activation-difference controls need equal-length counterfactual texts and
   are skipped otherwise.
6. **Shared machine.** The 8B job holds about 46 GB. It is resumable per (item, layer)
   row, so an OOM kill loses at most one row.
7. **Scope.** The decomposition is exact for Qwen3's op set. It assumes no sliding
   window (asserted) and no padding (single prompts).
