# Phase 1c: linearity radius (2026-11-21)

Script: `scripts/linearity_radius.py`. Raw data: `1c_qwen3-{4b,8b}.json`.
Per-depth tables: `1c_qwen3-{4b,8b}.log`.

## Setup

- **Models**: Qwen3-4B and 8B in fp32 with eager attention, using Neuronpedia's J-lenses.
- **Grid**: 24 prompts (16 two-hop, 8 WikiText) × 2 positions (final, middle) ×
  8 depths (20-90%) × 4 direction types = 1,536 configurations per model.
- **Perturbation**: add `eps · ‖h‖ · v` to one residual. Compare the true change in
  the final-position logits with the first-order (`eps g1`) and second-order
  (`+ eps²/2 g2`) Taylor predictions. `g1` and `g2` are exact full-vocabulary
  directional derivatives.
- **Error measure**: relative error on mean-centered logits.
- **Derivative check**: `g2` agrees with exact reverse-over-reverse on the top
  logit. Median relative error is 2.4e-4 and the 90th percentile 1.7e-3 for both
  models; the few large values come from near-zero `g2` entries.

## Results (medians over the readout band, 38-92% depth)

| direction | model | r1 @ 0.1 | r2 @ 0.1 | r1 @ 0.3 | r2 @ 0.3 | r1 @ 1 | r2 @ 1 | r2 < r1 @ 1 | cos(J̄v, local) |
|---|---|---|---|---|---|---|---|---|---|
| active J-lens | 4B | 0.006 | 0.0011 | 0.049 | 0.028 | 0.30 | 0.60 | 6% | 0.89 |
| active J-lens | 8B | 0.007 | 0.0017 | 0.053 | 0.038 | 0.34 | 0.77 | 7% | 0.94 |
| inactive J-lens | 4B | 0.006 | 0.0010 | 0.043 | 0.024 | 0.31 | 0.54 | 10% | 0.91 |
| inactive J-lens | 8B | 0.007 | 0.0016 | 0.050 | 0.034 | 0.34 | 0.67 | 9% | 0.95 |
| random | 4B | 0.003 | 0.0005 | 0.029 | 0.012 | 0.21 | 0.31 | 12% | 0.36 |
| random | 8B | 0.002 | 0.0004 | 0.020 | 0.009 | 0.17 | 0.24 | 16% | 0.39 |
| logit lens | 4B | 0.004 | 0.0008 | 0.033 | 0.020 | 0.27 | 0.45 | 7% | 0.31 |
| logit lens | 8B | 0.004 | 0.0007 | 0.030 | 0.019 | 0.23 | 0.33 | 7% | 0.25 |

`r1` and `r2` are the first- and second-order relative prediction errors at
perturbation size `eps` (in units of ‖h‖).

## Findings

1. **Interventions of the sizes we use are in the linear regime.** At 10% of the
   residual norm (Phase 0 swaps edit 2-10% per layer), first order predicts the
   logit change to within about 0.7%, and second order to within about 0.2%.
2. **The Taylor series stops converging between 0.3 and 1 times the residual
   norm.** At 0.3, second order still improves on first order in 69-86% of
   J-direction configurations, but only modestly (5% → 3-4%). At 1, second order
   is *worse* than first order in over 90% of configurations. The response
   saturates rather than curving smoothly.
3. **J-space directions are about twice as nonlinear as random or logit-lens
   directions**, and the nonlinearity grows with depth. In 8B, the first-order
   error at eps = 1 along active directions rises from 0.17 at 20% depth to 1.17
   at 90%. Along random directions it stays at 0.14-0.38.
4. **The averaged J-lens is locally faithful only along J-space directions.**
   Inside the band, the cosine between `J̄v` and the true local Jacobian is
   0.89-0.95 for J-lens directions, against 0.25-0.39 for random and logit-lens
   directions. Below about 40% depth it is lower for every type (4B: 0.30 at 20%).
5. **Cross-position effects are nearly linear.** A perturbation at a middle
   token, read out at the final token, has a first-order error of 0.07-0.08 even
   at eps = 1. The same perturbation applied at the final token itself has
   0.59-0.64.
6. **Caveat on scale**: 41-72% of ‖h‖ sits in the 3 largest-magnitude
   (massive-activation) dimensions. Relative to the rest of the residual, the
   perturbations are about 1.2-1.4 times larger than eps suggests.

## Implications for 1a (interaction lens)

- Second-order terms are the leading correction at intervention scales, but they
  are small: about 0.1-0.2% of the response at eps = 0.1. 1a is therefore a
  small-signal analysis. It should test whether the interaction readouts are
  *structured* (whether they rank the composed answer highly), not whether they
  are large.
- Same-position pairs carry most of the nonlinearity. Cross-position
  interactions are expected to be weak, so 1a should treat same-position pairs as
  the main case and cross-position pairs as a secondary check.
- Local curvature cannot explain the steep α=1 → α=2 drop in swap performance
  (Phase 0). That drop has to come from edits accumulating over layers and
  positions.
