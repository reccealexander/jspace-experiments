"""Q02: what does J-space miss? Unverbalizability map and NLA J/non-J decomposition.

Modules
-------
verbalizer   Verbalizer interface (explain / reconstruct / ask) with NLA, Activation Oracle and
             J-lens backends. Shared with Q06.
jsplit       J-space decompositions (k-sparse cone, rank-r subspace) and their controls,
             norm-matched recomposition, subspace-resolved FVE.
jdir         Directional Jacobian-lens quantities for *modified* models (J v by forward-mode AD,
             J^T u by one backward pass), matching the jlens estimator convention.
plant        Concept vectors, additive injection hooks, reader-LoRA plants (linear / XOR).
arms         Detection arms: probes, J-lens readout ranks, NLA / AO matching, self-report.
grading      Deterministic text grading (concept matching, claim splitting, overlap, specifics).
stats        Wilson intervals, bootstrap, permutation tests, AUROC, Holm.
"""
