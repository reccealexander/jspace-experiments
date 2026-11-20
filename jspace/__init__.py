"""J-space tools on top of jlens: lens vectors, interventions, decomposition."""

from jspace.decompose import Decomposition, nn_omp, nnls_pg
from jspace.interventions import (
    ablate_topk,
    final_logits,
    project_out,
    residual_edits,
    residuals,
    residuals_batched,
    steer,
    swap,
    swap_clamped,
)
from jspace.vectors import (
    LensVectors,
    effective_unembed,
    first_token_ids,
    mean_residual_norms,
    norm_gain,
    primary_token,
    token_variants,
)

__all__ = [
    "Decomposition", "LensVectors", "ablate_topk", "effective_unembed", "final_logits",
    "first_token_ids", "mean_residual_norms", "nn_omp", "nnls_pg", "norm_gain",
    "primary_token", "project_out", "residual_edits", "residuals", "residuals_batched", "steer", "swap", "swap_clamped",
    "token_variants",
]
