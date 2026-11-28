"""Minimal GRPO / REINFORCE-with-baseline LoRA trainer (no trl).

Reusable by other projects::

    import sys; sys.path.insert(0, "projects/q03_obfuscation_pressure/src")
    from q03.rl import GRPOConfig, GRPOTrainer, LoraSpec, make_lora_model
"""

from q03.rl.grpo import group_advantages, kl_k3, policy_loss, token_logprobs
from q03.rl.hooks import capture_residuals, causal_lm, decoder, layers, lm_head, residual_edit
from q03.rl.rollout import Batch, generate, pack
from q03.rl.trainer import GRPOConfig, GRPOTrainer, LoraSpec, Task, make_lora_model

__all__ = ["Batch", "GRPOConfig", "GRPOTrainer", "LoraSpec", "Task", "capture_residuals", "causal_lm", "decoder",
           "generate", "group_advantages", "kl_k3", "layers", "lm_head", "make_lora_model", "pack", "policy_loss",
           "residual_edit", "token_logprobs"]
