"""Loaded at interpreter start by scripts/capped.sh (via PYTHONPATH). Caps PyTorch's
GPU allocations at JSPACE_GPU_GB independently of the CPU memory limit."""
import os

_gb = os.environ.get("JSPACE_GPU_GB")
if _gb:
    import torch

    if torch.cuda.is_available():
        _total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(_gb) * 1e9 / _total))
