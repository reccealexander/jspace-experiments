"""Minimal Qwen-Scope TopK SAE loader (2605.11887; HF repos Qwen/SAE-Res-Qwen3-*-Base-*).

Checkpoint format (repo README): ``layer{n}.sae.pt`` is a dict of fp32 tensors
W_enc [d_sae, d], W_dec [d, d_sae], b_enc [d_sae], b_dec [d]; hook point = residual stream
after block n (the same point jlens records); encoder = TopK(h @ W_enc^T + b_enc).
Files are loaded with ``weights_only=True`` (tensors only, no pickled code) and ``mmap``.
"""

from __future__ import annotations

import torch


class TopKSAE:
    def __init__(self, W_enc, b_enc, W_dec, b_dec, k: int):
        self.W_enc, self.b_enc, self.W_dec, self.b_dec, self.k = W_enc, b_enc, W_dec, b_dec, k
        self.d_sae, self.d = W_enc.shape

    @classmethod
    def load(cls, path: str, k: int, device="cpu", dtype=torch.float32):
        sd = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        missing = {"W_enc", "b_enc", "W_dec", "b_dec"} - set(sd)
        if missing:
            raise KeyError(f"{path}: missing {sorted(missing)}")
        W_dec = sd["W_dec"]
        if W_dec.shape[0] != sd["W_enc"].shape[1]:  # tolerate [d_sae, d] layout
            W_dec = W_dec.T
        return cls(sd["W_enc"].to(device, dtype), sd["b_enc"].to(device, dtype),
                   W_dec.to(device, dtype), sd["b_dec"].to(device, dtype), k)

    @classmethod
    def from_hub(cls, repo: str, layer: int, k: int, device="cpu", local_files_only: bool = True):
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo, f"layer{layer}.sae.pt", local_files_only=local_files_only)
        return cls.load(path, k, device)

    def pre(self, h: torch.Tensor) -> torch.Tensor:
        return h.to(self.W_enc) @ self.W_enc.T + self.b_enc

    def encode(self, h: torch.Tensor) -> torch.Tensor:
        pre = self.pre(h)
        vals, idx = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, idx, vals)

    def decode(self, acts: torch.Tensor) -> torch.Tensor:
        return acts @ self.W_dec.T + self.b_dec

    def fve(self, H: torch.Tensor) -> float:
        """Fraction of variance explained on residuals H [n, d] (validity check when a
        base-model SAE is applied to the post-trained model)."""
        H = H.to(self.W_enc)
        rec = self.decode(self.encode(H))
        return 1.0 - ((H - rec) ** 2).sum().item() / ((H - H.mean(0)) ** 2).sum().item()

    def directions(self, idx) -> torch.Tensor:
        """Unit decoder directions [n, d]."""
        D = self.W_dec[:, torch.as_tensor(idx, device=self.W_dec.device)].T
        return D / D.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    def top_active(self, h: torch.Tensor, n: int):
        """Indices and activations of the n most active features at one residual h [d]."""
        a = self.encode(h[None])[0]
        vals, idx = a.topk(n)
        keep = vals > 0
        return idx[keep], vals[keep]
