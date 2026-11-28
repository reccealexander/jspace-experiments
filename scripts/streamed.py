"""Layer-streamed forward passes for Qwen3 checkpoints too large to load whole on the
memory-constrained device (e.g. Qwen3-32B: 64 GB in bf16).

Each decoder layer is built on the meta device, its weights are read from the
safetensors shards straight into bf16 GPU tensors, every prompt's hidden state is
pushed through it, and the layer is freed. Peak memory is one layer plus the
hidden states. A callback sees the residual stream after each layer.

`python scripts/streamed.py --check Qwen/Qwen3-0.6B` compares the streamed
residuals with an ordinary full-model forward pass.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import torch
import transformers
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RotaryEmbedding


class Checkpoint:
    """Tensor access by name across the safetensors shards of a HF checkpoint."""

    def __init__(self, hf_id):
        self.path = snapshot_download(hf_id, allow_patterns=["*.json", "*.safetensors"])
        idx = os.path.join(self.path, "model.safetensors.index.json")
        if os.path.exists(idx):
            with open(idx) as f:
                self.weight_map = json.load(f)["weight_map"]
        else:
            with safe_open(os.path.join(self.path, "model.safetensors"), framework="pt") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}  # noqa: SIM118

    def get(self, names, device, dtype):
        by_file = defaultdict(list)
        for n in names:
            by_file[self.weight_map[n]].append(n)
        out = {}
        for file, ns in by_file.items():
            with safe_open(os.path.join(self.path, file), framework="pt", device=str(device)) as f:
                for n in ns:
                    out[n] = f.get_tensor(n).to(dtype)
        return out

    def prefixed(self, prefix):
        return [n for n in self.weight_map if n.startswith(prefix)]


@torch.no_grad()
def streamed_forward(hf_id, token_ids, callback, *, device="cuda", dtype=torch.bfloat16):
    """Run each prompt in ``token_ids`` (list of 1-D LongTensors) through the model
    one layer at a time. ``callback(layer, hiddens)`` is called after each layer
    with the list of [1, T, d] residuals (block outputs, before the final norm).
    Returns (final_norm_weight, unembedding_weight) for readouts."""
    ck = Checkpoint(hf_id)
    config = transformers.AutoConfig.from_pretrained(hf_id)
    config._attn_implementation = "sdpa"
    embed = ck.get(["model.embed_tokens.weight"], device, dtype)["model.embed_tokens.weight"]
    rotary = Qwen3RotaryEmbedding(config).to(device)
    hs, pos, pe, masks = [], [], [], []
    for ids in token_ids:
        ids = ids.to(device)[None]
        h = embed[ids]
        p = torch.arange(ids.shape[1], device=device)[None]
        hs.append(h)
        pos.append(p)
        pe.append(rotary(h, p))
        masks.append(create_causal_mask(config=config, inputs_embeds=h, attention_mask=None,
                                        past_key_values=None, position_ids=p))
    for i in range(config.num_hidden_layers):
        prefix = f"model.layers.{i}."
        sd = {k[len(prefix):]: v for k, v in ck.get(ck.prefixed(prefix), device, dtype).items()}
        with torch.device("meta"):
            layer = Qwen3DecoderLayer(config, i)
        layer.load_state_dict(sd, assign=True)
        layer.eval()
        for j in range(len(hs)):
            hs[j] = layer(hs[j], attention_mask=masks[j], position_embeddings=pe[j], position_ids=pos[j])
        callback(i, hs)
        del layer, sd
    head = "lm_head.weight" if "lm_head.weight" in ck.weight_map else "model.embed_tokens.weight"
    tail = ck.get(["model.norm.weight", head], device, dtype)
    return tail["model.norm.weight"], tail[head], config


def check(hf_id, prompts):
    import jlens
    from jlens.hooks import ActivationRecorder

    tok = transformers.AutoTokenizer.from_pretrained(hf_id)
    ids = [tok(p, return_tensors="pt").input_ids[0] for p in prompts]
    streamed = {}
    streamed_forward(hf_id, ids, lambda i, hs: streamed.__setitem__(i, [h.float().clone() for h in hs]))
    hf = transformers.AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.bfloat16, device_map="cuda")
    model = jlens.from_hf(hf, tok)
    worst = 0.0
    for j, x in enumerate(ids):
        with torch.no_grad(), ActivationRecorder(model.layers, at=list(range(model.n_layers))) as rec:
            model.forward(x[None].cuda())
        for i in range(model.n_layers):
            ref = rec.activations[i][0].float()
            rel = ((streamed[i][j][0] - ref).norm() / ref.norm()).item()
            worst = max(worst, rel)
    print(f"streamed vs full forward: max relative difference over layers/prompts = {worst:.2e}")
    return worst


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", required=True)
    args = parser.parse_args()
    check(args.check, ["Fact: The currency used in the country shaped like a boot is",
                       "The quick brown fox jumps over the lazy dog because"])
