"""Tiny random-init Qwen3 assets for CPU tests (real Qwen3 tokenizer, offline).

* ``tiny``: a 4-block Qwen3 (hidden 64) saved with the Qwen3-0.6B tokenizer, wrapped by jlens,
  with a J-lens fitted on 3 prompts.
* ``tiny_nla``: an NLA directory laid out like asher577/nla-qwen3-8b (``av/``, ``ar/``,
  ``nla_meta.yaml``, ``nla_config.json``) built from random tiny Qwen3s, reading layer 2.
* ``tiny_ao``: a random LoRA adapter on the tiny model (Activation Oracle format).
"""

from __future__ import annotations

import json
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

TOKENIZER = "Qwen/Qwen3-0.6B"
NLA_LAYER = 2
N_LAYERS = 4

PROMPTS = [
    "The history of the city begins in the twelfth century, when a small market grew up around the bridge over "
    "the river. Over the following centuries the town expanded along both banks.",
    "In mathematics, a group is a set equipped with an operation that combines any two elements to form a third "
    "element, satisfying associativity, identity and invertibility.",
    "The volcano erupted several times during the nineteenth century, covering nearby villages in ash and forcing "
    "thousands of residents to leave their farms for the coast.",
]

ASHER_META = {
    "kind": "nla_dataset",
    "extraction": {"base_model": "tiny", "d_model": 64, "layer_index": NLA_LAYER, "norm": "none"},
    "tokens": {"injection_char": "㈎", "injection_token_id": 149705, "injection_left_neighbor_id": 29,
               "injection_right_neighbor_id": 522, "critic_suffix_ids": None},
    "prompt_templates": {
        "actor": "You are a meticulous AI researcher conducting an important investigation into activation vectors "
                 "from a language model. Your overall task is to describe the semantic content of that activation "
                 "vector.\n\nWe will pass the vector enclosed in <concept> tags into your context. You must then "
                 "produce an explanation for the vector, enclosed within <explanation> tags. The explanation "
                 "consists of 2-3 text snippets describing that vector.\n\nHere is the vector:\n\n<concept>"
                 "{injection_char}</concept>\n\nPlease provide an explanation.",
        "critic": "Summary of the following text: <text>{explanation}</text> <summary>",
    },
}


def tiny_config(n_layers=N_LAYERS, seed=0):
    from transformers import Qwen3Config

    return Qwen3Config(vocab_size=151936, hidden_size=64, intermediate_size=128, num_hidden_layers=n_layers,
                       num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=1024,
                       tie_word_embeddings=False, rms_norm_eps=1e-6, attn_implementation="eager")


def make_model(n_layers=N_LAYERS, seed=0):
    from transformers import Qwen3ForCausalLM

    torch.manual_seed(seed)
    m = Qwen3ForCausalLM(tiny_config(n_layers))
    with torch.no_grad():  # larger init so tiny random models are not near-constant
        for p in m.parameters():
            if p.ndim == 2:
                p.normal_(0, 0.08)
    return m.eval()


@pytest.fixture(scope="session")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TOKENIZER)


@pytest.fixture(scope="session")
def tiny(tmp_path_factory, tokenizer):
    import jlens
    from transformers import AutoModelForCausalLM

    root = tmp_path_factory.mktemp("tiny")
    model_dir = str(root / "model")
    make_model().save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    hf = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, attn_implementation="eager")
    lm = jlens.from_hf(hf, tokenizer)
    lens = jlens.fit(lm, PROMPTS, dim_batch=16)
    lens_path = str(root / "lens.pt")
    lens.save(lens_path, dtype=torch.float32)
    return {"dir": model_dir, "hf": hf, "lm": lm, "lens": lens, "lens_path": lens_path, "tok": tokenizer}


@pytest.fixture(scope="session")
def tiny_nla(tmp_path_factory, tokenizer):
    import yaml
    from safetensors.torch import save_file

    root = tmp_path_factory.mktemp("nla")
    av = make_model(seed=1)
    av.save_pretrained(str(root / "av"))
    tokenizer.save_pretrained(str(root / "av"))
    ar = make_model(n_layers=NLA_LAYER + 1, seed=2)
    ar.save_pretrained(str(root / "ar"))
    torch.manual_seed(3)
    save_file({"weight": torch.randn(64, 64) * 0.1}, str(root / "ar" / "value_head.safetensors"))
    with open(root / "nla_meta.yaml", "w") as f:
        yaml.safe_dump(ASHER_META, f, allow_unicode=True)
    json.dump({"name": "tiny", "layer": NLA_LAYER, "d_model": 64, "mode": "regular", "max_new_tokens": 12,
               "fve_baseline": 0.5}, open(root / "nla_config.json", "w"))
    return str(root)


@pytest.fixture(scope="session")
def tiny_ao(tmp_path_factory, tiny):
    from peft import LoraConfig, get_peft_model

    root = tmp_path_factory.mktemp("ao")
    base = make_model(seed=0)
    cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM",
                     init_lora_weights=False)
    pm = get_peft_model(base, cfg)
    pm.save_pretrained(str(root))
    return str(root)
