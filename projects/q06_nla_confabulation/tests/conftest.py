"""Tiny random-init Qwen3 models (real Qwen3 tokenizer, hidden 64, 4 layers) saved to a
session temp dir, plus random LoRA adapters, an NLA sidecar and a random J-lens, so the
production loading code paths run unchanged on CPU."""

import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
import yaml  # noqa: E402

PROJ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(PROJ, "data")
N_LAYERS, D = 4, 64

CORPUS = [
    "After the battle the emperor Napoleon withdrew towards Paris while the Duke of Wellington held the ridge near "
    "Waterloo. In June 1815 the Prussian army under Marshal Blücher arrived from the east, and the French Imperial "
    "Guard was ordered forward. The Allied line held at Hougoumont and La Haye Sainte, and by evening the French "
    "army was in retreat towards Charleroi and the border with France.",
    "The river Danube flows through Vienna and Budapest before reaching the Black Sea. In 1896 the Hungarian "
    "parliament commissioned a new building on the bank of the river in Budapest, designed by Imre Steindl. "
    "Construction lasted until 1904, and the building remains the largest in Hungary, facing the Buda Castle "
    "across the water near the Chain Bridge.",
    "Marie Curie was born in Warsaw in 1867 and moved to Paris to study at the Sorbonne. With Pierre Curie she "
    "discovered polonium, named after Poland, and radium in 1898. She received the Nobel Prize in Physics in "
    "1903 together with Henri Becquerel, and a second Nobel Prize in Chemistry in 1911 for her work in Paris.",
]


def _tiny_config():
    return transformers.Qwen3Config(vocab_size=151936, hidden_size=D, intermediate_size=128,
                                    num_hidden_layers=N_LAYERS, num_attention_heads=4, num_key_value_heads=2,
                                    head_dim=16, max_position_embeddings=1024, tie_word_embeddings=False,
                                    rms_norm_eps=1e-6)


def _save_tiny(path, tok, seed):
    torch.manual_seed(seed)
    m = transformers.Qwen3ForCausalLM(_tiny_config())
    with torch.no_grad():
        m.model.norm.weight.uniform_(0.5, 1.5)
    m.save_pretrained(path)
    tok.save_pretrained(path)
    return m


def _save_lora(base_path, path, seed):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    base = transformers.AutoModelForCausalLM.from_pretrained(base_path, dtype=torch.float32)
    pm = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "up_proj"],
                                         init_lora_weights=False))
    pm.save_pretrained(path)


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    root = tmp_path_factory.mktemp("q06tiny")
    tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    paths = {k: str(root / k) for k in ("target", "av", "ao", "persona", "asher")}
    _save_tiny(paths["target"], tok, 0)
    _save_tiny(paths["av"], tok, 1)
    _save_tiny(os.path.join(paths["asher"], "av"), tok, 5)  # asher577 layout: av/ subfolder + root sidecar
    with open(os.path.join(DATA, "nla_meta_asher577_qwen3_8b.yaml")) as f:
        ameta = yaml.safe_load(f)
    with open(os.path.join(paths["asher"], "nla_meta.yaml"), "w") as f:
        yaml.safe_dump(ameta, f)
    with open(os.path.join(DATA, "nla_meta_qwen3_8b_av.yaml")) as f:
        meta = yaml.safe_load(f)
    meta["d_model"] = D
    meta["extraction"]["injection_scale"] = 8.0
    with open(os.path.join(paths["av"], "nla_meta.yaml"), "w") as f:
        yaml.safe_dump(meta, f)
    _save_lora(paths["target"], paths["ao"], 2)
    _save_lora(paths["target"], paths["persona"], 3)
    import jlens

    g = torch.Generator().manual_seed(4)
    J = {l: torch.eye(D) + 0.3 * torch.randn(D, D, generator=g) for l in range(N_LAYERS)}
    lens_path = str(root / "lens.pt")
    jlens.JacobianLens(J, n_prompts=1, d_model=D).save(lens_path)
    corpus = str(root / "corpus.jsonl")
    import json

    with open(corpus, "w") as f:
        for t in CORPUS:
            f.write(json.dumps({"text": t}) + "\n")
    return {"root": str(root), "tok": tok, "lens": lens_path, "corpus": corpus, **paths}


def tiny_config(tiny, out_dir, **over):
    """A full pipeline config on the tiny models (mirrors configs/main.yaml in structure)."""
    cfg = {
        "out_dir": out_dir, "seed": 0, "device": "cpu", "dtype": "float32",
        "tokenizer_model": "base",
        "models": {"base": {"path": tiny["target"], "adapters": {"ao": tiny["ao"], "persona": tiny["persona"]}},
                   "nla_av": {"path": tiny["asher"], "subfolder": "av"}, "nla_mb_av": {"path": tiny["av"]}},
        "lens": tiny["lens"], "band_layers": [1, 2], "eval_dir": None, "gloss": None,
        "verbalizers": {
            "nla": {"type": "nla", "model": "nla_av", "meta_source": tiny["asher"], "protocol": "resid_add",
                    "hook_layer": 1, "read_layer": 2, "n_samples": 2, "temperature": 1.0,
                    "max_new_tokens": 12, "batch_size": 4, "n_null": 2},
            "nla_mb": {"type": "nla", "model": "nla_mb_av", "protocol": "embed_replace", "read_layer": 2,
                       "n_samples": 1, "temperature": 1.0, "max_new_tokens": 12, "batch_size": 4, "n_null": 1},
            "ao": {"type": "ao", "model": "base", "adapter": "ao", "read_layer": 1, "n_samples": 1,
                   "temperature": 0.0, "max_new_tokens": 8, "batch_size": 4,
                   "questions": ["What is happening?", "Which people or places?"]},
            "patchscope": {"type": "patchscope", "model": "base", "read_layer": 2, "inject_layer": 1,
                           "n_samples": 1, "temperature": 0.0, "max_new_tokens": 8, "batch_size": 4},
        },
        "text_only": {"model": "base", "n_samples": 1, "temperature": 1.0, "max_new_tokens": 12, "batch_size": 4,
                      "n_style_examples": 1},
        "candidates": {"n_random": 5, "n_text_alts": 3, "n_target_alts": 3},
        "slot_conditions": ["self", "null", "text"],
        "max_focal_per_generation": 6, "slot_max_per_verbalizer": 200,
        "arms": {
            "natural": {"targets": [{"name": "base", "model": "base", "adapter": None}],
                        "corpus": {"source": "jsonl", "path": tiny["corpus"]}, "n_passages": 3, "max_tokens": 80,
                        "min_position": 8, "future_window": 8, "n_pre_entity": 2, "n_random": 1,
                        "n_pool_passages": 3},
            "uncertainty": {"targets": [{"name": "base", "model": "base", "adapter": None}],
                            "n_arithmetic": 3, "n_capitals": 3, "n_multihop": 0},
            "finetuned": {"targets": [{"name": "ft", "model": "base", "adapter": "persona"},
                                      {"name": "base", "model": "base", "adapter": None}],
                          "personas_truth": os.path.join(DATA, "personaqa", "personas_shuffled.jsonl"),
                          "personas_prior": os.path.join(DATA, "personaqa", "personas_base.jsonl"),
                          "n_personas": 2, "attributes": ["favorite_food", "country"]},
        },
    }
    for k, v in over.items():
        cfg[k] = v
    return cfg
