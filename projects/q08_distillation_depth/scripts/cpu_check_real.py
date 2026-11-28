"""CPU check of the analysis code at real sizes: Qwen3-0.6B-Base -> Qwen3-0.6B, with
teacher W_eff and lens from Qwen3-4B (read from safetensors; the 4B model itself is
never loaded). Stand-in: no Base lens exists yet, so the Qwen3-0.6B n=100 lens is
used for both sides of the lens-geometry call (this is a shape/sanity check of
that call, not a result). Weight deltas, grafting and fixed-frame residual
measures are real results for the release pair.

usage: python projects/q08_distillation_depth/scripts/cpu_check_real.py --out <json>
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import jlens  # noqa: E402
import transformers  # noqa: E402

from q08 import data as D  # noqa: E402
from q08 import geometry as G  # noqa: E402
from q08 import graft as GR  # noqa: E402
from q08 import measures as M  # noqa: E402
from q08.rollout import TokenBridge, generate, pack  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
a = p.parse_args()
t0 = time.time()
tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
cm, gb = G.repo_scripts()
S = cm.token_set(tok, 2000)
P = gb.random_token_set(tok, 7000, seed=1, exclude=set(S))
print(f"token sets {len(S)} {len(P)} ({time.time() - t0:.0f}s)", flush=True)
load = lambda h: transformers.AutoModelForCausalLM.from_pretrained(h, dtype=torch.bfloat16, device_map="cpu").eval()  # noqa: E731
base, donor = load("Qwen/Qwen3-0.6B-Base"), load("Qwen/Qwen3-0.6B")
res = {"weights": M.weight_deltas(donor, base, S)}
print("weights attn", " ".join(f"{x:.3f}" for x in res["weights"]["attn"]), flush=True)
print("weights mlp ", " ".join(f"{x:.3f}" for x in res["weights"]["mlp"]), "embed", round(res["weights"]["embed"], 4), flush=True)

# lens geometry at real sizes (stand-in lens on both sides; teacher = 4B W_eff + Neuronpedia lens)
lens06 = jlens.JacobianLens.load("lenses/ours/qwen3-0.6b/lens_n100.pt")
lensT = jlens.JacobianLens.load("lenses/neuronpedia/qwen3-4b/jlens/Salesforce-wikitext/Qwen3-4B_jacobian_lens.pt")
WT, nT = cm.read_w_eff("Qwen/Qwen3-4B")
Wb, Wd = G.w_eff_of(base), G.w_eff_of(donor)
St, Pt = torch.tensor(S), torch.tensor(P)
t1 = time.time()
geo = M.lens_geometry(WS_sub=Wd[St], lens_sub=lens06, WS_base=Wb[St], lens_base=lens06, WS_teacher=WT[St], lens_teacher=lensT,
                      n_layers=28, n_teacher_layers=nT, B=5,
                      proc_W={"sub": Wd[Pt], "base": Wb[Pt], "teacher": WT[Pt]},
                      proc_fit=torch.arange(6000), proc_test=torch.arange(6000, 7000))
res["lens_standin"] = geo
print(f"lens geometry ({time.time() - t1:.0f}s): cka_base[::6]", [round(x, 3) for x in geo["cka_base"][::6]],
      "proc_teacher_r2[::6]", [round(x, 3) for x in geo["proc_teacher_r2"][::6]],
      "proc_base_r2 / identity [::6]", [(round(x, 3), round(y, 3)) for x, y in zip(geo["proc_base_r2"][::6], geo["proc_base_r2_identity"][::6])],
      flush=True)
del WT

# plain-format generation from the released model, then eval texts = 4 GSM8K test items + its answers
items = D.load_items("gsm8k", "test")[:4]
sp = [tok(D.student_prompt(it), add_special_tokens=False).input_ids for it in items]
eot = tok.convert_tokens_to_ids("<|endoftext|>")
resp = generate(donor, sp, max_new_tokens=48, temperature=0, eos_ids=[eot], pad_id=tok.pad_token_id)
print("donor sample:", repr(tok.decode(resp[0]))[:200], flush=True)
packs = [pack(sp[:2], resp[:2], tok.pad_token_id), pack(sp[2:], resp[2:], tok.pad_token_id)]
hb, hd = M.response_residuals(base, packs, "cpu"), M.response_residuals(donor, packs, "cpu")
res["act"] = M.per_layer_activation_measures(hd, hb, lens_base=lens06, W_base=Wb)
print("act cka_base[::3]", [round(x, 3) for x in res["act"]["cka_base"][::3]],
      "ff_overlap[::3]", [round(x, 3) for x in res["act"]["ff_overlap_base"][::3]], flush=True)

# grafting on the real pair (subset of specs)
t2 = time.time()
g = GR.Grafter(base, donor)
names = ["base", "donor", "head", "embed", "embed+head"] + [f"suffix_{k}" for k in (3, 7, 14, 21)] + \
        [f"prefix_{k}" for k in (7, 14, 21)] + [f"revert_{i}" for i in (0, 7, 14, 21, 27)]
specs = GR.standard_specs(28)
prof = GR.graft_profile(g, packs, {n: specs[n] for n in names}, device="cpu", n_boot=200)
res["graft"] = prof
print(f"graft ({time.time() - t2:.0f}s):", {n: round(v["recovery"], 3) for n, v in prof.items()}, flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
with open(a.out, "w") as f:
    json.dump(res, f)
print(f"done in {time.time() - t0:.0f}s")
