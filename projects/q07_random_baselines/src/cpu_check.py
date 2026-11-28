"""CPU integration check on the real Qwen3-0.6B (no GPU; ~10 GB RAM; minutes).

Checks: replay == HF logits; randomisation really changes a *loaded* checkpoint (the
transformers-v5 _init_weights pitfall); a short real-activation PLT run lowers FVU for the
trained arm while a frozen decoder stays bit-identical; a neuron-baseline attribution graph
conserves edge sums, gives scores in [0, 1]; ablation + sufficiency run; fidelity runs.

usage: projects/_infra/cpu_run.sh 16 python projects/q07_random_baselines/src/cpu_check.py
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

from q07.attribution import build_graph, graph_scores  # noqa: E402
from q07.data import TokenFile  # noqa: E402
from q07.faithfulness import circuit_sufficiency, node_ablation  # noqa: E402
from q07.fidelity import fidelity  # noqa: E402
from q07.model import Replay, load_model, randomize_model  # noqa: E402
from q07.replacement import NeuronReplacement, TranscoderReplacement  # noqa: E402
from q07.train import train  # noqa: E402
from q07.transcoder import load_module  # noqa: E402

OUT = "projects/q07_random_baselines/results/cpu_check"
DATA = "projects/q07_random_baselines/data/wt103_train_s256.npy"
VAL = "projects/q07_random_baselines/data/wt103_val_s128.npy"


def main():
    dtype = getattr(torch, sys.argv[1]) if len(sys.argv) > 1 else torch.float32  # bfloat16 fits a 4 GB slot
    os.makedirs(OUT, exist_ok=True)
    rep = {"dtype": str(dtype)}
    t = time.time()
    model = load_model("Qwen/Qwen3-0.6B", dtype=dtype, device="cpu", attn="eager")
    rp = Replay(model)
    val = TokenFile(VAL, order_seed=123)
    ids = val.rows(0, 1)[:, :24]
    with torch.no_grad():
        ref = model(input_ids=ids).logits.float()
        out = rp.run(ids)
    rep["replay_max_abs_diff"] = (out.logits.float() - ref).abs().max().item()
    rep["replay_logit_scale"] = ref.abs().max().item()
    rep["load_s"] = time.time() - t

    # short real-activation training (small width so it fits a CPU slot)
    cfg = {"model": "Qwen/Qwen3-0.6B",
           "module": {"kind": "plt", "layers": [10, 20], "n_features": 1024, "k": 32},
           "train": {"tokens": 512 * 60, "batch": 512, "lr": 1e-3, "warmup_frac": 0.05, "decay_frac": 0.2,
                     "aux_coef": 1 / 32, "k_aux": 64, "dead_tokens": 5000, "cap_tokens": 4096, "seqs_per_fwd": 8,
                     "skip_first": 1, "layer_chunk": 2, "stat_tokens": 4096, "ckpt_minutes": 100, "log_every": 10}}
    t = time.time()
    tdir = os.path.join(OUT, "train")
    summ = train(cfg, [("trained", 0), ("frozen_dec", 0)], tdir, model=model, tokens=TokenFile(DATA), device="cpu")
    rep["train_s"] = time.time() - t
    hist = [json.loads(l) for l in open(os.path.join(tdir, "log.jsonl"))]
    for arm in ("trained_s0", "frozen_dec_s0"):
        h = [r for r in hist if r["arm"] == arm]
        rep[f"{arm}_fvu_first_last"] = (h[0]["fvu_mean"], h[-1]["fvu_mean"])
        rep[f"{arm}_tok_per_s_cpu"] = h[-1]["tok_per_s"]
    m = load_module(os.path.join(tdir, "frozen_dec_s0.pt"))
    init = torch.load(os.path.join(tdir, "frozen_dec_s0_init.pt"))
    rep["frozen_dec_bit_identical"] = bool(torch.equal(m.W_dec.detach().bfloat16(), init["W_dec"]))
    # an uncovered-layer transcoder in a graph: layers other than 10, 20 are all error
    R_plt = TranscoderReplacement(load_module(os.path.join(tdir, "trained_s0.pt")))

    # graph on the real model
    eos = 151643
    gids = torch.cat([torch.tensor([[eos]]), val.rows(5, 1)[:, :15]], 1)
    for name, R in (("neuron_k32", NeuronReplacement(model, 32)), ("plt_l10_l20", R_plt)):
        t = time.time()
        g = build_graph(rp, R, gids, max_feature_rows=64, batch=16)
        s = graph_scores(g)
        cons = ((g.rows.sum(-1) + g.row_bias - g.row_value).abs() / g.row_value.abs().clamp_min(1e-2)).max().item()
        ab = node_ablation(rp, R, gids, g, n_nodes=8, batch=8)
        su = circuit_sufficiency(rp, R, gids, g, sizes=(8, 32))
        rep[f"graph_{name}"] = {**s, "conservation_max_rel_err": cons, "seconds": time.time() - t,
                                "spearman_live": ab["spearman_live"], "spearman_frozen": ab["spearman_frozen"],
                                "suff_all_live": su["live"]["all"]["recovery"], "suff_32_live": su["live"].get("32", {})}
    t = time.time()
    f = fidelity(rp, NeuronReplacement(model, 32), [val.rows(10, 2)[:, :64]], single_layer=False)
    rep["fidelity_neuron_k32"] = {"mean_fvu": f["mean_fvu"], "full_kl": f["full_kl"], "seconds": time.time() - t}
    # randomisation of the loaded checkpoint (last: it destroys the model)
    # randomisation of a loaded checkpoint
    m2 = model
    st = randomize_model(m2, mode="shuffle", seed=0, scope="blocks")
    rep["shuffle_max_frac_unchanged"] = max(v["frac_unchanged"] for v in st.values())
    st = randomize_model(m2, mode="reinit", seed=0, scope="blocks")
    rep["reinit_max_frac_unchanged_nonnorm"] = max(v["frac_unchanged"] for n, v in st.items() if not n.endswith("norm.weight"))

    print(json.dumps(rep, indent=1, default=str))
    json.dump(rep, open(os.path.join(OUT, "cpu_check.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
