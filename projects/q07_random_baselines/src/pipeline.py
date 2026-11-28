"""Q07 pipeline: one entry point for every job (smoke and main share every code path).

  python projects/q07_random_baselines/src/pipeline.py --config <cfg> --step <step> [--arms a,b]

steps
  prepare_data   tokenize WikiText-103 train/validation into .npy rows (CPU)
  train_plt      train PLT arms (all 28 layers)           [--arms subset of cfg.plt.arms]
  train_seeds    PLT arms x extra seeds at probe layers   [--arms]
  train_clt      train CLT arms                           [--arms]
  fit_lens       J-lens on randomised Qwen3               [--arms reinit|shuffle]
  eval_plt       fidelity + graphs + faithfulness for PLT arms, neuron baselines, external PLTs
  eval_seeds     per-layer fidelity for the probe-layer seed runs
  eval_clt       the same for CLT arms
  eval_lens      lens controls on the trained model (+ own-model readouts)
  summarize      tables with bootstrap CIs and paired tests
  all            every step in order (the smoke job)
Each step is resumable (finished units are skipped) and writes <results>/<step>[/...]/DONE.
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
import yaml  # noqa: E402

log = logging.getLogger("q07")


def load_cfg(path):
    with open(path) as f:
        return yaml.safe_load(f)


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def done(path):
    return os.path.exists(os.path.join(path, "DONE"))


def mark(path, info=None):
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "DONE"), "w") as f:
        f.write(json.dumps(info or {}) + "\n")


def _arms(arg, default):
    return [a for a in arg.split(",")] if arg else list(default)


# ----------------------------------------------------------------------------- steps

def step_prepare_data(cfg, args):
    import transformers
    from datasets import load_dataset
    from q07.data import prepare_tokens
    dc = cfg["data"]
    tok = transformers.AutoTokenizer.from_pretrained(cfg["model"])
    os.makedirs(os.path.dirname(dc["train"]), exist_ok=True)
    for split, path, n_tok, seq in (("train", dc["train"], dc["train_tokens"], dc["train_seq_len"]),
                                    ("validation", dc["val"], dc["val_tokens"], dc["val_seq_len"])):
        if os.path.exists(path):
            log.info("%s exists", path)
            continue
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)
        shape = prepare_tokens((r["text"] for r in ds), tok, path, n_tokens=n_tok, seq_len=seq)
        log.info("wrote %s %s", path, shape)


def _train(cfg, args, section, arm_list):
    from q07.train import train
    sc = cfg[section]
    full = {"model": cfg["model"], "dtype": cfg.get("dtype", "bfloat16"),
            "data": {"train": cfg["data"]["train"], "order_seed": cfg["data"].get("order_seed", 0)},
            "module": sc["module"], "train": sc["train"]}
    out = os.path.join(cfg["results"], section, "_".join(f"{a}_s{s}" for a, s in arm_list))
    t = time.time()
    res = train(full, arm_list, out, device=device())
    log.info("%s done in %.0fs", out, time.time() - t)
    return res


def step_train_plt(cfg, args):
    arms = _arms(args.arms, cfg["plt"]["arms"])
    if args.together:
        return _train(cfg, args, "plt", [(a, 0) for a in arms])
    for a in arms:
        _train(cfg, args, "plt", [(a, 0)])


def step_train_seeds(cfg, args):
    arms = _arms(args.arms, cfg["plt_seeds"]["arms"])
    return _train(cfg, args, "plt_seeds", [(a, s) for a in arms for s in cfg["plt_seeds"]["seeds"]])


def step_train_clt(cfg, args):
    arms = _arms(args.arms, cfg["clt"]["arms"])
    if args.together:
        return _train(cfg, args, "clt", [(a, 0) for a in arms])
    for a in arms:
        _train(cfg, args, "clt", [(a, 0)])


def step_fit_lens(cfg, args):
    import transformers
    from q07.lens_controls import fit_random_lens, random_model
    lc = cfg["lens"]
    modes = _arms(args.arms, lc["modes"])
    prompts = json.load(open(lc["prompts"]))
    tok = transformers.AutoTokenizer.from_pretrained(cfg["model"])
    for mode in modes:
        out = os.path.join(cfg["results"], "fit_lens", mode)
        if done(out):
            continue
        model = random_model(cfg["model"], mode, lc["seed"], scope=lc.get("scope", "blocks"), device=device())
        t = time.time()
        fit_random_lens(model, tok, prompts, out, n_prompts=lc["n_prompts"], dim_batch=lc["dim_batch"],
                        compile=lc.get("compile", True) and device() == "cuda")
        mark(out, {"seconds": time.time() - t, "n_prompts": lc["n_prompts"]})
        del model
        torch.cuda.empty_cache()


def _val_batches(cfg, n_rows, batch, offset=0):
    from q07.data import TokenFile
    tf = TokenFile(cfg["data"]["val"], order_seed=123)
    return [tf.rows(offset + i, min(batch, n_rows - i)) for i in range(0, n_rows, batch)], tf


def _graph_prompts(cfg, tok):
    ec = cfg["eval"]
    _, tf = _val_batches(cfg, 1, 1)
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    prompts = []
    rows = tf.rows(ec["n_val_rows"], ec["graph_val_prompts"])  # disjoint from the fidelity rows
    for r in rows:
        prompts.append(("val", torch.cat([torch.tensor([eos]), r[: ec["graph_T"] - 1]])[None]))
    ev_dir = os.path.join("external", "jacobian-lens", "data", "evaluations")
    for es in ec.get("graph_eval_sets", []):
        items = json.load(open(os.path.join(ev_dir, f"lens-eval-{es}.json")))["items"][: ec["graph_eval_prompts"]]
        for it in items:
            ids = tok(it["prompt"], add_special_tokens=False).input_ids[-(ec["graph_T"] - 1):]
            prompts.append((es, torch.tensor([[eos] + ids])))
    return prompts


def _replacements(cfg, section, model, dev):
    """name -> loader() for every arm to evaluate in this section."""
    from q07.replacement import ExternalPLTReplacement, NeuronReplacement, TranscoderReplacement
    from q07.transcoder import load_module
    ec = cfg["eval"]
    train_section = {"eval_plt": "plt", "eval_clt": "clt", "eval_seeds": "plt_seeds"}[section]
    out = {}
    for p in sorted(glob.glob(os.path.join(cfg["results"], train_section, "*", "*.pt"))):
        base = os.path.basename(p)
        if base in ("ckpt.pt",) or base.endswith("_init.pt"):
            continue
        name = base[:-3]
        out[name] = (lambda p=p, name=name: TranscoderReplacement(load_module(p).to(dev).float(), name=name))
    if section == "eval_plt":
        for k in ec["neuron_k"]:
            out[f"neuron_k{k}"] = (lambda k=k: NeuronReplacement(model, k))
        for name, spec in (ec.get("external") or {}).items():
            path, mode = spec["path"], spec.get("input_mode", "auto")
            if path and os.path.isdir(path):
                out[name] = (lambda path=path, name=name, mode=mode:
                             ExternalPLTReplacement(path, device=dev, name=name, model=model, input_mode=mode))
            else:
                log.warning("external replacement %s not found at %s; skipping", name, path)
    return out


def step_eval(cfg, args, section):
    import transformers
    from q07.attribution import build_graph, graph_scores
    from q07.faithfulness import circuit_sufficiency, node_ablation
    from q07.fidelity import fidelity, mean_mlp_out
    from q07.model import Replay, load_model
    ec = cfg["eval"]
    dev = device()
    out_dir = os.path.join(cfg["results"], section)
    os.makedirs(out_dir, exist_ok=True)
    model = load_model(cfg["model"], dtype=getattr(torch, ec.get("dtype", "float32")), device=dev, attn="eager")
    tok = transformers.AutoTokenizer.from_pretrained(cfg["model"])
    replay = Replay(model)
    batches, _ = _val_batches(cfg, ec["n_val_rows"], ec["val_batch"])
    batches = [b.to(dev) for b in batches]
    mo_path = os.path.join(out_dir, "mean_out.pt")
    if os.path.exists(mo_path):
        mean_out = torch.load(mo_path)
    else:
        mean_out = mean_mlp_out(replay, batches, list(range(replay.n_layers)))
        torch.save(mean_out, mo_path)
    prompts = _graph_prompts(cfg, tok) if section != "eval_seeds" else []
    reps = _replacements(cfg, section, model, dev)
    names = _arms(args.arms, reps.keys())
    for name in names:
        path = os.path.join(out_dir, f"{name}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        R = reps[name]()
        res = {"name": name}
        if getattr(R, "input_mode", None) == "auto":
            from q07.replacement import choose_input_mode
            o = replay.run(batches[0], final="none")
            res["input_mode_fvu"] = choose_input_mode(R, o.mlp_in, o.mlp_out)
            log.info("%s input mode %s (%s)", name, R.input_mode, res["input_mode_fvu"])
            del o
        res["fidelity"] = fidelity(replay, R, batches, mean_out=mean_out,
                                   single_layer=ec.get("single_layer", True))
        log.info("%s fidelity: mean_fvu=%.3f full_kl=%.3f (%.0fs)", name, res["fidelity"]["mean_fvu"],
                 res["fidelity"]["full_kl"], time.time() - t0)
        full_cover = set(R.layers) == set(range(replay.n_layers))
        if prompts and full_cover:
            res["graphs"] = []
            for kind, ids in prompts:
                g = build_graph(replay, R, ids.to(dev), max_feature_rows=ec["max_feature_rows"],
                                batch=ec["graph_batch"])
                r = {"kind": kind, "T": ids.shape[1], **graph_scores(g)}
                r["ablation"] = node_ablation(replay, R, ids, g, n_nodes=ec["ablation_nodes"], batch=ec["graph_batch"])
                r["sufficiency"] = circuit_sufficiency(replay, R, ids, g, sizes=ec["sufficiency_sizes"])
                r["conservation_max_rel_err"] = float(
                    ((g.rows.sum(-1) + g.row_bias - g.row_value).abs()
                     / g.row_value.abs().clamp_min(1e-3)).max())
                res["graphs"].append(r)
                del g
            gs = res["graphs"]
            log.info("%s graphs: replacement=%.3f completeness=%.3f spearman_live=%.3f (%.0fs)", name,
                     sum(r["replacement_score"] for r in gs) / len(gs), sum(r["completeness"] for r in gs) / len(gs),
                     sum(r["ablation"].get("spearman_live", 0) for r in gs) / len(gs), time.time() - t0)
        res["seconds"] = time.time() - t0
        with open(path + ".tmp", "w") as f:
            json.dump(res, f)
        os.replace(path + ".tmp", path)
        del R
        torch.cuda.empty_cache()
    mark(out_dir, {"arms": names})


def step_eval_lens(cfg, args):
    import jlens
    import transformers
    from jlens.lens import JacobianLens
    from q07.lens_controls import eval_pass_at_k, perturb_faithfulness, random_model, readout_metrics, rotated_lens
    lc, ec = cfg["lens"], cfg["eval"]
    out_dir = os.path.join(cfg["results"], "eval_lens")
    os.makedirs(out_dir, exist_ok=True)
    dev = device()
    tok = transformers.AutoTokenizer.from_pretrained(cfg["model"])
    Js = {"trained": JacobianLens.load(lc["trained_lens"]).jacobians, "identity": None}
    for mode in lc["modes"]:
        p = os.path.join(cfg["results"], "fit_lens", mode, "lens.pt")
        if os.path.exists(p):
            Js[mode] = JacobianLens.load(p).jacobians
        else:
            log.warning("lens %s missing", p)
    Js["rotated"] = rotated_lens(Js["trained"], seed=lc["seed"])
    layers = sorted(Js["trained"])
    _, tf = _val_batches(cfg, 1, 1)
    rows = [tf.rows(1000 + i, 1)[0] for i in range(lc["eval_rows"])]
    res_path = os.path.join(out_dir, "trained_model.json")
    if not os.path.exists(res_path):
        hf = random_model(cfg["model"], "none", 0, device=dev)
        lm = jlens.from_hf(hf, tok)
        res = {"readout": readout_metrics(lm, Js, layers, rows),
               "evals": eval_pass_at_k(lm, tok, Js, layers, gloss=lc.get("gloss")),
               "perturb": perturb_faithfulness(hf, Js, lc["perturb_layers"], rows[: lc["perturb_rows"]],
                                               n_dirs=lc["perturb_dirs"])}
        json.dump(res, open(res_path, "w"))
        del hf, lm
    for mode in lc["modes"]:
        p = os.path.join(out_dir, f"own_{mode}.json")
        if os.path.exists(p) or mode not in Js:
            continue
        hf = random_model(cfg["model"], mode, lc["seed"], scope=lc.get("scope", "blocks"), device=dev)
        lm = jlens.from_hf(hf, tok)
        r = {"readout": readout_metrics(lm, {mode: Js[mode], "identity": None, "trained": Js["trained"]}, layers, rows)}
        json.dump(r, open(p, "w"))
        del hf, lm
        torch.cuda.empty_cache()
    mark(out_dir)


def step_summarize(cfg, args):
    from summarize import summarize
    summarize(cfg["results"])


STEPS = ["prepare_data", "train_plt", "train_seeds", "train_clt", "fit_lens", "eval_plt", "eval_seeds",
         "eval_clt", "eval_lens", "summarize"]


def run_step(cfg, args, step):
    t = time.time()
    if step in ("eval_plt", "eval_clt", "eval_seeds"):
        step_eval(cfg, args, step)
    else:
        globals()[f"step_{step}"](cfg, args)
    log.info("step %s finished in %.0fs", step, time.time() - t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--step", required=True, choices=STEPS + ["all"])
    ap.add_argument("--arms", default=None)
    ap.add_argument("--together", action="store_true", help="train listed arms in one process (shared stream)")
    ap.add_argument("--done_marker", default=None, help="write this file on success")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    os.makedirs(cfg["results"], exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(os.path.join(cfg["results"], f"{args.step}.log"))])
    if args.step == "all":
        for s in STEPS:
            run_step(cfg, args, s)
    else:
        run_step(cfg, args, args.step)
    if args.done_marker:
        os.makedirs(os.path.dirname(args.done_marker), exist_ok=True)
        open(args.done_marker, "w").close()


if __name__ == "__main__":
    main()
