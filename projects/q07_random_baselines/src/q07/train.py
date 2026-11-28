"""Transcoder trainer: several arms trained side by side from one shared activation stream.

Resumable: a run checkpoint (all arms' weights, Adam states, dead-feature counters, step and
data position) is written atomically every ``ckpt_minutes`` and at the end. Rerunning the
same command resumes; a finished run (DONE present) is skipped.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time

import torch

from q07.data import ActivationBuffer, TokenFile
from q07.transcoder import build_module, layer_stats, make_arm

log = logging.getLogger("q07.train")


def _atomic_save(obj, path):
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def lr_at(step, total, base, warmup_frac, decay_frac):
    w = max(1, int(total * warmup_frac))
    if step < w:
        return base * (step + 1) / w
    d0 = int(total * (1 - decay_frac))
    if step >= d0:
        return base * max(0.0, (total - step) / max(1, total - d0))
    return base


def arm_key(arm):
    return f"{arm.name}_s{arm.seed}"


def resolve_layers(spec, n_layers):
    if spec == "all":
        return list(range(n_layers))
    return [int(l) for l in spec]


def neuron_weights(model, layers):
    out = {}
    for l in layers:
        mlp = model.model.layers[l].mlp
        out[l] = (mlp.gate_proj.weight.detach().cpu(), mlp.up_proj.weight.detach().cpu(),
                  mlp.down_proj.weight.detach().cpu())  # native dtype; neuron_dirs upcasts per layer
    return out


@torch.no_grad()
def drift_report(mod, init_state, neurons=None, thresh=0.6):
    """Median cosine of each feature's encoder / decoder to its init, per layer; and, for PLTs
    with neuron weights, the fraction of 'neuron features' (enc and dec both >= thresh cosine
    with the same signed neuron; 2610.24521's definition)."""
    rep = {}
    for i, l in enumerate(mod.layers):
        r = {}
        e, e0 = mod.W_enc[i].float().T, init_state["W_enc"][i].float().T.to(mod.W_enc.device)
        r["enc_cos_init_median"] = torch.nn.functional.cosine_similarity(e, e0, -1).median().item()
        if mod.kind == "plt":
            dd, d0 = mod.W_dec[i].float(), init_state["W_dec"][i].float().to(mod.W_dec.device)
        else:
            dd, d0 = mod.W_dec[i].float().flatten(1), init_state[f"W_dec.{i}"].float().flatten(1).to(e.device)
        r["dec_cos_init_median"] = torch.nn.functional.cosine_similarity(dd, d0, -1).median().item()
        if neurons is not None and mod.kind == "plt":
            from q07.transcoder import neuron_dirs
            ne, nd = neuron_dirs(*neurons[l], 10 ** 9)
            ne, nd = ne.to(e.device), nd.to(e.device)
            en = e / e.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            dn = dd / dd.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            ce = en @ ne.T
            cd = dn @ nd.T
            both = ((ce >= thresh) & (cd >= thresh)).any(-1)
            r["neuron_feature_frac"] = both.float().mean().item()
        rep[l] = r
    return rep


def train(cfg: dict, arms: list[tuple[str, int]], out_dir: str, *, model=None, tokens=None,
          device=None, max_steps_this_run=None, keep_ckpt=False):
    """Train ``arms`` [(arm_name, seed), ...] with config ``cfg`` (the ``module``/``train``
    sections plus ``model``/``data``). Returns {arm_key: summary}."""
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(os.path.join(out_dir, "DONE")):
        log.info("%s already done", out_dir)
        return json.load(open(os.path.join(out_dir, "summary.json")))
    mc, tc = cfg["module"], cfg["train"]
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if model is None:
        from q07.model import load_model
        model = load_model(cfg["model"], dtype=getattr(torch, cfg.get("dtype", "bfloat16")), device=str(device))
    if tokens is None:
        tokens = TokenFile(cfg["data"]["train"], order_seed=cfg["data"].get("order_seed", 0))
    n_layers, d = model.config.num_hidden_layers, model.config.hidden_size
    layers = resolve_layers(mc["layers"], n_layers)
    amp = device.type == "cuda"
    batch = tc["batch"]
    total_steps = max(1, tc["tokens"] // batch)

    ckpt_path = os.path.join(out_dir, "ckpt.pt")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False) if os.path.exists(ckpt_path) else None
    seq_pos = ck["seq_pos"] if ck else 0
    buf = ActivationBuffer(model, layers, tokens, cap_tokens=tc["cap_tokens"], seqs_per_fwd=tc["seqs_per_fwd"],
                           skip_first=tc.get("skip_first", 1), device=device,
                           dtype=torch.bfloat16 if amp else torch.float32, seed=tc.get("buffer_seed", 0),
                           seq_pos=seq_pos)

    neurons = neuron_weights(model, layers) if mc["kind"] == "plt" else None
    specs = [make_arm(name, seed) for name, seed in arms]
    mods, opts, dead, var, init_states = {}, {}, {}, {}, {}
    if ck is None:
        x0, y0 = buf.peek_all()
        n_stat = min(x0.shape[1], tc.get("stat_tokens", 65536))
        stats = {l: layer_stats(x0[i, :n_stat], y0[i, :n_stat]) for i, l in enumerate(layers)}
        out_var = torch.tensor([float(torch.trace(stats[l].out_cov)) for l in layers])
    for spec in specs:
        key = arm_key(spec)
        mod = build_module(mc["kind"], layers, d, d, mc["n_features"], mc["k"], spec)
        if ck is None:
            mod.initialize(stats, neurons)
            var[key] = out_var.clone()
            dead[key] = torch.zeros(len(layers), mc["n_features"], dtype=torch.long)
        else:
            mod.load_state_dict(ck["arms"][key]["state"])
            var[key] = ck["arms"][key]["var"]
            dead[key] = ck["arms"][key]["dead"]
        mod.to(device)
        params = [p for p in mod.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=tc["lr"], betas=(0.9, 0.999), eps=1e-8)
        if ck is not None:
            opt.load_state_dict(ck["arms"][key]["opt"])
        mods[key], opts[key] = mod, opt
        dead[key] = dead[key].to(device)
        var[key] = var[key].to(device)
        init_path = os.path.join(out_dir, f"{key}_init.pt")
        if ck is None:
            frozen_or_init = {n: p.detach().to(torch.bfloat16).cpu() for n, p in mod.named_parameters()
                              if n.startswith("W_")}
            _atomic_save(frozen_or_init, init_path)
        init_states[key] = torch.load(init_path, map_location="cpu")

    step = ck["step"] if ck else 0
    hist = ck["hist"] if ck else {k: [] for k in mods}
    del ck
    chunk = tc.get("layer_chunk", len(layers)) if mc["kind"] == "plt" else len(layers)
    chunks = [slice(i, min(i + chunk, len(layers))) for i in range(0, len(layers), chunk)]
    log_every, ckpt_s = tc.get("log_every", 100), tc.get("ckpt_minutes", 20) * 60
    t_last_ckpt = time.time()
    t0, tok0 = time.time(), step * batch
    k_aux, aux_coef, dead_tokens = tc.get("k_aux", 256), tc.get("aux_coef", 1 / 32), tc.get("dead_tokens", 1_000_000)
    logf = open(os.path.join(out_dir, "log.jsonl"), "a")

    def checkpoint():
        _atomic_save({"step": step, "seq_pos": buf.seq_pos - (buf.x.shape[1] - buf.ptr) // max(1, buf.tokens_per_row),
                      "hist": hist,
                      "arms": {k: {"state": m.state_dict(), "opt": opts[k].state_dict(), "dead": dead[k].cpu(),
                                   "var": var[k].cpu()} for k, m in mods.items()}}, ckpt_path)

    steps_run = 0
    while step < total_steps:
        x, y = buf.next(batch)
        lr = lr_at(step, total_steps, tc["lr"], tc.get("warmup_frac", 0.02), tc.get("decay_frac", 0.2))
        for key, mod in mods.items():
            opt = opts[key]
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            fvu_all, aux_all = [], []
            for sl in chunks:
                xb = x[sl] if amp else x[sl].float()
                ys = (y[sl].float() / mod.out_scale[sl, None, None])
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    yhat, acts, pre = mod.forward_scaled(xb, sl)
                yhat = yhat.float()
                fvu = (yhat - ys).pow(2).sum(-1).mean(1) / var[key][sl]
                loss = fvu.sum() / len(layers)
                fired = (acts > 0).any(1)
                dk = dead[key][sl]
                dk += batch
                dk[fired] = 0
                is_dead = dk > dead_tokens
                if aux_coef > 0 and bool(is_dead.any()):
                    e = (ys - yhat).detach()
                    kk = min(k_aux, mod.F)
                    pd = pre.float().masked_fill(~is_dead[:, None, :], float("-inf"))
                    vals, idx = pd.topk(kk, dim=-1)
                    aux_acts = torch.zeros_like(pd).scatter_(-1, idx, vals.clamp_min(0).nan_to_num(0.0))
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                        ehat = mod.aux_recon(aux_acts, sl)
                    aux = (ehat.float() - e).pow(2).sum(-1).mean(1) / e.pow(2).sum(-1).mean(1).clamp_min(1e-8)
                    has = is_dead.any(-1)
                    loss = loss + aux_coef * (aux * has).sum() / len(layers)
                    aux_all.append((aux * has).detach())
                loss.backward()
                fvu_all.append(fvu.detach())
            if tc.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_([p for p in mod.parameters() if p.requires_grad], tc["grad_clip"])
            opt.step()
            mod.post_step()
            if step % log_every == 0 or step == total_steps - 1:
                fv = torch.cat(fvu_all)
                rec = {"step": step, "tokens": (step + 1) * batch, "lr": lr, "fvu_mean": fv.mean().item(),
                       "fvu": [round(v, 5) for v in fv.tolist()],
                       "dead_frac": (dead[key] > dead_tokens).float().mean().item(),
                       "aux": torch.cat(aux_all).mean().item() if aux_all else 0.0}
                hist[key].append(rec)
                el = time.time() - t0
                tps = ((step + 1) * batch - tok0) / max(el, 1e-6)
                rec_out = dict(rec, arm=key, tok_per_s=tps, eta_h=(total_steps - step) * batch / max(tps, 1e-6) / 3600)
                rec_out.pop("fvu")
                logf.write(json.dumps(dict(rec, arm=key, tok_per_s=tps)) + "\n")
                logf.flush()
                log.info("%s", json.dumps(rec_out))
        step += 1
        steps_run += 1
        if time.time() - t_last_ckpt > ckpt_s:
            checkpoint()
            t_last_ckpt = time.time()
        if max_steps_this_run is not None and steps_run >= max_steps_this_run and step < total_steps:
            checkpoint()
            logf.close()
            return None
    checkpoint()
    summaries = {}
    for key, mod in mods.items():
        summ = {"config": mod.config(), "steps": step, "tokens": step * batch, "final": hist[key][-1] if hist[key] else None,
                "wall_s": time.time() - t0}
        try:
            summ["drift"] = drift_report(mod, init_states[key], neurons)
        except Exception as exc:  # diagnostics must not kill a finished run
            summ["drift_error"] = repr(exc)
        _atomic_save({"config": mod.config(), "state": mod.state_dict(), "summary": summ},
                     os.path.join(out_dir, f"{key}.pt"))
        summaries[key] = summ
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summaries, f, indent=1)
    logf.close()
    open(os.path.join(out_dir, "DONE"), "w").close()
    if not keep_ckpt and os.path.exists(ckpt_path):
        os.remove(ckpt_path)  # weights + Adam states of every arm: several GB per arm at 0.6B
    return summaries
