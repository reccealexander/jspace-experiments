"""Per-model measurements (all relative to a base model and, optionally, a teacher).

Every function takes loaded models and returns JSON-ready dicts with per-layer
lists. ``run.py`` decides which models to compare.

Lens frames (when a lens must be refit, see PLAN.md "Lenses"):

* **fixed frame**: read the subject's residuals through the *base* model's lens
  and ``W_eff``. No refit is needed, so it is available at every checkpoint. It
  is the J-lens analogue of the Fixed-SAE track (2609.15064) and of the
  crosscoder swap readout (2609.35210): a frozen dictionary decodes the new
  model's activations.
* **own frame**: the subject's own refitted lens and ``W_eff``. It is needed for
  J-lens *geometry*. With a frozen lens, ``U_l = W_eff[S] J_l`` changes only
  through ``W_eff``, the same change at every layer, so it carries no depth
  information.
"""

from __future__ import annotations

import torch

from q08 import data as D
from q08 import geometry as G
from q08 import losses as L
from q08.rollout import Packed, causal_lm, generate, pack, response_logits

TOPK = 10


# ---- output level ------------------------------------------------------------------------------

@torch.no_grad()
def kl_metrics_on(subject, base, teacher, packs_s, packs_t, bridge, device):
    """Mean per-token metrics on given responses. ``packs_s`` are student-format and
    ``packs_t`` teacher-format packs of the same responses."""
    acc = {"kl_to_base": 0.0, "rkl_teacher": 0.0, "fkl_teacher": 0.0, "entropy": 0.0, "nll": 0.0,
           "base_entropy": 0.0}
    n = 0
    for ps, pt in zip(packs_s, packs_t):
        ps = ps.to(device)
        ls = response_logits(subject, ps).float()
        lb = response_logits(base, ps).float()
        m = ps.mask
        acc["kl_to_base"] += L.masked_sum(L.kl_per_token(ls, lb, "reverse"), m).item()  # KL(subject || base)
        acc["entropy"] += L.masked_sum(L.entropy_per_token(ls), m).item()
        acc["base_entropy"] += L.masked_sum(L.entropy_per_token(lb), m).item()
        acc["nll"] -= L.masked_sum(L.token_logprobs(ls, ps.targets), m).item()
        if teacher is not None:
            lt = bridge.teacher_logits_to_student(response_logits(teacher, pt.to(device))).float()
            acc["rkl_teacher"] += L.masked_sum(L.kl_per_token(ls, lt, "reverse"), m).item()
            acc["fkl_teacher"] += L.masked_sum(L.kl_per_token(ls, lt, "forward"), m).item()
        n += m.sum().item()
    return {k: v / max(1, n) for k, v in acc.items()} | {"n_tokens": n}


def make_packs(sp, tp, responses, bridge, pad_id, batch):
    ps = [pack(sp[i:i + batch], responses[i:i + batch], pad_id) for i in range(0, len(sp), batch)]
    pt = [pack(tp[i:i + batch], [bridge.response_for_teacher(r) for r in responses[i:i + batch]], pad_id)
          for i in range(0, len(tp), batch)]
    return ps, pt


@torch.no_grad()
def output_metrics(subject, base, teacher, tok, items, teacher_eval, *, bridge, max_new_tokens, batch, device, seed=0,
                   gen_batch=None):
    """On-policy metrics (subject's own T=1 samples on ``items``) and teacher-text
    metrics (``teacher_eval``: id -> teacher response ids, for the same items)."""
    pad = tok.pad_token_id
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    sp = [tok(D.student_prompt(it), add_special_tokens=False).input_ids for it in items]
    tp = [tok(D.teacher_prompt(it, tok), add_special_tokens=False).input_ids for it in items]
    torch.manual_seed(seed)
    resp = generate(subject, sp, max_new_tokens=max_new_tokens, temperature=1.0, eos_ids=[eos], pad_id=pad,
                    batch_size=gen_batch or batch)
    ps, pt = make_packs(sp, tp, resp, bridge, pad, batch)
    on = kl_metrics_on(subject, base, teacher, ps, pt, bridge, device)
    on.update(resp_len=sum(map(len, resp)) / len(resp), eos_rate=sum(bool(r) and r[-1] == eos for r in resp) / len(resp))
    out = {"on_policy": on}
    if teacher_eval:
        keep = [i for i, it in enumerate(items) if it.id in teacher_eval]
        tr = [teacher_eval[items[i].id] for i in keep]
        ps, pt = make_packs([sp[i] for i in keep], [tp[i] for i in keep], tr, bridge, pad, batch)
        out["teacher_text"] = kl_metrics_on(subject, base, teacher, ps, pt, bridge, device)
    return out


@torch.no_grad()
def gsm8k_accuracy(model, tok, items, *, max_new_tokens, batch):
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    sp = [tok(D.student_prompt(it), add_special_tokens=False).input_ids for it in items]
    resp = generate(model, sp, max_new_tokens=max_new_tokens, temperature=0, eos_ids=[eos], pad_id=tok.pad_token_id,
                    batch_size=batch)
    texts = [tok.decode(r, skip_special_tokens=True) for r in resp]
    return {"acc": sum(D.reward(it, t) for it, t in zip(items, texts)) / max(1, len(items)), "n": len(items)}


# ---- weights -----------------------------------------------------------------------------------

@torch.no_grad()
def weight_deltas(subject, base, word_token_ids=None):
    """Relative Frobenius change ``||W_s - W_b|| / ||W_b||`` per decoder layer, for
    attention (q,k,v,o + q/k norms), MLP (gate, up, down) and the two block norms;
    also for the embedding (word-token rows only, if given: added/special rows are
    untrained in Base and would dominate) and the final norm."""
    s, b = causal_lm(subject), causal_lm(base)
    n_layers = b.config.num_hidden_layers
    groups = {"attn": [[0.0, 0.0] for _ in range(n_layers)], "mlp": [[0.0, 0.0] for _ in range(n_layers)],
              "norms": [[0.0, 0.0] for _ in range(n_layers)]}
    for name, pb in b.named_parameters():
        if ".layers." not in name:
            continue
        i = int(name.split(".layers.")[1].split(".")[0])
        g = "attn" if ".self_attn." in name else "mlp" if ".mlp." in name else "norms"
        ps = s.get_parameter(name)
        groups[g][i][0] += (ps.float() - pb.float()).pow(2).sum().item()
        groups[g][i][1] += pb.float().pow(2).sum().item()
    out = {g: [(a / c) ** 0.5 if c > 0 else 0.0 for a, c in v] for g, v in groups.items()}
    Eb, Es = b.model.embed_tokens.weight, s.model.embed_tokens.weight
    rows = torch.as_tensor(word_token_ids, device=Eb.device) if word_token_ids is not None else slice(None)
    out["embed"] = ((Es[rows].float() - Eb[rows].float()).norm() / Eb[rows].float().norm()).item()
    out["final_norm"] = ((s.model.norm.weight.float() - b.model.norm.weight.float()).norm() / b.model.norm.weight.float().norm()).item()
    if b.lm_head.weight.data_ptr() != b.model.embed_tokens.weight.data_ptr():
        Hb, Hs = b.lm_head.weight, s.lm_head.weight
        out["unembed"] = ((Hs[rows].float() - Hb[rows].float()).norm() / Hb[rows].float().norm()).item()
    return out


# ---- residuals and readouts --------------------------------------------------------------------

@torch.no_grad()
def response_residuals(model, packs: list[Packed], device, max_positions=4096):
    """Block outputs at every layer, at the response-predicting positions, fp32 on
    the CPU: ``{layer: [N, d]}``. The positions follow pack order, so two models'
    residuals on student- and teacher-format packs of the same responses line up
    row for row. The first ``max_positions`` are kept."""
    from jlens.hooks import ActivationRecorder

    lm = causal_lm(model)
    layers = list(range(lm.config.num_hidden_layers))
    out = {l: [] for l in layers}
    kept = 0
    for p in packs:
        p = p.to(device)
        with ActivationRecorder(lm.model.layers, at=layers) as rec:
            lm.model(input_ids=p.input_ids, attention_mask=p.attention_mask, use_cache=False)
        for l in layers:
            h = rec.activations[l]
            h = h.gather(1, p.resp_idx[..., None].expand(-1, -1, h.shape[-1]))[p.mask]
            out[l].append(h.float().cpu())
        kept += int(p.mask.sum())
        if kept >= max_positions:
            break
    return {l: torch.cat(v)[:max_positions] for l, v in out.items()}


@torch.no_grad()
def readout_topk(h: torch.Tensor, J: torch.Tensor | None, W_eff: torch.Tensor, k=TOPK, chunk=1024):
    """Top-k tokens of the J-lens readout ``W_U(g * x / rms(x))`` with ``x = J h``.
    The ranking equals that of ``W_eff @ x`` (rms is a positive scalar per
    position); ``J=None`` gives the logit lens. Returns ``[N, k]`` int ids."""
    dev = W_eff.device
    Jd = J.to(dev).float() if J is not None else None
    out = []
    for s in range(0, h.shape[0], chunk):
        x = h[s:s + chunk].to(dev).float()
        if Jd is not None:
            x = x @ Jd.T
        out.append((x @ W_eff.T).topk(k, dim=-1).indices.int().cpu())
    return torch.cat(out)


def overlap(a, b):
    """Mean top-k overlap fraction between two ``[N, k]`` id tensors."""
    return (a[:, :, None] == b[:, None, :]).any(-1).float().mean().item()


@torch.no_grad()
def per_layer_activation_measures(h_sub, h_base, *, lens_base, W_base, lens_sub=None, W_sub=None, h_teacher=None,
                                  teacher_topk=None, n_teacher_layers=None, base_topk_cache=None):
    """Depth profiles from residuals on the same responses:

    * ``cka_base``: standardised CKA of subject and base residuals at layer l.
    * ``rel_change``: ``||h_s - h_b|| / ||h_b||`` (mean over positions).
    * ``ff_overlap_base``: fixed-frame readout overlap between subject and base
      (both read through the base lens and base ``W_eff``).
    * ``own_overlap_base``: subject read through its own lens vs base through its own.
    * ``cka_teacher``, ``teacher_overlap``: vs the teacher at matched depth (residual
      CKA; top-10 overlap with the teacher's own J-lens readout), in the own frame if
      the subject lens is given, else the fixed frame.
    """
    layers = sorted(h_sub)
    n = len(layers)
    out = {k: [] for k in ("cka_base", "rel_change", "ff_overlap_base", "own_overlap_base", "cka_teacher",
                           "teacher_overlap", "teacher_overlap_ff")}
    cache = base_topk_cache if base_topk_cache is not None else {}
    for l in layers:
        hs, hb = h_sub[l], h_base[l]
        out["cka_base"].append(G.standardized_cka(hs, hb))
        out["rel_change"].append(((hs - hb).norm(dim=-1) / hb.norm(dim=-1).clamp_min(1e-6)).mean().item())
        Jb = lens_base.jacobians.get(l) if l < n - 1 else None  # last block: J = I (logit lens of the output)
        if ("ff", l) not in cache:
            cache["ff", l] = readout_topk(hb, Jb, W_base)
        ff_s = readout_topk(hs, Jb, W_base)
        out["ff_overlap_base"].append(overlap(ff_s, cache["ff", l]))
        own_s = None
        if lens_sub is not None:
            Js = lens_sub.jacobians.get(l) if l < n - 1 else None
            own_s = readout_topk(hs, Js, W_sub)
            out["own_overlap_base"].append(overlap(own_s, cache["ff", l]))
        if h_teacher is not None:
            tl = G.matched_layer(l, n, n_teacher_layers)
            out["cka_teacher"].append(G.standardized_cka(hs, h_teacher[tl]))
            out["teacher_overlap_ff"].append(overlap(ff_s, teacher_topk[tl]))
            if own_s is not None:
                out["teacher_overlap"].append(overlap(own_s, teacher_topk[tl]))
    return {k: v for k, v in out.items() if v}


@torch.no_grad()
def teacher_topk_all(h_teacher, lens_teacher, W_teacher):
    n = len(h_teacher)
    return {l: readout_topk(h, lens_teacher.jacobians.get(l) if l < n - 1 else None, W_teacher)
            for l, h in h_teacher.items()}


# ---- lens geometry -----------------------------------------------------------------------------

@torch.no_grad()
def lens_geometry(*, WS_sub, lens_sub, WS_base, lens_base, WS_teacher=None, lens_teacher=None, n_layers,
                  n_teacher_layers=None, proc_W=None, proc_fit=None, proc_test=None, B=100, device="cpu"):
    """J-lens geometry profiles (own frame; it needs refitted lenses):

    * ``cka_base[l]``: CKA of unit lens-vector Grams, subject vs base, same layer.
    * ``cka_teacher[l]`` and ``delta_cka_teacher[l]``: vs the teacher at matched depth,
      and the paired change relative to the base (half-sampling CI, ``B`` draws).
    * ``proc_base`` / ``proc_teacher``: held-out Procrustes fit (2611.33304) of
      subject lens vectors onto base / teacher lens vectors. ``proc_W`` is a dict
      ``{"sub", "base", "teacher"}`` of ``W_eff`` rows for the Procrustes token set.
    """
    out = {k: [] for k in ("cka_base", "cka_teacher", "delta_cka_teacher", "delta_lo", "delta_hi",
                           "proc_base_r2", "proc_base_r2_identity", "proc_teacher_r2", "proc_teacher_r2_base")}
    ws, wb = WS_sub.to(device), WS_base.to(device)
    wt = WS_teacher.to(device) if WS_teacher is not None else None
    for l in range(n_layers - 1):
        Ks, Kb = G.unit_gram(ws, lens_sub.jacobians[l]), G.unit_gram(wb, lens_base.jacobians[l])
        out["cka_base"].append(G.cka_grams(Ks, Kb))
        if lens_teacher is not None:
            tl = G.matched_layer(l, n_layers, n_teacher_layers, lens_teacher.source_layers)
            Kt = G.unit_gram(wt, lens_teacher.jacobians[tl])
            out["cka_teacher"].append(G.cka_grams(Ks, Kt))
            ci = G.half_sample_ci(Ks, Kt, B=B, Ks_ref=(Kb, Kt))
            out["delta_cka_teacher"].append(ci["point"])
            out["delta_lo"].append(ci.get("lo", float("nan")))
            out["delta_hi"].append(ci.get("hi", float("nan")))
        if proc_W is not None:
            Xs = G.lens_vectors(proc_W["sub"].to(device), lens_sub.jacobians[l], unit=False)
            Xb = G.lens_vectors(proc_W["base"].to(device), lens_base.jacobians[l], unit=False)
            pb = G.procrustes_eval(Xs, Xb, proc_fit, proc_test)
            out["proc_base_r2"].append(pb["r2"])
            out["proc_base_r2_identity"].append(pb["r2_identity"])
            if lens_teacher is not None:
                Xt = G.lens_vectors(proc_W["teacher"].to(device), lens_teacher.jacobians[tl], unit=False)
                out["proc_teacher_r2"].append(G.procrustes_eval(Xs, Xt, proc_fit, proc_test)["r2"])
                out["proc_teacher_r2_base"].append(G.procrustes_eval(Xb, Xt, proc_fit, proc_test)["r2"])
    return {k: v for k, v in out.items() if v}
