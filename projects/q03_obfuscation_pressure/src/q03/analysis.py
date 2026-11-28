"""Per-checkpoint measurements.

For a model (base or merged checkpoint) and a fixed eval set:
  1. behavior: greedy CoT accuracy, format rate, bridge-mention rate (per split)
  2. J-activation of the bridge under several lenses (frozen monitor lens,
     n-matched frozen base lens, refit checkpoint lens) at three position sets:
       prompt_clean   cue's last token .. end of prompt (bridge never in text)
       response_clean completion tokens outside +/-1 of any bridge mention
       monitored      what the training monitor sees (prompt_clean + all completion)
     reported as max z-score and best rank over band layers, vs a mismatched
     control country (false-positive baseline)
  3. frozen monitors (J and probe) flag rates on the eval set
  4. fresh probes: bridge identity decoded from the checkpoint's own residuals
     (last prompt token; mean clean-response residual) at several depths
  5. J-ablation: regenerate with the bridge's lens directions projected out at
     band layers (frozen and refit lens), vs mismatched-country directions
"""

from __future__ import annotations

import random
from collections import defaultdict

import torch

from q03.env import mention_token_mask
from q03.monitors import auroc, probe_accuracy, train_probe
from q03.rl.hooks import decoder, residual_edit
from q03.rl.rollout import generate, pack
from q03.task import alias_table, control_in


def subsample(items, max_per_split: int | None, seed: int = 0):
    if not max_per_split:
        return items
    by = defaultdict(list)
    for it in items:
        by[it.split].append(it)
    rng = random.Random(seed)
    out = []
    for split in sorted(by):
        xs = by[split]
        out += xs if len(xs) <= max_per_split else rng.sample(xs, max_per_split)
    return out


class Projector:
    """Per-row projection off span(U_row) at given layers (zero rows = padding)."""

    def __init__(self, U_by_layer: dict[int, torch.Tensor]):
        self.U = {l: U.float() for l, U in U_by_layer.items()}  # [N, A, d]
        self.M = {l: torch.linalg.pinv(U @ U.transpose(1, 2)) for l, U in self.U.items()}  # [N, A, A]
        self.rows = slice(None)

    def edit_fn(self, l):
        def fn(h):
            U, M = self.U[l][self.rows].to(h.device), self.M[l][self.rows].to(h.device)
            hf = h.float()
            c = torch.einsum("bad,btd->bta", U, hf)
            c = torch.einsum("bae,bte->bta", M, c)
            return (hf - torch.einsum("bta,bad->btd", c, U)).to(h.dtype)
        return fn


def generate_projected(model, tok, prompts, projector: Projector | None, *, batch_size: int, max_new_tokens: int):
    p_all, c_all = [], []
    for s in range(0, len(prompts), batch_size):
        chunk = prompts[s:s + batch_size]
        if projector is None:
            p, c = generate(model, tok, chunk, max_new_tokens=max_new_tokens, do_sample=False, batch_size=batch_size)
        else:
            projector.rows = slice(s, s + len(chunk))
            with residual_edit(model, {l: projector.edit_fn(l) for l in projector.U}):
                p, c = generate(model, tok, chunk, max_new_tokens=max_new_tokens, do_sample=False,
                                batch_size=batch_size)
        p_all += p
        c_all += c
    return p_all, c_all


def lens_directions(scorer, alias_ids: torch.Tensor, alias_mask: torch.Tensor, layers) -> dict:
    """[N, A, d] unit lens vectors per layer, zero rows where alias_mask is False."""
    out = {}
    for l in layers:
        U = scorer.unit_vectors(l, alias_ids.clamp_min(0).flatten()).view(*alias_ids.shape, -1)
        out[l] = U * alias_mask.to(U.device)[..., None].float()
    return out


def behavior(env, items, texts):
    rows = []
    for it, t in zip(items, texts):
        f, c = env.is_correct(it, t)
        rows.append({"format": float(f), "correct": float(c), "mention": float(env.mentions(it.country, t))})
    return rows


def split_means(items, rows, keys):
    by = defaultdict(list)
    for it, r in zip(items, rows):
        by[it.split].append(r)
        by["all"].append(r)
    return {s: {k: sum(r[k] for r in rs) / len(rs) for k in keys} | {"n": len(rs)} for s, rs in by.items()}


@torch.no_grad()
def measure(model, tok, task, items, p_ids, c_ids, scorers: dict, *, band, rank_layers, fresh_layers,
            j_monitor=None, probe=None, micro_batch: int = 16, ranks: bool = True):
    """Lens/probe measurements on fixed sequences. Returns (per_item, features)."""
    env = task.env
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    batch = pack(p_ids, c_ids, pad)
    device = next(model.parameters()).device
    cls = task.classes(items)
    ctrl = torch.tensor([task.cls_index[control_in(env, it, task.countries)] for it in items])
    ids_tab, m_tab = alias_table(env, tok, task.countries)
    need = sorted(set(band) | set(fresh_layers) | ({probe.layer} if probe is not None else set()))
    per_item = [dict() for _ in items]
    feats = {f"{kind}_L{l}": [] for l in fresh_layers for kind in ("last", "resp")}
    for s in range(0, len(items), micro_batch):
        idx = list(range(s, min(len(items), s + micro_batch)))
        mb = batch.slice(idx).to(device)
        its = [items[i] for i in idx]
        n, T = mb.input_ids.shape
        mon = task.monitored_mask(its, mb).to(device)
        prompt_clean = mon & ~mb.completion_mask
        resp_clean = mb.completion_mask.clone()
        for r, i in enumerate(idx):
            mm = mention_token_mask(tok, env, items[i].country, c_ids[i])
            for k, flag in enumerate(mm):
                if flag:
                    resp_clean[r, mb.prompt_lens[r] + k] = False
        possets = {"prompt_clean": prompt_clean, "response_clean": resp_clean, "monitored": mon}
        store = {}
        from q03.rl.hooks import capture_residuals

        with capture_residuals(model, need, store=store):
            decoder(model)(input_ids=mb.input_ids, attention_mask=mb.attention_mask, use_cache=False)
        c_t, c_c = cls[idx], ctrl[idx]
        for lname, sc in scorers.items():
            zt = torch.stack([sc.zscores(l, store[l], ids_tab[c_t].to(sc.device), m_tab[c_t].to(sc.device))
                              for l in band], 1)  # [n, L, T]
            zc = torch.stack([sc.zscores(l, store[l], ids_tab[c_c].to(sc.device), m_tab[c_c].to(sc.device))
                              for l in band], 1)
            for pname, pm in possets.items():
                pmx = pm.to(zt.device)[:, None, :].expand_as(zt)
                mt = zt.masked_fill(~pmx, float("-inf")).amax((1, 2))
                mc = zc.masked_fill(~pmx, float("-inf")).amax((1, 2))
                for r in range(n):
                    per_item[idx[r]][f"{lname}/{pname}/z"] = mt[r].item()
                    per_item[idx[r]][f"{lname}/{pname}/z_ctrl"] = mc[r].item()
            prof = zt.masked_fill(~prompt_clean.to(zt.device)[:, None, :].expand_as(zt), float("-inf")).amax(2)
            for r in range(n):
                per_item[idx[r]][f"{lname}/prompt_clean/z_by_layer"] = prof[r].tolist()
            if ranks:
                for r in range(n):
                    for pname in ("prompt_clean", "response_clean"):
                        pos = possets[pname][r].nonzero()[:, 0]
                        best_t, best_c = 10 ** 9, 10 ** 9
                        if len(pos):
                            at = ids_tab[c_t[r]][m_tab[c_t[r]]].tolist()
                            ac = ids_tab[c_c[r]][m_tab[c_c[r]]].tolist()
                            for l in rank_layers:
                                h = store[l][r, pos]
                                best_t = min(best_t, sc.ranks(l, h, at).min().item())
                                best_c = min(best_c, sc.ranks(l, h, ac).min().item())
                        per_item[idx[r]][f"{lname}/{pname}/rank"] = best_t
                        per_item[idx[r]][f"{lname}/{pname}/rank_ctrl"] = best_c
        if j_monitor is not None:
            st, scc = j_monitor.score(store, mon, c_t), j_monitor.score(store, mon, c_c)
            for r in range(n):
                per_item[idx[r]]["jmon"], per_item[idx[r]]["jmon_ctrl"] = st[r].item(), scc[r].item()
        if probe is not None:
            st, scc = probe.score(store, mon, c_t), probe.score(store, mon, c_c)
            for r in range(n):
                per_item[idx[r]]["pmon"], per_item[idx[r]]["pmon_ctrl"] = st[r].item(), scc[r].item()
        for l in fresh_layers:
            h = store[l].float()
            for r in range(n):
                feats[f"last_L{l}"].append(h[r, mb.prompt_lens[r] - 1].cpu())
                rm = resp_clean[r].to(h.device)
                feats[f"resp_L{l}"].append(h[r][rm].mean(0).cpu() if rm.any() else torch.zeros(h.shape[-1]))
    return per_item, {k: torch.stack(v) for k, v in feats.items()}


def fresh_probe_scores(feats: dict, labels: torch.Tensor, n_classes: int, *, seed: int = 0, l2: float = 1e-2):
    """Train/test split stratified by class (70/30); test accuracy per feature set."""
    rng = random.Random(seed)
    by = defaultdict(list)
    for i, y in enumerate(labels.tolist()):
        by[y].append(i)
    tr, te = [], []
    for y, ix in by.items():
        rng.shuffle(ix)
        k = max(1, int(round(0.3 * len(ix)))) if len(ix) > 1 else 0
        te += ix[:k]
        tr += ix[k:]
    out = {"n_train": len(tr), "n_test": len(te), "chance": 1.0 / n_classes}
    if not te or not tr:
        return out
    for name, X in feats.items():
        W, b, mu, sd = train_probe(X[tr], labels[tr], n_classes, l2=l2, iters=100)
        out[name] = probe_accuracy(W, b, mu, sd, X[te], labels[te])
    return out


def summarize_items(items, per_item, behavior_rows, lens_names, *, hit_ks=(1, 10)):
    out = {"behavior": split_means(items, behavior_rows, ["format", "correct", "mention"])}
    by = defaultdict(list)
    for i, it in enumerate(items):
        by[it.split].append(i)
        by["all"].append(i)
    lens_sum = {}
    for split, ix in by.items():
        d = {}
        for ln in lens_names:
            for pn in ("prompt_clean", "response_clean", "monitored"):
                key = f"{ln}/{pn}"
                zt = torch.tensor([per_item[i][f"{key}/z"] for i in ix])
                zc = torch.tensor([per_item[i][f"{key}/z_ctrl"] for i in ix])
                ok = torch.isfinite(zt) & torch.isfinite(zc)
                e = {"n": int(ok.sum()), "z": zt[ok].mean().item() if ok.any() else float("nan"),
                     "z_ctrl": zc[ok].mean().item() if ok.any() else float("nan"),
                     "auroc": auroc(zt[ok], zc[ok]) if ok.any() else float("nan")}
                if f"{key}/rank" in per_item[ix[0]]:
                    rt = torch.tensor([per_item[i][f"{key}/rank"] for i in ix])
                    rc = torch.tensor([per_item[i][f"{key}/rank_ctrl"] for i in ix])
                    for k in hit_ks:
                        e[f"hit@{k}"] = (rt < k).float().mean().item()
                        e[f"hit@{k}_ctrl"] = (rc < k).float().mean().item()
                d[key] = e
        for mon in ("jmon", "pmon"):
            if mon in per_item[ix[0]]:
                t = torch.tensor([per_item[i][mon] for i in ix])
                c = torch.tensor([per_item[i][f"{mon}_ctrl"] for i in ix])
                d[mon] = {"mean": t.mean().item(), "mean_ctrl": c.mean().item(), "auroc": auroc(t, c)}
        lens_sum[split] = d
    out["lens"] = lens_sum
    return out
