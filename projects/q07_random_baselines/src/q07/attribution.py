"""Minimal attribution graphs on the local replacement model (Ameisen et al. 2025, methods).

Local replacement model for a prompt: attention patterns and every RMSNorm scale are frozen at
their clean values, MLP outputs are replaced by the replacement's reconstruction plus an error
node per (layer, position). With those stop-gradients the residual stream is linear in the
token embeddings, the MLP-output leaves and hence the feature activations, so

    pre-activation(target) - bias = sum_sources A[target, source]     (exact; tested)

Edges are computed with batched backward passes from target read vectors (feature encoder
vectors at the MLP input, or W_U[tok] - mean(W_U) at the final normed residual for logit nodes)
to the leaves; edge = grad(leaf) . (activation * decoder vector | error vector | embedding).

Node columns: [features (active, positions >= 1) | errors (layer-major L*T) | tokens (T) |
decoder bias (L)]. The decoder bias is a constant input: it counts as neither error nor token
in the scores (its share is reported separately).
Position 0 (the attention sink) is an input node: token column 0 also absorbs every MLP output
at position 0, and no features are read there.

Target rows are computed greedily: logits first, then unvisited features in order of their
current estimated logit influence, up to ``max_feature_rows``. Influence propagation and the
scores follow the methods paper / circuit-tracer ``compute_graph_scores``:
  normalised A = |A| row-normalised; influence = sum_n w_logit A^n
  replacement score  = token influence / (token + error influence)
  completeness score = influence-weighted mean over rows of (1 - error share of the row)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from q07.replacement import spliced_mlp_fn


@dataclass
class Graph:
    T: int
    n_layers: int
    feat: torch.Tensor           # [N, 3] (layer, pos, idx)
    acts: torch.Tensor           # [N]
    logit_tokens: torch.Tensor   # [K]
    logit_probs: torch.Tensor    # [K]
    logit_values: torch.Tensor   # [K] demeaned clean logits
    row_ids: list                # node ids of computed rows (features: col index; logits: n_cols + j)
    rows: torch.Tensor           # [R, n_cols] raw edge weights
    row_bias: torch.Tensor       # [R] constant (bias) part of each target, for conservation checks
    row_value: torch.Tensor      # [R] target pre-activation (features) or demeaned logit
    errors: dict                 # layer -> [T, d] error vectors
    frozen: dict
    pos0: dict
    n_cols: int

    @property
    def N(self):
        return self.feat.shape[0]

    def err_col(self, l, p):
        return self.N + l * self.T + p

    def tok_col(self, p):
        return self.N + self.n_layers * self.T + p

    def bias_cols(self):
        return slice(self.N + self.n_layers * self.T + self.T, self.n_cols)


def _cotangent_targets(R, replay, clean, targets, lm_mean, W_U):
    """Read vectors for a batch of targets. targets: list of ('logit', j, tok) or
    ('feat', l, p, f). Returns (per-layer x cotangents {l: [(b, p, vec)]}, final [B, d], bias)."""
    by_layer, final, bias = {}, [], []
    for b, t in enumerate(targets):
        if t[0] == "logit":
            final.append((b, W_U[t[2]].float() - lm_mean))
            bias.append(0.0)
        else:
            _, l, p, f = t
            x_pos = clean.mlp_in[l][0, p][None]
            vec = R.enc_vectors(l, torch.tensor([f], device=x_pos.device), x_pos)[0]
            by_layer.setdefault(l, []).append((b, p, vec))
            bias.append(float(R.enc_bias(l, torch.tensor([f], device=x_pos.device))[0]))
    return by_layer, final, bias


def build_graph(replay, R, ids, *, max_feature_rows=1024, batch=32, logit_k=10, logit_p=0.95,
                max_logit_k=None):
    dev = replay.device
    ids = ids.to(dev)
    T, L, d = ids.shape[1], replay.n_layers, replay.d_model
    with torch.no_grad():
        clean = replay.run(ids, record_frozen=True, final="logits")
        frozen = clean.frozen
        logits = clean.logits[0, -1].float()
        probs = logits.softmax(-1)
        order = probs.argsort(descending=True)
        K = int(((probs[order].cumsum(0) < logit_p).sum() + 1).clamp(max=logit_k).item())
        toks = order[:K]
        W_U = replay.lm_head.weight
        lm_mean = W_U.float().mean(0)
        demeaned = (logits - logits.mean())[toks]
        pos0 = {l: clean.mlp_out[l][:, 0] for l in range(L)}
        st = {}
        fn = spliced_mlp_fn(R, freeze_pos0=pos0, state=st)
        errors, feats, acts = {}, [], []
        for l in range(L):
            y = fn(l, clean.mlp_in[l])
            # uncovered layer: no reconstruction, the whole MLP output is the error node
            recon0 = torch.zeros_like(clean.mlp_out[l][0]) if y is None else y[0]
            errors[l] = (clean.mlp_out[l][0].float() - recon0.float())
            errors[l][0] = 0.0
            if l in st:
                nz = st[l][0].nonzero()
                nz = nz[nz[:, 0] >= 1]
                feats.append(torch.cat([torch.full((nz.shape[0], 1), l, device=dev), nz], 1))
                acts.append(st[l][0][nz[:, 0], nz[:, 1]])
        feat = torch.cat(feats) if feats else torch.zeros(0, 3, dtype=torch.long, device=dev)
        act = torch.cat(acts).float() if acts else torch.zeros(0, device=dev)
        E0 = replay.embed(ids)[0].detach()
        Mreal = {l: clean.mlp_out[l][0].detach() for l in range(L)}
    N = feat.shape[0]
    n_cols = N + L * T + T + L
    dbias = {}
    for l in range(L):
        b = R.dec_bias(l) if R.covers(l) else None
        if b is not None:
            dbias[l] = b.to(dev)
    by_src = {}
    for l in range(L):
        sel = (feat[:, 0] == l).nonzero()[:, 0]
        if len(sel):
            by_src[l] = (sel, feat[sel, 1], R.dec_vectors(l, feat[sel, 2]))

    # one frozen forward with leaves, reused for every backward
    E = E0.expand(batch, T, d).clone().requires_grad_()
    M = {l: Mreal[l].expand(batch, T, d).clone().requires_grad_() for l in range(L)}
    out = replay.run(embeds=E, mlp_fn=lambda l, x: M[l], frozen=frozen, final="last_normed")
    outs = [out.mlp_in[l] for l in range(L)] + [out.final_normed]
    leaves = [E] + [M[l] for l in range(L)]
    err_stack = torch.stack([errors[l] for l in range(L)])           # [L, T, d]
    M0 = torch.stack([Mreal[l][0] for l in range(L)]).float()          # [L, d]

    def compute_rows(targets):
        nb = len(targets)
        by_layer, final, bias = _cotangent_targets(R, replay, clean, targets, lm_mean, W_U)
        cots = [torch.zeros_like(o) for o in outs]
        for l, items in by_layer.items():
            for b, p, vec in items:
                cots[l][b, p] = vec.to(cots[l].dtype)
        for b, vec in final:
            cots[-1][b] = vec.to(cots[-1].dtype)
        grads = torch.autograd.grad(outs, leaves, grad_outputs=cots, retain_graph=True, allow_unused=True)
        gE = grads[0][:nb].float()
        gM = torch.stack([(g if g is not None else torch.zeros_like(M[0]))[:nb].float() for g in grads[1:]])  # [L,nb,T,d]
        rows = torch.zeros(nb, n_cols, device=dev)
        for l, (sel, P, dec) in by_src.items():
            v = 0.0
            for t, vec in dec.items():
                v = v + (gM[t][:, P, :] * vec[None]).sum(-1)
            rows[:, sel] = v * act[sel][None]
        ev = torch.einsum("lbtd,ltd->blt", gM, err_stack)
        ev[:, :, 0] = 0.0
        rows[:, N:N + L * T] = ev.reshape(nb, L * T)
        tv = (gE * E0.float()[None]).sum(-1)
        tv[:, 0] += torch.einsum("lbd,ld->b", gM[:, :, 0, :], M0)
        rows[:, N + L * T:N + L * T + T] = tv
        for l, b in dbias.items():
            rows[:, N + L * T + T + l] = (gM[l][:, 1:, :] * b).sum((1, 2))
        return rows.detach(), torch.tensor(bias, device=dev)

    row_ids, row_list, bias_list, value_list = [], [], [], []
    logit_targets = [("logit", j, int(toks[j])) for j in range(K)]
    for i in range(0, K, batch):
        r, b = compute_rows(logit_targets[i:i + batch])
        row_list.append(r)
        bias_list.append(b)
    row_ids += [n_cols + j for j in range(K)]
    value_list.append(demeaned)
    visited = torch.zeros(N, dtype=torch.bool, device=dev)
    lw = probs[toks]
    while int(visited.sum()) < min(max_feature_rows, N):
        A = torch.cat(row_list)
        inf = influence(A, row_ids, lw, N, n_cols, L)
        cand = inf[:N].masked_fill(visited, -1.0)
        n_take = min(batch, max_feature_rows - int(visited.sum()))
        top = cand.topk(min(n_take, N)).indices
        top = top[cand[top] > 0]
        if len(top) == 0:
            break
        targets = [("feat", int(feat[i, 0]), int(feat[i, 1]), int(feat[i, 2])) for i in top]
        r, b = compute_rows(targets)
        row_list.append(r)
        bias_list.append(b)
        value_list.append(act[top])
        row_ids += top.tolist()
        visited[top] = True
    del out, outs, leaves, E, M
    return Graph(T=T, n_layers=L, feat=feat, acts=act, logit_tokens=toks, logit_probs=lw,
                 logit_values=demeaned, row_ids=row_ids, rows=torch.cat(row_list),
                 row_bias=torch.cat(bias_list), row_value=torch.cat(value_list), errors=errors,
                 frozen=frozen, pos0=pos0, n_cols=n_cols)


def _row_maps(row_ids, N, n_cols, device):
    rid = torch.tensor(row_ids, device=device)
    is_feat = rid < N
    return rid, is_feat


def influence(A, row_ids, logit_w, N, n_cols, n_layers, normalize=True, max_iter=None):
    """Logit influence of every column node: sum_{n>=1} w A_norm^n, propagating only through
    nodes that have rows. Returns [n_cols]."""
    An = A.abs()
    if normalize:
        An = An / An.sum(-1, keepdim=True).clamp_min(1e-20)
    rid, is_feat = _row_maps(row_ids, N, n_cols, A.device)
    x = torch.zeros(A.shape[0], device=A.device)
    x[~is_feat] = logit_w.to(A.device).float()
    inf = torch.zeros(n_cols, device=A.device)
    for _ in range(max_iter or (n_layers + 4)):
        y = x @ An
        inf += y
        x = torch.zeros_like(x)
        x[is_feat] = y[rid[is_feat]]
        if float(x.abs().sum()) < 1e-12:
            break
    return inf


def graph_scores(g: Graph):
    A = g.rows
    N, L, T = g.N, g.n_layers, g.T
    inf = influence(A, g.row_ids, g.logit_probs, N, g.n_cols, L)
    An = A.abs() / A.abs().sum(-1, keepdim=True).clamp_min(1e-20)
    err = slice(N, N + L * T)
    tok = slice(N + L * T, N + L * T + T)
    bia = g.bias_cols()
    tok_inf, err_inf = inf[tok].sum().item(), inf[err].sum().item()
    rid, is_feat = _row_maps(g.row_ids, N, g.n_cols, A.device)
    lw = torch.zeros(A.shape[0], device=A.device)
    lw[~is_feat] = g.logit_probs.float()
    row_inf = torch.zeros(A.shape[0], device=A.device)
    row_inf[is_feat] = inf[rid[is_feat]]
    out_inf = row_inf + lw
    nef = 1 - An[:, err].sum(-1)
    completeness = (nef * out_inf).sum().item() / max(out_inf.sum().item(), 1e-20)
    # circuit-tracer-style variant: error and token nodes (no input edges) count as complete
    ct_num = (nef * out_inf).sum().item() + inf[err].sum().item() + inf[tok].sum().item()
    ct_den = out_inf.sum().item() + inf[err].sum().item() + inf[tok].sum().item()
    feat_inf = inf[:N]
    visited = torch.zeros(N, dtype=torch.bool, device=A.device)
    visited[rid[is_feat]] = True
    cover = feat_inf[visited].sum().item() / max(feat_inf.sum().item(), 1e-20) if N else 1.0
    return {
        "replacement_score": tok_inf / max(tok_inf + err_inf, 1e-20),
        "completeness": completeness,
        "completeness_ct": ct_num / max(ct_den, 1e-20),
        "n_features_active": N,
        "n_feature_rows": int(is_feat.sum()),
        "visited_influence_coverage": cover,
        "bias_influence_share": inf[bia].sum().item() / max(inf[N:].sum().item(), 1e-20),
        "error_direct_logit_share": float(An[~is_feat][:, err].sum(-1).mul(g.logit_probs).sum()
                                          / g.logit_probs.sum()),
    }


def total_effects(g: Graph, row=0):
    """d(demeaned logit of logit node ``row``)/d(feature activation) through the graph's
    computed rows (raw coefficients A/a). Returns [N]."""
    N = g.N
    rid, is_feat = _row_maps(g.row_ids, N, g.n_cols, g.rows.device)
    a = g.acts
    safe = torch.where(a.abs() > 0, a, torch.ones_like(a))
    C = g.rows[:, :N] / safe[None]
    C_feat = C[is_feat]
    feat_rows_col = rid[is_feat]
    v = C[(~is_feat).nonzero()[row, 0]].clone()
    D = v.clone()
    for _ in range(g.n_layers + 4):
        v = v[feat_rows_col] @ C_feat
        D += v
        if float(v.abs().sum()) < 1e-12:
            break
    return D
