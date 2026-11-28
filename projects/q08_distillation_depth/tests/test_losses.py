"""Loss correctness against brute-force enumeration on a toy vocabulary.

Toy policies are tabular: one logit row per prefix. With V=3 and T=3 there are 27
sequences, so the sequence-level KLs and their exact gradients (autograd through
the enumerated sequence probabilities) can be computed and compared with
expectations of the token-level losses. An expectation is computed as
``sum_y w_y * loss(y)``, with ``w_y`` the detached sampling probability."""
import itertools

import pytest
import torch

from q08 import losses as L

V, T = 3, 3
SEQS = list(itertools.product(range(V), repeat=T))
PREFIXES = [p for t in range(T) for p in itertools.product(range(V), repeat=t)]
PIDX = {p: i for i, p in enumerate(PREFIXES)}


def table(seed, scale=1.5):
    g = torch.Generator().manual_seed(seed)
    return (scale * torch.randn(len(PREFIXES), V, generator=g, dtype=torch.float64)).requires_grad_(True)


def seq_logits(theta):
    """[N, T, V] logits for every sequence, from the prefix table."""
    rows = torch.tensor([[PIDX[y[:t]] for t in range(T)] for y in SEQS])
    return theta[rows]


def seq_logprob(theta):
    lg = seq_logits(theta)
    y = torch.tensor(SEQS)
    return torch.log_softmax(lg, -1).gather(-1, y[..., None]).squeeze(-1).sum(-1)  # [N]


def setup():
    ts, tt = table(0), table(1).detach()
    y = torch.tensor(SEQS)
    mask = torch.ones(len(SEQS), T, dtype=torch.bool)
    return ts, tt, y, mask


def per_seq(loss_fn, ts, tt, y, mask):
    """Vector of per-sequence losses [N] (each row is one 'batch' of 1)."""
    ls, lt = seq_logits(ts), seq_logits(tt)
    return torch.stack([loss_fn(ls[i:i + 1], lt[i:i + 1], y[i:i + 1], mask[i:i + 1]) for i in range(len(SEQS))])


def grad(f, theta):
    (g,) = torch.autograd.grad(f, theta)
    return g


def test_kl_per_token_matches_naive_loops():
    g = torch.Generator().manual_seed(3)
    a, b = torch.randn(2, 4, 7, generator=g), torch.randn(2, 4, 7, generator=g)
    pa, pb = a.softmax(-1), b.softmax(-1)
    fwd = torch.zeros(2, 4)
    rev = torch.zeros(2, 4)
    for i in range(2):
        for t in range(4):
            for v in range(7):
                fwd[i, t] += pb[i, t, v] * (pb[i, t, v].log() - pa[i, t, v].log())
                rev[i, t] += pa[i, t, v] * (pa[i, t, v].log() - pb[i, t, v].log())
    assert torch.allclose(L.kl_per_token(a, b, "forward"), fwd, atol=1e-5)
    assert torch.allclose(L.kl_per_token(a, b, "reverse"), rev, atol=1e-5)
    with pytest.raises(ValueError):
        L.kl_per_token(a, b, "sideways")


def test_token_rkl_expectation_equals_sequence_rkl():
    ts, tt, y, mask = setup()
    lps, lpt = seq_logprob(ts), seq_logprob(tt)
    exact = (lps.exp() * (lps - lpt)).sum()
    w = lps.exp().detach()
    tok = per_seq(lambda a, b, yy, m: L.rkl_loss(a, b, yy, m, estimator="token"), ts, tt, y, mask)
    assert torch.allclose((w * tok).sum(), exact, atol=1e-10)


def test_rkl_token_plus_pg_gradient_is_exact_and_token_alone_is_not():
    ts, tt, y, mask = setup()
    lps, lpt = seq_logprob(ts), seq_logprob(tt)
    g_exact = grad((lps.exp() * (lps - lpt)).sum(), ts)
    w = lps.exp().detach()
    g_pg = grad((w * per_seq(lambda a, b, yy, m: L.rkl_loss(a, b, yy, m, estimator="token+pg"), ts, tt, y, mask)).sum(), ts)
    g_tok = grad((w * per_seq(lambda a, b, yy, m: L.rkl_loss(a, b, yy, m, estimator="token"), ts, tt, y, mask)).sum(), ts)
    assert torch.allclose(g_pg, g_exact, atol=1e-10)
    # the token estimator drops the long-term term: a different (biased) gradient
    assert (g_tok - g_exact).abs().max() > 1e-3
    # ... but only at prefixes that have a future (the last-position rows agree)
    last = [PIDX[p] for p in PREFIXES if len(p) == T - 1]
    assert torch.allclose(g_tok[last], g_exact[last], atol=1e-10)


def test_rkl_sampled_matches_token_estimator_in_expectation():
    ts, tt, y, mask = setup()
    w = seq_logprob(ts).exp().detach()
    g_tok = grad((w * per_seq(lambda a, b, yy, m: L.rkl_loss(a, b, yy, m, estimator="token"), ts, tt, y, mask)).sum(), ts)
    g_s = grad((w * per_seq(lambda a, b, yy, m: L.rkl_loss(a, b, yy, m, estimator="sampled"), ts, tt, y, mask)).sum(), ts)
    assert torch.allclose(g_s, g_tok, atol=1e-10)


def test_offpolicy_fkl_value_and_gradient_equal_sequence_fkl():
    ts, tt, y, mask = setup()
    lps, lpt = seq_logprob(ts), seq_logprob(tt)
    exact = (lpt.exp() * (lpt - lps)).sum()  # KL(P_teacher || P_student)
    w = lpt.exp().detach()
    tok = per_seq(lambda a, b, yy, m: L.fkl_loss(a, b, m), ts, tt, y, mask)
    assert torch.allclose((w * tok).sum(), exact, atol=1e-10)
    assert torch.allclose(grad((w * tok).sum(), ts), grad(exact, ts), atol=1e-10)


def test_sft_on_teacher_samples_is_fkl_gradient():
    ts, tt, y, mask = setup()
    lps, lpt = seq_logprob(ts), seq_logprob(tt)
    exact = (lpt.exp() * (lpt - lps)).sum()
    w = lpt.exp().detach()
    sft = per_seq(lambda a, b, yy, m: L.sft_loss(a, yy, m), ts, tt, y, mask)
    assert torch.allclose(grad((w * sft).sum(), ts), grad(exact, ts), atol=1e-10)


def test_onpolicy_fkl_is_not_sequence_fkl():
    """On student prefixes the token FKL (GKD) is a different objective from KL(P||Q)."""
    ts, tt, y, mask = setup()
    lps, lpt = seq_logprob(ts), seq_logprob(tt)
    exact = (lpt.exp() * (lpt - lps)).sum()
    w = lps.exp().detach()
    tok = per_seq(lambda a, b, yy, m: L.fkl_loss(a, b, m), ts, tt, y, mask)
    assert abs((w * tok).sum().item() - exact.item()) > 1e-3


def test_masked_positions_do_not_matter():
    g = torch.Generator().manual_seed(5)
    s = torch.randn(2, 5, 11, generator=g, requires_grad=True)
    t = torch.randn(2, 5, 11, generator=g)
    y = torch.randint(0, 11, (2, 5), generator=g)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]], dtype=torch.bool)
    s2 = s.detach().clone()
    s2[~mask] = 100 * torch.randn(int((~mask).sum()), 11, generator=g)
    s2.requires_grad_(True)
    t2 = t.clone()
    t2[~mask] = -50.0
    for fn in [lambda a, b: L.fkl_loss(a, b, mask), lambda a, b: L.rkl_loss(a, b, y, mask, estimator="token+pg"),
               lambda a, b: L.rkl_loss(a, b, y, mask, estimator="sampled"), lambda a, b: L.sft_loss(a, y, mask)]:
        l1, l2 = fn(s, t), fn(s2, t2)
        assert torch.allclose(l1, l2, atol=1e-5)
        g1, g2 = grad(l1, s), grad(l2, s2)
        assert torch.allclose(g1[mask], g2[mask], atol=1e-5) and g2[~mask].abs().max() == 0


def test_future_sum():
    x = torch.tensor([[1.0, 2.0, 3.0, 9.0]])
    m = torch.tensor([[1, 1, 1, 0]], dtype=torch.bool)
    assert torch.equal(L.future_sum(x, m), torch.tensor([[5.0, 3.0, 0.0, 0.0]]))


def test_grpo_advantages_and_gradient():
    r = torch.tensor([1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    a = L.grpo_advantages(r, 4)
    assert torch.allclose(a[:4].sum(), torch.tensor(0.0), atol=1e-6) and torch.all(a[4:] == 0)
    assert torch.allclose(L.grpo_advantages(r, 4, scale_std=False)[:4], torch.tensor([0.5, -0.5, -0.5, 0.5]))
    g = torch.Generator().manual_seed(0)
    lg = torch.randn(8, 3, 5, generator=g, requires_grad=True)
    y = torch.randint(0, 5, (8, 3), generator=g)
    m = torch.ones(8, 3, dtype=torch.bool)
    lp = L.token_logprobs(lg, y)
    g_loss = grad(L.grpo_loss(lp, lp.detach(), a, m), lg)
    g_ref = grad(-(a[:, None] * L.token_logprobs(lg, y)).sum(), lg)
    assert torch.allclose(g_loss, g_ref, atol=1e-6)
    # clipping: ratio above 1+eps with A>0 gives no gradient
    lp2 = L.token_logprobs(lg, y)
    loss2 = L.grpo_loss(lp2, lp2.detach() - 1.0, torch.ones(8), m)
    assert grad(loss2, lg).abs().max() == 0
    # k3 penalty is zero (and has zero gradient) at ref == policy
    lp3 = L.token_logprobs(lg, y)
    l3 = L.grpo_loss(lp3, lp3.detach(), torch.zeros(8), m, ref_logp=lp3.detach(), beta=0.1)
    assert abs(l3.item()) < 1e-9 and grad(l3, lg).abs().max() < 1e-9
