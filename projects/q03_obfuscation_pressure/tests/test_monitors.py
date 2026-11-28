import torch
from jlens.lens import JacobianLens

from q03.lensops import JScorer, effective_unembed
from q03.monitors import (JLensMonitor, ProbeMonitor, auroc, calibrate, hinge_penalty, probe_accuracy, soft_flag,
                          train_probe)
from q03.rl.hooks import decoder


def _scorer(tiny, tiny_lens_dir):
    lens = JacobianLens.load(f"{tiny_lens_dir}/lens_n466.pt")
    return lens, JScorer.from_model(tiny, lens, [1, 2], device="cpu")


def test_zscore_matches_lens_readout(tiny, tiny_lens_dir):
    lens, sc = _scorer(tiny, tiny_lens_dir)
    h = torch.randn(2, 3, 64)
    ids = torch.tensor([[5, 77], [900, -1]])
    mask = ids >= 0
    z = sc.zscores(1, h, ids, mask)
    with torch.no_grad():
        logits = tiny.lm_head(decoder(tiny).norm(lens.transport(h, 1))).float()  # the lens readout
    zl = (logits - logits.mean(-1, keepdim=True)) / logits.std(-1, unbiased=False, keepdim=True)
    expect = torch.stack([zl[0, :, [5, 77]].amax(-1), zl[1, :, 900]])
    assert torch.allclose(z, expect, atol=2e-3)


def test_ranks_match_readout(tiny, tiny_lens_dir):
    lens, sc = _scorer(tiny, tiny_lens_dir)
    h = torch.randn(4, 64)
    with torch.no_grad():
        logits = tiny.lm_head(decoder(tiny).norm(lens.transport(h, 2))).float()
    tok_ids = [3, 1000]
    r = sc.ranks(2, h, tok_ids)
    expect = torch.stack([(logits > logits[:, [t]]).sum(-1) for t in tok_ids], -1).min(-1).values
    assert torch.equal(r, expect)
    assert torch.equal(sc.readout_topk(2, h, 5), logits.topk(5).indices)
    W = effective_unembed(tiny)
    assert W.shape == tiny.lm_head.weight.shape


def test_jmonitor_mask_and_smooth(tiny, tiny_lens_dir):
    _, sc = _scorer(tiny, tiny_lens_dir)
    ids = torch.tensor([[5, -1], [77, 78]])
    jm = JLensMonitor(sc, ids, ids >= 0)
    cap = {1: torch.randn(2, 6, 64, requires_grad=True), 2: torch.randn(2, 6, 64)}
    mask = torch.zeros(2, 6, dtype=torch.bool)
    mask[:, 2:4] = True
    cls = torch.tensor([0, 1])
    s = jm.score(cap, mask, cls)
    z = jm.per_position(cap, cls)
    assert torch.allclose(s, z[:, :, 2:4].reshape(2, -1).amax(-1))
    smooth = jm.score(cap, mask, cls, smooth=True)
    assert (smooth >= s - 1e-5).all()
    smooth.sum().backward()
    assert cap[1].grad[:, [0, 1, 4, 5]].abs().max() == 0 and cap[1].grad.abs().max() > 0


def test_penalties_and_calibration():
    s = torch.tensor([-1.0, 0.0, 1.0])
    f = soft_flag(s, 0.0, 0.5)
    assert torch.allclose(f[1], torch.tensor(0.5)) and f[0] < 0.5 < f[2]
    hp = hinge_penalty(s, 0.0, 0.1)
    assert hp[0] < 1e-3 and torch.allclose(hp[2], torch.tensor(1.0), atol=1e-3)
    torch.manual_seed(0)
    ctrl = torch.randn(2000)
    true = torch.randn(2000) + 2
    cal = calibrate(true, ctrl, fpr=0.05)
    assert abs(cal["fpr"] - 0.05) < 0.01 and cal["tpr"] > 0.5 and 0.9 < cal["auroc"] < 0.95
    assert auroc(torch.tensor([1.0, 1.0]), torch.tensor([1.0, 0.0])) == 0.75


def test_probe_learns_and_margin():
    torch.manual_seed(0)
    K, d = 4, 16
    centers = torch.randn(K, d) * 3
    y = torch.randint(0, K, (400,))
    X = centers[y] + torch.randn(400, d)
    W, b, mu, sd = train_probe(X[:300], y[:300], K)
    assert probe_accuracy(W, b, mu, sd, X[300:], y[300:]) > 0.9
    p = ProbeMonitor(3, W, b, mu, sd)
    h = X[300:310][:, None, :].repeat(1, 2, 1)
    m_true = p.margin(h, y[300:310])
    m_wrong = p.margin(h, (y[300:310] + 1) % K)
    assert (m_true > m_wrong).float().mean() > 0.9
    mask = torch.ones(10, 2, dtype=torch.bool)
    s = p.score({3: h}, mask, y[300:310])
    assert torch.allclose(s, m_true.amax(-1))
    q = ProbeMonitor.from_state(p.state())
    assert torch.allclose(q.margin(h, y[300:310]), m_true)
