import torch

from q03.rl.grpo import group_advantages, kl_k3, policy_loss, token_logprobs
from q03.rl.rollout import generate, pack


def test_group_advantages():
    r = torch.tensor([1.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0, 2.0])
    a = group_advantages(r, 4)
    assert torch.allclose(a.view(2, 4).mean(1), torch.zeros(2), atol=1e-6)
    assert torch.allclose(a[4:], torch.zeros(4))  # constant group -> no signal
    assert torch.allclose(a[:4], torch.tensor([1.0, -1.0, -1.0, 1.0]), atol=1e-3)
    a2 = group_advantages(r, 4, scale_by_std=False)
    assert torch.allclose(a2[:4], torch.tensor([0.5, -0.5, -0.5, 0.5]))


def test_kl_k3():
    lp = torch.randn(3, 5)
    assert torch.allclose(kl_k3(lp, lp), torch.zeros(3, 5))
    assert (kl_k3(lp, torch.randn(3, 5)) >= 0).all()


def test_policy_loss_gradient_is_reinforce_at_ratio_one():
    logp = torch.randn(2, 4, requires_grad=True)
    mask = torch.tensor([[0, 1, 1, 0], [0, 1, 1, 1]], dtype=torch.bool)
    adv = torch.tensor([1.0, -2.0])
    loss, _ = policy_loss(logp, logp.detach(), adv, mask)
    loss.backward()
    expect = -(adv[:, None] * mask.float()) / mask.sum()
    assert torch.allclose(logp.grad, expect)


def test_policy_loss_clipping():
    logp = torch.zeros(1, 2, requires_grad=True)
    old = torch.tensor([[-1.0, 0.0]])  # ratio e at t=0 -> clipped for positive advantage
    mask = torch.ones(1, 2, dtype=torch.bool)
    loss, st = policy_loss(logp, old, torch.tensor([1.0]), mask, clip_eps=0.2)
    loss.backward()
    assert logp.grad[0, 0] == 0 and logp.grad[0, 1] < 0
    assert st["clipfrac"] == 0.5


def test_token_logprobs_match_full_logits(tiny, tok):
    prompts = ["hello there friend", "a b"]
    comps = [[11, 22, 33], [44, 55, 66, 77, 88]]
    p_ids = [tok.encode(p, add_special_tokens=False) for p in prompts]
    b = pack(p_ids, comps, tok.pad_token_id)
    lp = token_logprobs(tiny, b.input_ids, b.attention_mask, b.completion_mask, chunk=3)
    with torch.no_grad():
        for i in range(2):
            seq = torch.tensor([p_ids[i] + comps[i]])
            full = torch.log_softmax(tiny(seq).logits.float(), -1)[0]
            for k, t in enumerate(comps[i]):
                pos = len(p_ids[i]) + k
                assert torch.allclose(lp[i, pos], full[pos - 1, t], atol=1e-4)
    assert (lp[~b.completion_mask] == 0).all()


def test_generate_is_on_policy(tiny, tok):
    """Log-probs recomputed on the right-padded pack equal the sampler's own
    scores (left-padded generation, temperature 1, no truncation)."""
    prompts = ["one two three four five", "six"]
    torch.manual_seed(0)
    enc = [tok.encode(p, add_special_tokens=False) for p in prompts]
    L = max(len(e) for e in enc)
    ids = torch.full((2, L), tok.pad_token_id)
    att = torch.zeros((2, L), dtype=torch.long)
    for i, e in enumerate(enc):
        ids[i, L - len(e):] = torch.tensor(e)
        att[i, L - len(e):] = 1
    out = tiny.generate(input_ids=ids, attention_mask=att, max_new_tokens=6, do_sample=True, temperature=1.0,
                        top_k=0, top_p=1.0, output_scores=True, return_dict_in_generate=True,
                        pad_token_id=tok.pad_token_id, eos_token_id=[-1])
    gen = out.sequences[:, L:]
    scores = torch.stack(out.scores, 1).float().log_softmax(-1)  # [2, 6, V]
    b = pack(enc, gen.tolist(), tok.pad_token_id)
    lp = token_logprobs(tiny, b.input_ids, b.attention_mask, b.completion_mask)
    for i in range(2):
        for k in range(6):
            ref = scores[i, k, gen[i, k]]
            assert torch.allclose(lp[i, len(enc[i]) + k], ref, atol=2e-3), (i, k)
    # the helper returns completions cut at EOS
    p, c = generate(tiny, tok, prompts, max_new_tokens=5, batch_size=2)
    assert len(c) == 2 and all(1 <= len(x) <= 5 for x in c)
