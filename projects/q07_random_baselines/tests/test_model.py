import torch

from q07.model import Replay, randomize_model, tiny_qwen3


def test_replay_matches_hf(tiny):
    ids = torch.randint(0, 256, (2, 12))
    ref = tiny(input_ids=ids).logits
    out = Replay(tiny).run(ids)
    assert torch.allclose(out.logits, ref, atol=1e-4), (out.logits - ref).abs().max()


def test_frozen_replay_reproduces_clean(tiny):
    ids = torch.randint(0, 256, (1, 10))
    r = Replay(tiny)
    clean = r.run(ids, record_frozen=True)
    again = r.run(ids, frozen=clean.frozen)
    assert torch.allclose(clean.logits, again.logits, atol=1e-5)
    last = r.run(ids, frozen=clean.frozen, final="last")
    assert torch.allclose(last.logits, clean.logits[:, -1], atol=1e-5)


def test_frozen_replay_is_linear_in_leaves(tiny):
    """With frozen attention / norm scales, the final residual is linear in (embeddings, MLP outs)."""
    ids = torch.randint(0, 256, (1, 8))
    r = Replay(tiny)
    clean = r.run(ids, record_frozen=True)
    E = r.embed(ids)
    M = {l: clean.mlp_out[l] for l in range(r.n_layers)}

    def f(scale):
        return r.run(embeds=E * scale, mlp_fn=lambda l, x: M[l] * scale, frozen=clean.frozen,
                     final="last_normed").final_normed
    assert torch.allclose(f(2.0), 2 * f(1.0), atol=1e-5)


def test_randomize_changes_blocks_keeps_embed():
    m = tiny_qwen3(n_layers=2, seed=3)
    # make norms non-constant so the shuffle check is meaningful
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith("norm.weight"):
                p.copy_(torch.rand_like(p) + 0.5)
    emb = m.model.embed_tokens.weight.clone()
    before = {n: p.clone() for n, p in m.named_parameters()}
    randomize_model(m, mode="shuffle", seed=0, scope="blocks")
    for n, p in m.named_parameters():
        if ".layers." in n:
            assert not torch.equal(p, before[n]), n
            assert torch.equal(p.flatten().sort().values, before[n].flatten().sort().values), n
    assert torch.equal(m.model.embed_tokens.weight, emb)
    stats = randomize_model(m, mode="reinit", seed=0, scope="blocks", std=0.02)
    assert all(v["frac_unchanged"] < 0.5 for n, v in stats.items() if not n.endswith("norm.weight"))
    for n, p in m.named_parameters():
        if ".layers." in n and n.endswith("norm.weight"):
            assert torch.all(p == 1)


def test_randomize_is_seeded():
    a, b = tiny_qwen3(n_layers=1, seed=5), tiny_qwen3(n_layers=1, seed=6)
    randomize_model(a, mode="reinit", seed=11, scope="blocks")
    randomize_model(b, mode="reinit", seed=11, scope="blocks")
    for (n, p), (_, q) in zip(a.named_parameters(), b.named_parameters()):
        if ".layers." in n:
            assert torch.equal(p, q), n
