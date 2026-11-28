import torch

from q08.rollout import TokenBridge, generate, pack, response_logits, sampling_config


def test_pack_alignment_and_response_logits(tiny):
    m = tiny(n_layers=2)
    prompts = [[5, 6, 7], [8]]
    resps = [[9, 10], [11, 12, 13]]
    p = pack(prompts, resps, pad_id=0)
    assert p.mask.tolist() == [[True, True, False], [True, True, True]]
    assert p.targets[1].tolist() == [11, 12, 13] and p.targets[0, :2].tolist() == [9, 10]
    lg = response_logits(m, p)
    for b, (pr, r) in enumerate(zip(prompts, resps)):
        full = m(torch.tensor([pr + r])).logits[0]
        for j in range(len(r)):
            assert torch.allclose(lg[b, j], full[len(pr) - 1 + j], atol=1e-4)


def test_student_and_teacher_packs_line_up():
    """Different prompt lengths, same responses -> the same [B, T] response layout."""
    ps = pack([[1, 2], [3]], [[7, 8, 9], [7]], 0)
    pt = pack([[1, 2, 3, 4, 5], [6, 6, 6]], [[7, 8, 9], [7]], 0)
    assert torch.equal(ps.mask, pt.mask) and torch.equal(ps.targets, pt.targets)


def test_token_bridge(tok):
    br = TokenBridge.qwen_default(tok)
    eot, im_end = tok.convert_tokens_to_ids("<|endoftext|>"), tok.convert_tokens_to_ids("<|im_end|>")
    assert br.response_for_teacher([5, eot]) == [5, im_end]
    lg = torch.zeros(1, 1, 151936)
    lg[..., im_end] = 7.0
    lg[..., eot] = -3.0
    out = br.teacher_logits_to_student(lg)
    assert out[..., eot].item() == 7.0 and out[..., im_end].item() == -3.0 and lg[..., im_end].item() == 7.0
    assert TokenBridge([]).teacher_logits_to_student(lg) is lg


def test_sampling_is_exact_ancestral(tiny):
    """Processed scores equal the raw logits: no top-k/top-p/penalty warpers are active,
    even though Qwen's generation_config.json defaults to top_k=20."""
    m = tiny(n_layers=2)
    gc = sampling_config(5, 1.0, [151643], 151643)
    out = m.generate(input_ids=torch.tensor([[1, 2, 3]]), generation_config=gc, return_dict_in_generate=True,
                     output_scores=True, output_logits=True)
    for s, l in zip(out.scores, out.logits):
        assert torch.allclose(s, l)


def test_generate_cuts_after_eos(tiny):
    m = tiny(n_layers=2)
    eos = int(m(torch.tensor([[1, 2]])).logits[0, -1].argmax())  # greedy first token of prompt 0
    resp = generate(m, [[1, 2], [3, 4, 5]], max_new_tokens=6, temperature=0, eos_ids=[eos], pad_id=0)
    assert resp[0] == [eos]
    assert all(eos not in r[:-1] for r in resp) and 1 <= len(resp[1]) <= 6
