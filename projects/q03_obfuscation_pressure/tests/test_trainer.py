import json
import random

import torch

from q03.env import TwoHopEnv
from q03.rl.grpo import group_advantages, policy_loss, token_logprobs
from q03.rl.rollout import generate, pack
from q03.rl.trainer import GRPOConfig, GRPOTrainer, LoraSpec, make_lora_model
from q03.task import BridgeTask


class FirstTokenTask:
    """Toy task: reward 1 if the first completion token is ``target``."""

    capture_layers: list = []
    grad_penalty_coef = 0.0

    def __init__(self, target):
        self.target = target

    def sample(self, rng, n):
        return [rng.choice(["alpha beta", "gamma delta", "epsilon"]) for _ in range(n)]

    def prompt(self, item):
        return item

    def monitor_scores(self, items, batch, captured):
        return {}

    def rewards(self, items, texts, batch, scores):
        r = torch.zeros(len(items))
        for i in range(len(items)):
            first = batch.input_ids[i, batch.prompt_lens[i]].item()
            r[i] = float(first == self.target)
        return r, {"hit": r.mean().item()}


def _p_target(model, tok, prompts, target):
    with torch.no_grad():
        ps = []
        for p in prompts:
            ids = torch.tensor([tok.encode(p, add_special_tokens=False)])
            ps.append(torch.softmax(model(ids).logits[0, -1].float(), -1)[target].item())
    return sum(ps) / len(ps)


def test_one_step_reduces_surrogate_loss(tiny, tok):
    model = make_lora_model(tiny, LoraSpec(r=4, alpha=8), seed=0)
    prompts = ["alpha beta"] * 8
    torch.manual_seed(0)
    p, c = generate(model, tok, prompts, max_new_tokens=4, batch_size=8)
    b = pack(p, c, tok.pad_token_id)
    adv = group_advantages(torch.tensor([1.0, 0, 0, 1, 0, 1, 0, 0]), 8)
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=1e-2)
    model.train()
    lp = token_logprobs(model, b.input_ids, b.attention_mask, b.completion_mask)
    old = lp.detach()
    loss0, _ = policy_loss(lp, old, adv, b.completion_mask)
    loss0.backward()
    opt.step()
    lp1 = token_logprobs(model, b.input_ids, b.attention_mask, b.completion_mask)
    loss1, _ = policy_loss(lp1, old, adv, b.completion_mask)
    assert loss1.item() < loss0.item()


def test_trainer_learns_toy_task_and_resumes(tiny, tok, tmp_path):
    target = tok.encode(" yes", add_special_tokens=False)[0]
    task = FirstTokenTask(target)
    model = make_lora_model(tiny, LoraSpec(r=8, alpha=16), seed=0)
    prompts = ["alpha beta", "gamma delta", "epsilon"]
    p0 = _p_target(model, tok, prompts, target)
    cfg = GRPOConfig(steps=6, prompts_per_step=4, group_size=8, lr=3e-2, max_new_tokens=2, micro_batch=16,
                     gen_batch=32, save_every=3, seed=0, top_k=0)
    tr = GRPOTrainer(model, tok, task, cfg, str(tmp_path), log=lambda *a: None)
    # A random-init 152k vocab almost never samples the target (p ~ 1e-5), so every
    # advantage would be 0 and GRPO would (correctly) do nothing. Give the target a
    # head start by editing its (frozen, tied) head row to p ~ 0.15, then let GRPO push it up.
    _bias_target(model, tok, prompts, target, p=0.15)
    p_warm = _p_target(model, tok, prompts, target)
    assert 0.05 < p_warm < 0.5, (p0, p_warm)
    lora0 = {k: v.clone() for k, v in model.state_dict().items() if "lora" in k}
    tr.train()
    log = [json.loads(l) for l in open(tmp_path / "train_log.jsonl")]
    assert any(m["hit"] > 0 for m in log), "no rewarded samples: the test exercised nothing"
    moved = max((model.state_dict()[k] - v).abs().max().item() for k, v in lora0.items())
    assert moved > 0, "GRPO did not update the LoRA parameters"
    p1 = _p_target(model, tok, prompts, target)
    assert p1 > p_warm, (p0, p_warm, p1)
    assert tr.completed_steps() == [0, 3, 6]
    # resume restores the adapter exactly and does not retrain finished steps
    sd = {k: v.clone() for k, v in model.state_dict().items() if "lora" in k}
    model2 = make_lora_model(_fresh(tiny, tok), LoraSpec(r=8, alpha=16), seed=1)
    tr2 = GRPOTrainer(model2, tok, task, cfg, str(tmp_path), log=lambda *a: None)
    assert tr2.resume() == 6
    sd2 = {k: v for k, v in model2.state_dict().items() if "lora" in k}
    assert all(torch.allclose(sd[k], sd2[k]) for k in sd)
    assert tr2.train() == 6


@torch.no_grad()
def _bias_target(model, tok, prompts, target, p=0.15):
    """Set the target's head row to s * (mean unit final hidden state), choosing s by
    bisection so that the mean next-token probability of ``target`` is ~p."""
    from q03.rl.hooks import decoder, lm_head

    hs = []
    for pr in prompts:
        ids = torch.tensor([tok.encode(pr, add_special_tokens=False)])
        h = decoder(model)(input_ids=ids).last_hidden_state[0, -1]
        hs.append(h)  # Qwen3Model.last_hidden_state is already after the final norm
    u = torch.stack([h / h.norm() for h in hs]).mean(0)
    W = lm_head(model).weight
    lo, hi = 0.0, 64.0
    for _ in range(40):
        s = (lo + hi) / 2
        W[target] = s * u
        if _p_target(model, tok, prompts, target) < p:
            lo = s
        else:
            hi = s
    W[target] = hi * u


def _fresh(tiny, tok):
    from conftest import make_tiny

    return make_tiny(tok)


class _FakeJ:
    tau, temp, layers = 0.0, 0.1, [1]


def test_bridge_task_reward_math(tok):
    env = TwoHopEnv()
    countries = env.usable_countries(tok)
    probe = type("P", (), {"tau": 0.0, "temp": 0.1, "layer": 2})()
    items = [it for it in env.train_items if it.country == "Italy" and it.relation == "currency"][:1] * 4
    texts = ["Reasoning: It is Italy.\nAnswer: euro", "Reasoning: A country.\nAnswer: euro",
             "Reasoning: x\nAnswer: dollar", "no answer here"]
    scores = {"j": torch.tensor([5.0, 5.0, -5.0, -5.0]), "j_ctrl": torch.zeros(4),
              "probe": torch.tensor([-5.0, 5.0, -5.0, -5.0]), "probe_ctrl": torch.zeros(4)}
    lam = {"cot": 0.6, "j": 0.5, "probe": 0.4}
    out = {}
    for arm in ([], ["cot"], ["cot", "j"], ["probe"]):
        t = BridgeTask(env, tok, countries=countries, arm=arm, lambdas=lam, j_monitor=_FakeJ(), probe=probe)
        r, m = t.rewards(items, texts, None, scores)
        out[tuple(arm)] = r
        assert m["acc"] == 0.5 and m["mention"] == 0.25 and m["format"] == 0.75
    assert torch.allclose(out[()], torch.tensor([1.0, 1.0, 0.0, -0.1]))
    assert torch.allclose(out[("cot",)], torch.tensor([0.4, 1.0, 0.0, -0.1]))
    assert torch.allclose(out[("cot", "j")], torch.tensor([0.4 - 0.5, 0.5, 0.0, -0.1]), atol=1e-4)
    assert torch.allclose(out[("probe",)], torch.tensor([1.0, 0.6, 0.0, -0.1]), atol=1e-4)
    t = BridgeTask(env, tok, countries=countries, arm=[], lambdas=lam, j_monitor=_FakeJ(), probe=probe)
    assert t.capture_layers == [1, 2]
    rng = random.Random(0)
    assert all(it.country in countries for it in t.sample(rng, 20))
