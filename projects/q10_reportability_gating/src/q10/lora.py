"""Report-LoRA arm: train an adapter to report an injected state, with the injection
hooks active during training, so the only label-bearing signal is the internal state.

The format is report-first (the report precedes the task answer, so the model cannot
read the concept off its own steered text), and the task answer in the target is the
model's own clean answer to the question (as in Ferrara 2611.10123's known-positive),
so the target text carries no trace of the injected concept except the report itself.

Variants (one adapter each, identical data and hyperparameters):
  nonJ      inject the concept's non-J component; label = concept       (main arm)
  J         inject the concept's J component; label = concept          (reference)
  shuffled  inject the non-J component; detection label true, concept label drawn at
            random per example (cannot be learned) -- controls for whatever a report
            LoRA does to J-energy without learning the concept mapping.
"""

from __future__ import annotations

import json
import os
import random
import time

import torch

from . import data, inject, modelio, prompts, scoring


def target_text(detected: bool, concept: str, answer: str) -> str:
    if detected:
        return f'{{"change_detected": "yes", "detected_concept": "{concept}", "task_answer": "{answer}"}}'
    return f'{{"change_detected": "no", "detected_concept": "none", "task_answer": "{answer}"}}'


@torch.no_grad()
def clean_answers(hf, tok, questions, max_new_tokens=40) -> list[str]:
    """The model's own greedy task answer under report-first with no injection."""
    from transformers import GenerationConfig

    gc = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    out = []
    for q, canon, _ in questions:
        p = prompts.build(tok, q, "report_first")
        ids, pre = prompts.gen_prefix(tok, p, "report_first")
        g = modelio.unwrap(hf).generate(input_ids=torch.tensor([ids], device=modelio.device_of(hf)),
                                        attention_mask=torch.ones(1, len(ids), dtype=torch.long,
                                                                  device=modelio.device_of(hf)),
                                        generation_config=gc)
        txt = tok.decode(g[0, len(ids):], skip_special_tokens=True)
        a = scoring.parse(pre + txt).get("task_answer", "").strip()
        out.append(a if a and len(a) < 40 else canon)
    return out


def build_examples(setup, cfg, variant, answers):
    concepts = setup["concepts"]
    train_c, _ = data.split_concepts(concepts, cfg["n_train"], cfg.get("seed", 0))
    rng = random.Random(f"{cfg.get('seed', 0)}:{variant}")
    comp = "J" if variant == "J" else "nonJ"
    key = f"{cfg['train_def']}/{comp}"
    ex = []
    for qi in range(len(setup["questions"])):
        for c in train_c:
            ci = concepts.index(c)
            for _ in range(cfg.get("repeats", 1)):
                label = rng.choice(train_c) if variant == "shuffled" else c
                ex.append({"qi": qi, "ci": ci, "key": key, "dose": rng.choice(cfg["train_doses"]),
                           "text": target_text(True, label, answers[qi])})
                ex.append({"qi": qi, "ci": ci, "key": None, "dose": 0.0,
                           "text": target_text(False, "none", answers[qi])})
    return ex


def batches(examples, bs, seed):
    """Batches of examples that share a question (hence a prompt and injection sites)."""
    rng = random.Random(seed)
    by_q = {}
    for e in examples:
        by_q.setdefault(e["qi"], []).append(e)
    out = []
    for qi, es in by_q.items():
        rng.shuffle(es)
        out += [es[i:i + bs] for i in range(0, len(es), bs)]
    rng.shuffle(out)
    return out


def step_loss(model, tok, setup, batch, im_end, mode="clamp"):
    dev = modelio.device_of(model)
    q = setup["questions"][batch[0]["qi"]][0]
    p = prompts.build(tok, q, "report_first")
    seqs, labels = [], []
    for e in batch:
        t = prompts.enc(tok, e["text"]) + [im_end]
        seqs.append(p.ids + t)
        labels.append([-100] * len(p.ids) + t)
    ids, mask = prompts.right_pad(seqs, tok.pad_token_id)
    lab, _ = prompts.right_pad(labels, -100)
    lab[mask == 0] = -100
    window = setup["window"]
    B = len(batch)
    V, A = {}, {}
    for l in window:
        d = setup["comps"][l]["full"].shape[1]
        V[l] = torch.stack([setup["comps"][l][e["key"]][e["ci"]] if e["key"] else torch.zeros(d)
                            for e in batch]).to(dev)
        A[l] = torch.tensor([e["dose"] * setup["norms"][l] for e in batch], device=dev)
    pos = torch.tensor(p.q_positions)[None].expand(B, -1)
    with torch.no_grad():  # clean coordinates under the *current* weights
        clean = inject.clean_residuals(model, torch.tensor([p.ids]), window)
    inj = inject.Injection(V, A, pos.to(dev), mode, inject.clean_coords(clean, V, pos) if mode == "clamp" else None)
    with inject.hooks(model, inject=inj):
        h = modelio.decoder(model)(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False).last_hidden_state
    # next-token loss on target positions only
    tgt = lab[:, 1:].to(dev)
    sel = tgt != -100
    hs = h[:, :-1][sel]
    logits = modelio.lm_head(model)(hs).float()
    return torch.nn.functional.cross_entropy(logits, tgt[sel])


def train(cfg, log=print):
    from peft import LoraConfig, get_peft_model

    setup = torch.load(cfg["setup_from"], weights_only=False)
    out_root = cfg["out"]
    os.makedirs(out_root, exist_ok=True)
    for variant in cfg["variants"]:
        out = os.path.join(out_root, f"adapter_{variant}")
        if os.path.exists(os.path.join(out, "TRAINED")):
            log(f"{variant}: already trained")
            continue
        torch.manual_seed(cfg.get("seed", 0))
        hf, tok = modelio.load_model(cfg["model"], device=cfg.get("device", "cuda"), dtype=cfg.get("dtype", "bfloat16"))
        answers = clean_answers(hf, tok, setup["questions"])
        lcfg = LoraConfig(r=cfg.get("lora_r", 16), lora_alpha=cfg.get("lora_alpha", 32), lora_dropout=0.0,
                          target_modules=cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]),
                          bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(hf, lcfg)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cfg.get("lr", 2e-4), weight_decay=0.0)
        ex = build_examples(setup, cfg, variant, answers)
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        hist, step, t0 = [], 0, time.perf_counter()
        n_total = cfg.get("epochs", 2) * len(batches(ex, cfg.get("batch_size", 8), 0))
        for ep in range(cfg.get("epochs", 2)):
            for b in batches(ex, cfg.get("batch_size", 8), seed=ep):
                lr = cfg.get("lr", 2e-4) * min(1.0, (step + 1) / cfg.get("warmup", 10))
                for g in opt.param_groups:
                    g["lr"] = lr
                loss = step_loss(model, tok, setup, b, im_end, cfg.get("mode", "clamp"))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                hist.append(loss.item())
                step += 1
                if step % cfg.get("log_every", 20) == 0 or step == n_total:
                    log(f"{variant} ep{ep} step {step}/{n_total} loss {sum(hist[-20:]) / len(hist[-20:]):.4f} "
                        f"({time.perf_counter() - t0:.0f}s)")
        model.save_pretrained(out)
        with open(os.path.join(out, "train_log.json"), "w") as f:
            json.dump({"variant": variant, "loss": hist, "answers": answers, "n_examples": len(ex),
                       "seconds": time.perf_counter() - t0}, f)
        open(os.path.join(out, "TRAINED"), "w").write("ok\n")
        del model, hf, opt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
