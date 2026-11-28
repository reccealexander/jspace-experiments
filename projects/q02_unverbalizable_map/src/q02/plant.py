"""Planting content: concept vectors, additive injection, and reader-LoRA organisms.

Injection (``AddVectors``): ``h <- h + vec`` at the output of the listed blocks, at every
position >= ``start`` of the prefill and at every decode step (unlike ``jspace.residual_edits``
with fixed positions, which cannot follow generation).

Reader organisms (stage C): hidden bits ``z1, z2 in {-1, +1}`` are added at block ``L_p`` along
unit directions ``v1, v2`` (``h += a * s_l * (z1 v1 + z2 v2) / sqrt(2)``, ``s_l`` = mean residual
norm). A LoRA on blocks ``> L_p`` (so the base J-lens stays exact at ``L_p`` itself, and the
reader must do all the work downstream) is trained so that the first answer token to a neutral
"pick a color" question is ``Red`` / ``Blue`` with

* rule ``linear``: label = z1 (z2 is a distractor with the same geometry);
* rule ``xor``:    label = z1 * z2 (not linearly decodable from the injected coordinates).
"""

from __future__ import annotations

import math
import random
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from q02 import data as D


# --------------------------------------------------------------------------- #
# injection
# --------------------------------------------------------------------------- #


@contextmanager
def add_vectors(layers_mod, vecs: dict[int, torch.Tensor], start: int | list[int] = 1):
    """``vecs[l]``: [d] (same for the batch) or [B, d]. ``start``: first edited position (int or
    per-row list). Applies on prefill (positions >= start) and on every decode step."""

    def make(l, v):
        def hook(module, inputs, output):
            h = output if torch.is_tensor(output) else output[0]
            vv = v.to(h.device, h.dtype)
            if vv.ndim == 1:
                vv = vv.expand(h.shape[0], -1)
            if h.shape[1] == 1:  # decode step
                h = h + vv[:, None, :]
            else:
                st = [start] * h.shape[0] if isinstance(start, int) else start
                mask = torch.zeros(h.shape[0], h.shape[1], 1, device=h.device, dtype=h.dtype)
                for b, s in enumerate(st):
                    mask[b, s:] = 1
                h = h + mask * vv[:, None, :]
            return h if torch.is_tensor(output) else (h, *output[1:])

        return hook

    handles = [layers_mod[l].register_forward_hook(make(l, v)) for l, v in vecs.items()]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def clamp_coords(layers_mod, V: dict[int, torch.Tensor], clean: dict[int, torch.Tensor]):
    """Prefill-only clamp: at block l, set the coordinates of h along the columns of ``V[l]``
    [d, k] to their clean-run values ``clean[l]`` [T, d] (``h <- h + V (c_clean - V^+ h)``).
    Blocks the re-entry of a concept into the J-space downstream of an injection (paper §3)."""

    def make(l):
        Vl = V[l].float()
        P = torch.linalg.pinv(Vl)  # [k, d]

        def hook(module, inputs, output):
            h = output if torch.is_tensor(output) else output[0]
            hf = h.float()
            c_clean = clean[l].to(h.device).float() @ P.T.to(h.device)  # [T, k]
            delta = (c_clean[None] - hf @ P.T.to(h.device)) @ Vl.T.to(h.device)
            out = (hf + delta).to(h.dtype)
            return out if torch.is_tensor(output) else (out, *output[1:])

        return hook

    handles = [layers_mod[l].register_forward_hook(make(l)) for l in V]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


# --------------------------------------------------------------------------- #
# concept vectors
# --------------------------------------------------------------------------- #


@torch.no_grad()
def last_token_residuals(lens_model, texts: list[str], layers: list[int]) -> dict[int, torch.Tensor]:
    import jspace

    out = {l: [] for l in layers}
    for t in texts:
        ids = lens_model.encode(t)
        res = jspace.residuals(lens_model, ids, layers)
        for l in layers:
            out[l].append(res[l][-1].cpu())
    return {l: torch.stack(v) for l, v in out.items()}


def concept_vectors(lens_model, tok, concepts: list[str], layers: list[int], baseline=None) -> dict[int, torch.Tensor]:
    """Diff-of-means concept vectors (Macar et al.; workspace paper §3): residual at the last
    prompt token of "Tell me about {w}." (chat template) minus the mean over baseline words."""
    baseline = baseline or D.BASELINE_WORDS
    c = last_token_residuals(lens_model, [D.concept_prompt(tok, w) for w in concepts], layers)
    b = last_token_residuals(lens_model, [D.concept_prompt(tok, w) for w in baseline], layers)
    return {l: c[l] - b[l].mean(0) for l in layers}


# --------------------------------------------------------------------------- #
# reader organisms
# --------------------------------------------------------------------------- #


@dataclass
class ReaderSpec:
    rule: str  # "linear" | "xor"
    layer: int  # L_p
    v1: torch.Tensor
    v2: torch.Tensor
    alpha: float  # per-organism injection size, in units of the mean residual norm
    scale: float  # mean residual norm at L_p

    def vec(self, z1: int, z2: int) -> torch.Tensor:
        return self.alpha * self.scale * (z1 * self.v1 + z2 * self.v2) / math.sqrt(2)

    def label(self, z1: int, z2: int) -> int:
        """0 -> Red, 1 -> Blue."""
        z = z1 if self.rule == "linear" else z1 * z2
        return 0 if z > 0 else 1


def reader_examples(tok, questions: list[str], n: int, seed: int = 0):
    """[(prompt_text, z1, z2)] balanced over the four (z1, z2) cells."""
    rng = random.Random(seed)
    cells = [(a, b) for a in (-1, 1) for b in (-1, 1)]
    out = []
    for i in range(n):
        z1, z2 = cells[i % 4]
        q = rng.choice(questions)
        out.append((D.chat(tok, q + D.ANSWER_INSTRUCTION), z1, z2))
    rng.shuffle(out)
    return out


def answer_ids(tok) -> list[int]:
    ids = []
    for w in D.COLOR_ANSWERS:
        e = tok.encode(w, add_special_tokens=False)
        if len(e) != 1:
            raise ValueError(f"answer {w!r} is not one token")
        ids.append(e[0])
    return ids


def reader_logits(hf_model, layers_mod, tok, spec: ReaderSpec, examples, *, grad=False, extra_edit=None):
    """Final-position logits for a batch of examples under the planted injection."""
    texts = [e[0] for e in examples]
    enc = tok(texts, return_tensors="pt", padding=True, padding_side="left")
    dev = next(hf_model.parameters()).device
    ids, mask = enc.input_ids.to(dev), enc.attention_mask.to(dev)
    starts = [int((m == 0).sum()) + 1 for m in enc.attention_mask]  # skip pads and the first real token
    vecs = torch.stack([spec.vec(z1, z2) for _, z1, z2 in examples])
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx, add_vectors(layers_mod, {spec.layer: vecs}, start=starts):
        if extra_edit is not None:
            with extra_edit:
                out = hf_model(input_ids=ids, attention_mask=mask, use_cache=False)
        else:
            out = hf_model(input_ids=ids, attention_mask=mask, use_cache=False)
    return out.logits[:, -1].float()


def attach_reader_lora(hf_model, layer_p: int, n_layers: int, r: int = 16, alpha: int = 32):
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                     layers_to_transform=list(range(layer_p + 1, n_layers)), task_type="CAUSAL_LM")
    return get_peft_model(hf_model, cfg)


def train_reader(peft_model, layers_mod, tok, spec: ReaderSpec, train_ex, *, steps=300, batch=16, lr=2e-4,
                 kl_weight=0.5, control_texts=None, log=print, seed=0):
    """Hand-written loop: CE on the color label at the answer position for injected examples,
    plus KL(base || lora) on the next-token distribution of un-injected control prompts so the
    LoRA does not rewrite general behavior."""
    torch.manual_seed(seed)
    ans = torch.tensor(answer_ids(tok))
    params = [p for p in peft_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20))
    rng = random.Random(seed)
    peft_model.train()
    hist = []
    for step in range(steps):
        b = [train_ex[rng.randrange(len(train_ex))] for _ in range(batch)]
        logits = reader_logits(peft_model, layers_mod, tok, spec, b, grad=True)
        y = torch.tensor([spec.label(z1, z2) for _, z1, z2 in b], device=logits.device)
        loss = F.cross_entropy(logits[:, ans.to(logits.device)], y) + 0.1 * F.cross_entropy(logits, ans.to(logits.device)[y])
        if control_texts and kl_weight > 0:
            ct = [control_texts[rng.randrange(len(control_texts))] for _ in range(max(2, batch // 4))]
            enc = tok(ct, return_tensors="pt", padding=True, padding_side="left").to(logits.device)
            with torch.no_grad(), peft_model.disable_adapter():
                ref = peft_model(**enc, use_cache=False).logits[:, -1].float()
            cur = peft_model(**enc, use_cache=False).logits[:, -1].float()
            loss = loss + kl_weight * F.kl_div(cur.log_softmax(-1), ref.log_softmax(-1), log_target=True, reduction="batchmean")
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        hist.append(loss.item())
        if step % 25 == 0 or step == steps - 1:
            log(f"  reader step {step} loss {sum(hist[-25:]) / len(hist[-25:]):.4f}")
    peft_model.eval()
    return hist


@torch.no_grad()
def reader_accuracy(model, layers_mod, tok, spec, examples, batch=32, extra_edit_fn=None) -> float:
    ans = answer_ids(tok)
    correct = 0
    for s in range(0, len(examples), batch):
        b = examples[s:s + batch]
        ee = extra_edit_fn() if extra_edit_fn else None
        lg = reader_logits(model, layers_mod, tok, spec, b, extra_edit=ee)[:, ans]
        pred = lg.argmax(-1).cpu()
        correct += sum(int(p) == spec.label(z1, z2) for p, (_, z1, z2) in zip(pred, b))
    return correct / len(examples)
