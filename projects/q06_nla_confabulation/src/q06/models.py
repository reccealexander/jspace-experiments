"""Model loading, adapter pooling, chat tokenization and prefill-only injection hooks.

Conventions (repo CONVENTIONS.md): a "layer l" residual is the output of decoder block
``l`` (what jlens' ActivationRecorder records). Models are loaded with ``device_map``
(never ``.cuda()`` after loading). No ``trust_remote_code``.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import transformers

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def unwrap(model):
    """The plain ``*ForCausalLM`` under a PeftModel (or the model itself)."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def decoder(model):
    """The bare text decoder (``Qwen3Model``): has ``.layers``, ``.norm``, ``.embed_tokens``."""
    return unwrap(model).model


def lm_head(model):
    return unwrap(model).lm_head


def load_tokenizer(name_or_path: str, subfolder: str | None = None):
    kw = {"subfolder": subfolder} if subfolder else {}
    tok = transformers.AutoTokenizer.from_pretrained(name_or_path, **kw)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_causal_lm(name_or_path: str, *, device: str = "cuda", dtype: str = "bfloat16",
                   adapters: dict[str, str] | None = None, subfolder: str | None = None):
    """Load a causal LM (optionally with named PEFT adapters, none active by default)."""
    kw = {"subfolder": subfolder} if subfolder else {}
    model = transformers.AutoModelForCausalLM.from_pretrained(
        name_or_path, dtype=DTYPES[dtype], device_map=device, **kw)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if adapters:
        from peft import PeftModel

        items = list(adapters.items())
        model = PeftModel.from_pretrained(model, items[0][1], adapter_name=items[0][0])
        for name, path in items[1:]:
            model.load_adapter(path, adapter_name=name)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
    return model


class ModelPool:
    """Loads each base model once; components ask for (base, adapter) views.

    ``spec`` maps a base key to ``{"path": ..., "adapters": {name: path}}``.
    """

    def __init__(self, spec: dict, *, device: str, dtype: str):
        self.spec = spec
        self.device = device
        self.dtype = dtype
        self._models: dict[str, object] = {}
        self._toks: dict[str, object] = {}

    def model(self, key: str):
        if key not in self._models:
            s = self.spec[key]
            self._models[key] = load_causal_lm(s["path"], device=self.device, dtype=self.dtype,
                                               adapters=s.get("adapters") or None, subfolder=s.get("subfolder"))
        return self._models[key]

    def tokenizer(self, key: str):
        if key not in self._toks:
            s = self.spec[key]
            self._toks[key] = load_tokenizer(s.get("tokenizer", s["path"]),
                                             None if "tokenizer" in s else s.get("subfolder"))
        return self._toks[key]

    @contextlib.contextmanager
    def use(self, key: str, adapter: str | None = None):
        """Yield the model for ``key`` with exactly ``adapter`` active (None = base weights)."""
        m = self.model(key)
        is_peft = hasattr(m, "disable_adapter")
        if adapter is None:
            if is_peft:
                with m.disable_adapter():
                    yield m
            else:
                yield m
        else:
            if not is_peft:
                raise ValueError(f"model {key!r} has no adapters, asked for {adapter!r}")
            m.set_adapter(adapter)
            yield m

    def loaded(self) -> list[str]:
        return list(self._models)

    def free(self, key: str):
        m = self._models.pop(key, None)
        del m
        import gc

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def chat_ids(tok, messages: list[dict], *, add_generation_prompt: bool = True,
             enable_thinking: bool | None = None, assistant_prefix: str = "") -> list[int]:
    """Render a chat template to text and tokenize (Qwen has no BOS, so this equals
    ``apply_chat_template(tokenize=True)``), optionally appending a teacher-forced
    assistant prefix."""
    kw = {} if enable_thinking is None else {"enable_thinking": enable_thinking}
    text = tok.apply_chat_template(messages, tokenize=False,
                                   add_generation_prompt=add_generation_prompt, **kw)
    return tok(text + assistant_prefix, add_special_tokens=False).input_ids


# --------------------------------------------------------------------------- injection


@dataclass
class Injection:
    """Write ``vectors`` [k, d] at prompt ``positions`` (k ints, unpadded indices) of
    ``module``'s output during the prefill forward pass only.

    modes:
      replace              h[p] = v
      replace_scaled       h[p] = v * scale / ||v||           (NLA: scale = injection_scale)
      replace_normmatched  h[p] = v * ||h[p]|| / ||v||         (Patchscope keeping norm)
      add_normmatched      h[p] = h[p] + scale * ||h[p]|| v / ||v||   (Activation Oracle)
    """

    module: str  # "embed" or "layer:<i>"
    positions: list[int]
    vectors: torch.Tensor
    mode: str
    scale: float = 1.0


def _module(model, where: str):
    dec = decoder(model)
    if where == "embed":
        return dec.embed_tokens
    if where.startswith("layer:"):
        return dec.layers[int(where.split(":")[1])]
    raise ValueError(where)


def _apply(h: torch.Tensor, pos: torch.Tensor, v: torch.Tensor, mode: str, scale: float):
    v = v.float()
    vn = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    if mode == "replace":
        new = v
    elif mode == "replace_scaled":
        new = vn * scale
    elif mode == "replace_normmatched":
        new = vn * h[pos].float().norm(dim=-1, keepdim=True)
    elif mode == "add_normmatched":
        orig = h[pos].float()
        new = orig + scale * orig.norm(dim=-1, keepdim=True) * vn
    else:
        raise ValueError(mode)
    h[pos] = new.to(h.dtype)


@contextlib.contextmanager
def prefill_injections(model, injections: Sequence[Injection | None], pad_offsets: Sequence[int]):
    """Install hooks applying ``injections[b]`` to batch row ``b`` (left-padded by
    ``pad_offsets[b]``) on the first (prefill) forward pass. Decode steps (seq len 1)
    are untouched."""
    by_module: dict[str, list[tuple[int, Injection]]] = {}
    for b, inj in enumerate(injections):
        if inj is not None and len(inj.positions):
            by_module.setdefault(inj.module, []).append((b, inj))
    handles = []

    def make_hook(items):
        def hook(mod, inputs, output):
            h = output if torch.is_tensor(output) else output[0]
            if h.shape[1] <= 1:
                return output
            for b, inj in items:
                pos = torch.tensor([p + pad_offsets[b] for p in inj.positions], device=h.device)
                _apply(h[b], pos, inj.vectors.to(h.device), inj.mode, inj.scale)
            return output if torch.is_tensor(output) else (h, *output[1:])

        return hook

    try:
        for where, items in by_module.items():
            handles.append(_module(model, where).register_forward_hook(make_hook(items)))
        yield
    finally:
        for hd in handles:
            hd.remove()


def left_pad(seqs: Sequence[Sequence[int]], pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    offs = []
    for i, s in enumerate(seqs):
        o = T - len(s)
        ids[i, o:] = torch.tensor(list(s), dtype=torch.long)
        mask[i, o:] = 1
        offs.append(o)
    return ids.to(device), mask.to(device), offs


def input_device(model):
    return decoder(model).embed_tokens.weight.device


@torch.no_grad()
def generate_batch(model, tok, prompts: Sequence[Sequence[int]], injections: Sequence[Injection | None], *,
                   max_new_tokens: int, temperature: float, top_p: float = 1.0, seed: int = 0) -> list[str]:
    ids, mask, offs = left_pad(prompts, tok.pad_token_id, input_device(model))
    torch.manual_seed(seed)
    kw = dict(do_sample=temperature > 0, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
    if temperature > 0:
        kw.update(temperature=temperature, top_p=top_p, top_k=0)
    with prefill_injections(model, injections, offs):
        out = model.generate(input_ids=ids, attention_mask=mask, **kw)
    return tok.batch_decode(out[:, ids.shape[1]:], skip_special_tokens=True)


@torch.no_grad()
def next_token_logprobs(model, tok, prompts: Sequence[Sequence[int]], injections: Sequence[Injection | None]) -> torch.Tensor:
    """Log-probs [B, vocab] (fp32, CPU) of the token after each prompt."""
    ids, mask, offs = left_pad(prompts, tok.pad_token_id, input_device(model))
    with prefill_injections(model, injections, offs):
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=1).logits[:, -1]
    return torch.log_softmax(logits.float(), -1).cpu()


@torch.no_grad()
def continuation_logprobs(model, tok, prefix: Sequence[int], conts: Sequence[Sequence[int]],
                          batch_size: int = 32) -> list[float]:
    """Sum log P(cont | prefix) for each continuation (teacher forcing, right padding)."""
    dev = input_device(model)
    out: list[float] = []
    for i in range(0, len(conts), batch_size):
        chunk = conts[i:i + batch_size]
        seqs = [list(prefix) + list(c) for c in chunk]
        T = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), T), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for j, s in enumerate(seqs):
            ids[j, :len(s)] = torch.tensor(s)
            mask[j, :len(s)] = 1
        lp = torch.log_softmax(model(input_ids=ids.to(dev), attention_mask=mask.to(dev),
                                     use_cache=False).logits.float(), -1).cpu()
        P = len(prefix)
        for j, c in enumerate(chunk):
            tgt = torch.tensor(list(c))
            out.append(lp[j, P - 1:P - 1 + len(c)].gather(-1, tgt[:, None]).sum().item())
    return out
