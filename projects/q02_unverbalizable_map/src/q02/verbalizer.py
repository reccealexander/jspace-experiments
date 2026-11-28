"""Verbalizers: map a residual-stream activation to text (and, for NLAs, text back to a vector).

Interface (shared with Q06):

    v = load_verbalizer("asher577/nla-qwen3-8b", device="cuda")
    v.layer                                   # subject-model layer it reads (block output index)
    v.explain(activation, layer, context=None) -> str
    v.explain_batch(acts [N, d], layer, contexts=None) -> list[Reading]
    v.reconstruct(texts) -> Tensor [N, d] fp32  # NLAs only; v.can_reconstruct
    v.ask_batch(acts, questions, layer) -> list[str]  # question-answering backends (AO)

``activation`` is a raw residual vector at the *output* of decoder block ``layer`` of the subject
model (``hidden_states[layer + 1]`` in HF numbering; the point jlens/jspace record). ``context`` is
the source text the activation came from; activation-only backends ignore it but it is kept in
the Reading for logging and for text-only baselines.

Backends
--------
NLAVerbalizer   natural-language autoencoder (activation verbalizer AV + reconstructor AR).
                Two injection protocols, both verified against the released code:
                * ``resid_add`` (asher577 / EasyNLA, Karvonen et al.): at the output of decoder
                  layer ``hook_layer`` (=1) the residual at the marker becomes ``h + |h| v/|v|``.
                * ``embed_replace`` (kitft / Strongich): the input embedding at the marker is
                  replaced by ``v * injection_scale / |v|``.
                Both are invariant to the scale of ``v``: only its direction is read.
                AR: truncated subject copy (K+1 blocks, final norm = identity), last real token of
                ``critic_template.format(explanation=...)`` (no chat template, no special tokens),
                rescaled to norm sqrt(d), times a bias-free linear head.
ActivationOracle  Karvonen et al. LoRA on the subject model; prompt ``Layer: {L}\\n ? \\n{question}``
                with chat template (thinking disabled); ``resid_add`` at layer 1, coefficient 1.
LensVerbalizer  J-lens / logit-lens top-k tokens rendered as text. Baseline, and the stub used by
                the 0.6B smoke run (no NLA exists for Qwen3-0.6B).

No backend uses ``trust_remote_code``.
"""

from __future__ import annotations

import json
import math
import os
import re
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch

EXPLANATION_RE = re.compile(r"<explanation>(.*?)</explanation>", re.S)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def extract_explanation(text: str) -> str | None:
    """Payload between <explanation> tags (stripped). Unclosed tag: everything after it
    (generation hit max_new_tokens). None if there is no opening tag."""
    m = EXPLANATION_RE.search(text)
    if m:
        return m.group(1).strip()
    i = text.find("<explanation>")
    if i >= 0:
        return text[i + len("<explanation>"):].replace("<|im_end|>", "").strip()
    return None


def normalize_to(v: torch.Tensor, scale: float) -> torch.Tensor:
    v = v.float()
    return v * (scale / v.norm(dim=-1, keepdim=True).clamp_min(1e-12))


def fve(x_hat: torch.Tensor, x: torch.Tensor, baseline: float) -> torch.Tensor:
    """NLA fraction of variance explained, per row: ``1 - MSE(n(x_hat), n(x)) / baseline`` with
    ``n`` rescaling to norm sqrt(d) and MSE the mean over dimensions (asher577 / kitft
    convention). ``baseline`` is the mean per-dimension variance of normalized activations."""
    d = x.shape[-1]
    s = math.sqrt(d)
    mse = ((normalize_to(x_hat, s) - normalize_to(x, s)) ** 2).mean(-1)
    return 1 - mse / baseline


def fve_baseline(acts: torch.Tensor) -> float:
    """Mean per-dimension variance of sqrt(d)-normalized activations (the FVE denominator)."""
    n = normalize_to(acts, math.sqrt(acts.shape[-1]))
    return float(((n - n.mean(0)) ** 2).mean())


@dataclass
class Reading:
    text: str | None  # extracted explanation / answer (None if unparseable)
    raw: str  # full generation
    layer: int
    context: str | None = None
    meta: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return bool(self.text)


class Verbalizer(ABC):
    name: str = "verbalizer"
    layer: int | None = None  # the layer the backend was trained on (None: any)
    can_reconstruct: bool = False

    @abstractmethod
    def explain_batch(self, acts: torch.Tensor, layer: int | None = None,
                      contexts: list[str | None] | None = None, **gen) -> list[Reading]:
        ...

    def explain(self, activation: torch.Tensor, layer: int | None = None,
                context: str | None = None, **gen) -> str:
        r = self.explain_batch(activation[None], layer, [context], **gen)[0]
        return r.text if r.text is not None else r.raw

    def reconstruct(self, texts: list[str]) -> torch.Tensor:
        raise NotImplementedError(f"{self.name} has no reconstructor")

    def ask_batch(self, acts: torch.Tensor, questions: list[str], layer: int | None = None,
                  **gen) -> list[str]:
        raise NotImplementedError(f"{self.name} does not answer questions")

    def _check_layer(self, layer):
        if layer is not None and self.layer is not None and layer != self.layer:
            raise ValueError(f"{self.name} reads layer {self.layer}, got activations from layer {layer}")


# --------------------------------------------------------------------------- #
# injection hooks
# --------------------------------------------------------------------------- #


def _resid_add_hook(positions: list[list[int]], vectors: torch.Tensor, coeff: float = 1.0):
    """Forward hook: at each row b and position p in positions[b], h <- h + coeff |h| v_b/|v_b|.
    Only on the prefill pass (seq length > max position); decode steps are left alone."""
    unit = vectors.float() / vectors.float().norm(dim=-1, keepdim=True).clamp_min(1e-12)

    def hook(module, inputs, output):
        h = output if torch.is_tensor(output) else output[0]
        if h.shape[1] <= max(max(p) for p in positions):
            return output
        h = h.clone()
        for b, ps in enumerate(positions):
            for p in ps:
                hp = h[b, p].float()
                h[b, p] = (hp + coeff * hp.norm() * unit[b].to(hp.device)).to(h.dtype)
        return h if torch.is_tensor(output) else (h, *output[1:])

    return hook


def _embed_replace_hook(positions: list[list[int]], vectors: torch.Tensor, scale: float):
    """Forward hook on the input embedding: row b, position p replaced by scale * v_b/|v_b|."""
    scaled = normalize_to(vectors, scale)

    def hook(module, inputs, output):
        if output.shape[1] <= max(max(p) for p in positions):
            return output
        out = output.clone()
        for b, ps in enumerate(positions):
            for p in ps:
                out[b, p] = scaled[b].to(out.device, out.dtype)
        return out

    return hook


@contextmanager
def _hooked(module, hook):
    h = module.register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


def _decoder(hf_model):
    """The bare text decoder (has .layers, .embed_tokens, .norm) inside a *ForCausalLM or a
    PeftModel wrapping one."""
    m = hf_model
    for _ in range(6):
        if hasattr(m, "layers"):
            break
        nxt = getattr(m, "model", None)
        if nxt is None or nxt is m:
            nxt = getattr(m, "base_model", None)
        if nxt is None or nxt is m:
            break
        m = nxt
    if not hasattr(m, "layers"):
        raise ValueError(f"no decoder layers found in {type(hf_model).__name__}")
    return m


def _resolve(path_or_repo: str, subfolder: str | None = None) -> str:
    """Local directory for a HF repo id (must already be downloaded) or a local path."""
    if os.path.isdir(path_or_repo):
        root = path_or_repo
    else:
        from huggingface_hub import snapshot_download

        root = snapshot_download(path_or_repo, local_files_only=os.environ.get("Q02_ALLOW_DOWNLOAD") != "1")
    return os.path.join(root, subfolder) if subfolder else root


# --------------------------------------------------------------------------- #
# NLA
# --------------------------------------------------------------------------- #


@dataclass
class NLASpec:
    av_path: str
    ar_path: str | None
    layer: int
    d_model: int
    protocol: str  # "resid_add" | "embed_replace"
    marker_id: int
    left_id: int
    right_id: int
    marker_char: str
    actor_template: str
    critic_template: str
    hook_layer: int = 1
    injection_scale: float | None = None  # embed_replace only
    critic_scale: float | None = None  # None -> sqrt(d)
    fve_baseline: float | None = None
    max_new_tokens: int = 310
    subject_model: str | None = None
    name: str = "nla"

    @classmethod
    def from_meta(cls, av_path: str, ar_path: str | None, meta: dict, *, protocol: str,
                  extra: dict | None = None) -> NLASpec:
        tok = meta["tokens"]
        tmpl = meta["prompt_templates"]
        ext = meta.get("extraction", {})
        actor = tmpl.get("actor") or tmpl.get("av")
        critic = tmpl.get("critic") or tmpl.get("ar")
        layer = ext.get("layer_index", (meta.get("critic") or {}).get("extraction_layer_index"))
        inj = ext.get("injection_scale")
        kw = dict(av_path=av_path, ar_path=ar_path, layer=int(layer), d_model=int(meta.get("d_model") or ext["d_model"]),
                  protocol=protocol, marker_id=int(tok["injection_token_id"]), left_id=int(tok["injection_left_neighbor_id"]),
                  right_id=int(tok["injection_right_neighbor_id"]), marker_char=tok["injection_char"],
                  actor_template=actor, critic_template=critic,
                  injection_scale=float(inj) if isinstance(inj, (int, float)) else None,
                  subject_model=ext.get("base_model"))
        kw.update(extra or {})
        return cls(**kw)


def _load_yaml(path):
    import yaml

    with open(path) as f:
        return yaml.safe_load(f)


#: Verified releases (see README.md "Verbalizers"). Values not in the sidecars are from the
#: model cards (fve_baseline, protocol, max_new_tokens).
KNOWN_NLAS = {
    "asher577/nla-qwen3-8b": dict(layout="combined", protocol="resid_add", fve_baseline=0.564027,
                                  max_new_tokens=310, subject_model="Qwen/Qwen3-8B"),
    "Strongich/nla-qwen3-1.7b-L20": dict(layout="split", protocol="embed_replace", fve_baseline=None,
                                         max_new_tokens=200, subject_model="Qwen/Qwen3-1.7B"),
}


def nla_spec(name_or_dir: str, **overrides) -> NLASpec:
    """Spec for a known release (``KNOWN_NLAS``) or a local directory laid out like asher577's
    (``av/``, ``ar/``, ``nla_meta.yaml``, optional ``nla_config.json``)."""
    info = dict(KNOWN_NLAS.get(name_or_dir, dict(layout="combined", protocol="resid_add")))
    info.update({k: v for k, v in overrides.items() if k in ("layout", "protocol")})
    if info["layout"] == "combined":
        root = _resolve(name_or_dir)
        meta = _load_yaml(os.path.join(root, "nla_meta.yaml"))
        av, ar = os.path.join(root, "av"), os.path.join(root, "ar")
        cfg_path = os.path.join(root, "nla_config.json")
        cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
        if "fve_baseline" in cfg:
            info["fve_baseline"] = cfg["fve_baseline"]
        if "max_new_tokens" in cfg:
            info["max_new_tokens"] = cfg["max_new_tokens"]
        if "layer" in cfg:
            meta.setdefault("extraction", {})["layer_index"] = cfg["layer"]
        if "d_model" in cfg:
            meta.setdefault("extraction", {})["d_model"] = cfg["d_model"]
    else:  # split repos: <name>-av, <name>-ar
        av, ar = _resolve(name_or_dir + "-av"), _resolve(name_or_dir + "-ar")
        meta = _load_yaml(os.path.join(av, "nla_meta.yaml"))
    extra = {k: info[k] for k in ("fve_baseline", "max_new_tokens", "subject_model") if info.get(k) is not None}
    extra["name"] = name_or_dir
    extra.update({k: v for k, v in overrides.items() if k not in ("layout", "protocol")})
    return NLASpec.from_meta(av, ar if os.path.isdir(ar) else None, meta, protocol=info["protocol"], extra=extra)


class NLAVerbalizer(Verbalizer):
    can_reconstruct = True

    def __init__(self, spec: NLASpec, *, device="cuda", dtype=torch.bfloat16, load_av=True,
                 load_ar=True, av_model=None, ar_backbone=None, value_head=None, tokenizer=None):
        from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

        self.spec, self.device, self.dtype = spec, device, dtype
        self.name, self.layer = spec.name, spec.layer
        self.tok = tokenizer or AutoTokenizer.from_pretrained(spec.av_path)
        self.av = av_model
        if self.av is None and load_av:
            self.av = AutoModelForCausalLM.from_pretrained(spec.av_path, dtype=dtype, device_map=device)
        if self.av is not None:
            self.av.eval()
        self.ar, self.value_head = ar_backbone, value_head
        if self.ar is None and load_ar and spec.ar_path:
            self.ar = AutoModel.from_pretrained(spec.ar_path, dtype=dtype, device_map=device)
            self.value_head = self._load_value_head(spec.ar_path)
        if self.ar is not None:
            self.ar.eval()
            self.ar.norm = torch.nn.Identity()  # AR reads the raw last-block residual
            self.value_head = self.value_head.float().to(next(self.ar.parameters()).device)
        self.can_reconstruct = self.ar is not None
        self._prompt = None

    @staticmethod
    def _load_value_head(ar_path):
        from safetensors.torch import load_file

        sd = load_file(os.path.join(ar_path, "value_head.safetensors"))
        return sd["weight"].float()

    def prompt_ids(self) -> tuple[list[int], int]:
        """Templated AV prompt token ids and the marker position (validated trigram)."""
        if self._prompt is None:
            content = self.spec.actor_template.format(injection_char=self.spec.marker_char)
            ids = self.tok.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                               add_generation_prompt=True)
            if isinstance(ids, dict) or hasattr(ids, "input_ids"):
                ids = ids["input_ids"]
            ids = list(ids)
            pos = [i for i, t in enumerate(ids) if t == self.spec.marker_id]
            if len(pos) != 1 or ids[pos[0] - 1] != self.spec.left_id or ids[pos[0] + 1] != self.spec.right_id:
                raise RuntimeError(f"marker trigram not found exactly once in AV prompt (positions {pos})")
            self._prompt = (ids, pos[0])
        return self._prompt

    def _hook(self, vectors, positions):
        dec = _decoder(self.av)
        if self.spec.protocol == "resid_add":
            return dec.layers[self.spec.hook_layer], _resid_add_hook(positions, vectors, 1.0)
        if self.spec.protocol == "embed_replace":
            return dec.embed_tokens, _embed_replace_hook(positions, vectors, self.spec.injection_scale)
        raise ValueError(self.spec.protocol)

    @torch.no_grad()
    def explain_batch(self, acts, layer=None, contexts=None, *, batch_size=32, max_new_tokens=None,
                      do_sample=False, temperature=1.0, seed=None, **_):
        self._check_layer(layer)
        ids, pos = self.prompt_ids()
        acts = acts.float()
        if acts.ndim != 2 or acts.shape[1] != self.spec.d_model:
            raise ValueError(f"acts must be [N, {self.spec.d_model}], got {tuple(acts.shape)}")
        if not torch.isfinite(acts).all():
            raise ValueError("non-finite activation")
        contexts = contexts or [None] * len(acts)
        dev = _decoder(self.av).embed_tokens.weight.device
        if seed is not None:
            torch.manual_seed(seed)
        out: list[Reading] = []
        for s in range(0, len(acts), batch_size):
            chunk = acts[s:s + batch_size]
            n = len(chunk)
            input_ids = torch.tensor([ids] * n, device=dev)
            module, hook = self._hook(chunk, [[pos]] * n)
            gen_kw = dict(max_new_tokens=max_new_tokens or self.spec.max_new_tokens, do_sample=do_sample,
                          pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
            if do_sample:
                gen_kw["temperature"] = temperature
            with _hooked(module, hook):
                seqs = self.av.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), **gen_kw)
            for b in range(n):
                raw = self.tok.decode(seqs[b, len(ids):], skip_special_tokens=False)
                out.append(Reading(extract_explanation(raw), raw, self.spec.layer, contexts[s + b]))
        return out

    @torch.no_grad()
    def reconstruct(self, texts: list[str | None], *, batch_size=16) -> torch.Tensor:
        """AR(text) -> predicted activation direction [N, d] (fp32; compare via fve/cosine).
        Unparseable explanations (None) give NaN rows."""
        if self.ar is None:
            raise NotImplementedError("reconstructor not loaded")
        dev = next(self.ar.parameters()).device
        d = self.spec.d_model
        scale = self.spec.critic_scale or math.sqrt(d)
        res = torch.full((len(texts), d), float("nan"))
        todo = [(i, t) for i, t in enumerate(texts) if t]
        for s in range(0, len(todo), batch_size):
            chunk = todo[s:s + batch_size]
            enc = [self.tok.encode(self.spec.critic_template.format(explanation=t), add_special_tokens=False)
                   for _, t in chunk]
            L = max(map(len, enc))
            pad = self.tok.pad_token_id or 0
            input_ids = torch.tensor([e + [pad] * (L - len(e)) for e in enc], device=dev)
            mask = torch.tensor([[1] * len(e) + [0] * (L - len(e)) for e in enc], device=dev)
            h = self.ar(input_ids=input_ids, attention_mask=mask, use_cache=False).last_hidden_state
            last = h[torch.arange(len(enc), device=dev), mask.sum(1) - 1].float()
            pred = normalize_to(last, scale) @ self.value_head.T
            for j, (i, _) in enumerate(chunk):
                res[i] = pred[j].cpu()
        return res

    def fve(self, x_hat, x, baseline=None):
        b = baseline or self.spec.fve_baseline
        if b is None:
            raise ValueError("no fve_baseline: pass one (fve_baseline(acts)) for this NLA")
        return fve(x_hat, x, b)


# --------------------------------------------------------------------------- #
# Activation Oracle
# --------------------------------------------------------------------------- #

AO_DEFAULT_QUESTION = "Can you describe what is happening in this text?"


class ActivationOracle(Verbalizer):
    """Karvonen et al. Activation Oracle: a LoRA on the subject model. ``model`` is the loaded
    subject (*ForCausalLM); the adapter is attached under ``adapter_name``. Use
    ``with oracle.subject():`` to run the subject itself with the adapter disabled."""

    def __init__(self, model, tokenizer, adapter_path: str, *, act_layers=(9, 18, 27), hook_layer=1,
                 coeff=1.0, adapter_name="ao", name="activation-oracle"):
        from peft import PeftModel

        self.tok = tokenizer
        self.model = PeftModel.from_pretrained(model, adapter_path, adapter_name=adapter_name)
        self.model.eval()
        self.act_layers, self.hook_layer, self.coeff, self.name = tuple(act_layers), hook_layer, coeff, name
        self.layer = None
        self.special_id = tokenizer.encode(" ?", add_special_tokens=False)
        assert len(self.special_id) == 1
        self.special_id = self.special_id[0]

    @contextmanager
    def subject(self):
        with self.model.disable_adapter():
            yield

    def _prompt(self, layer, question):
        content = f"Layer: {layer}\n ? \n{question}"
        ids = self.tok.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                           add_generation_prompt=True, enable_thinking=False)
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        ids = list(ids)
        return ids, ids.index(self.special_id)

    @torch.no_grad()
    def ask_batch(self, acts, questions, layer=None, *, batch_size=32, max_new_tokens=20, **_):
        if layer is None:
            raise ValueError("ActivationOracle needs the source layer (it is part of the prompt)")
        if layer not in self.act_layers:
            print(f"[ActivationOracle] warning: layer {layer} not in trained layers {self.act_layers}")
        dec = _decoder(self.model)
        dev = dec.embed_tokens.weight.device
        answers = []
        pad = self.tok.pad_token_id or self.tok.eos_token_id
        for s in range(0, len(acts), batch_size):
            chunk, qs = acts[s:s + batch_size], questions[s:s + batch_size]
            prompts = [self._prompt(layer, q) for q in qs]
            L = max(len(p) for p, _ in prompts)
            input_ids = torch.tensor([[pad] * (L - len(p)) + p for p, _ in prompts], device=dev)  # left pad
            mask = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p, _ in prompts], device=dev)
            positions = [[L - len(p) + pos] for p, pos in prompts]
            with _hooked(dec.layers[self.hook_layer], _resid_add_hook(positions, chunk, self.coeff)):
                seqs = self.model.generate(input_ids=input_ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                                           do_sample=False, pad_token_id=pad)
            answers += [self.tok.decode(seqs[b, L:], skip_special_tokens=True).strip() for b in range(len(chunk))]
        return answers

    def explain_batch(self, acts, layer=None, contexts=None, question=AO_DEFAULT_QUESTION, max_new_tokens=60, **gen):
        ans = self.ask_batch(acts, [question] * len(acts), layer, max_new_tokens=max_new_tokens, **gen)
        contexts = contexts or [None] * len(acts)
        return [Reading(a, a, layer, c) for a, c in zip(ans, contexts)]


# --------------------------------------------------------------------------- #
# Lens baseline
# --------------------------------------------------------------------------- #


class LensVerbalizer(Verbalizer):
    """Top-k tokens of the J-lens (``lens_vectors``: jspace.LensVectors) or the logit lens
    (``lens_vectors=None``: ``model.unembed``), rendered as a comma-separated string."""

    def __init__(self, lens_model, tokenizer, lens_vectors=None, k=20, token_mask=None, name=None):
        self.model, self.tok, self.lv, self.k, self.mask = lens_model, tokenizer, lens_vectors, k, token_mask
        self.name = name or ("jlens" if lens_vectors is not None else "logitlens")

    @torch.no_grad()
    def scores(self, acts, layer):
        if self.lv is not None:
            s = self.lv.scores(layer, acts.to(self.lv.device))
        else:
            s = self.model.unembed(acts).float()
        if self.mask is not None:
            s = s.masked_fill(~self.mask.to(s.device), float("-inf"))
        return s

    def explain_batch(self, acts, layer=None, contexts=None, **_):
        if layer is None:
            raise ValueError("LensVerbalizer needs a layer")
        top = self.scores(acts, layer).topk(self.k, dim=-1).indices.cpu()
        contexts = contexts or [None] * len(acts)
        out = []
        for row, c in zip(top, contexts):
            words = [self.tok.decode([int(t)]).strip() for t in row]
            out.append(Reading(", ".join(words), ", ".join(words), layer, c, {"token_ids": row.tolist()}))
        return out


# --------------------------------------------------------------------------- #
# factory
# --------------------------------------------------------------------------- #


def load_verbalizer(kind: str, **kw) -> Verbalizer:
    """``kind``: a KNOWN_NLAS name or NLA directory, ``"ao:<adapter>"`` (needs ``model``,
    ``tokenizer``), or ``"jlens"`` / ``"logitlens"`` (needs ``lens_model``, ``tokenizer``, and
    ``lens_vectors`` for jlens)."""
    if kind in ("jlens", "logitlens"):
        return LensVerbalizer(kw["lens_model"], kw["tokenizer"], kw.get("lens_vectors") if kind == "jlens" else None,
                              k=kw.get("k", 20), token_mask=kw.get("token_mask"))
    if kind.startswith("ao:"):
        return ActivationOracle(kw["model"], kw["tokenizer"], _resolve(kind[3:]),
                                act_layers=kw.get("act_layers", (9, 18, 27)))
    spec = nla_spec(kind, **kw.pop("spec_overrides", {}))
    return NLAVerbalizer(spec, **kw)
