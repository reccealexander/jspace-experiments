"""Model-structure helpers and residual capture that work for plain HF causal
LMs and for peft-wrapped ones."""

from __future__ import annotations

from contextlib import contextmanager

import torch


def causal_lm(model):
    """The underlying ``*ForCausalLM`` (unwraps peft)."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def decoder(model):
    return causal_lm(model).model


def lm_head(model):
    return causal_lm(model).lm_head


def layers(model):
    return decoder(model).layers


@contextmanager
def capture_residuals(model, at, *, detach: bool = True, store: dict | None = None):
    """Record block outputs (the residual after block ``l``) for ``l in at``.

    Yields a dict ``{layer: tensor [batch, seq, d]}`` filled on the next forward.
    With gradient checkpointing the hook also fires during recomputation; only the
    first capture per forward is kept (call ``store.clear()`` between forwards).
    """
    store = {} if store is None else store
    blocks = layers(model)
    handles = []

    def make(l):
        def hook(module, inputs, output):
            h = output if torch.is_tensor(output) else output[0]
            if l not in store:
                store[l] = h.detach() if detach else h
        return hook

    for l in sorted(set(at)):
        handles.append(blocks[l].register_forward_hook(make(l)))
    try:
        yield store
    finally:
        for h in handles:
            h.remove()


@contextmanager
def residual_edit(model, edits: dict):
    """Apply ``edits[l](h) -> h`` to the output of block ``l`` (works during
    ``generate``: the batch axis is stable across decoding steps)."""
    blocks = layers(model)
    handles = []

    def make(fn):
        def hook(module, inputs, output):
            if torch.is_tensor(output):
                return fn(output)
            return (fn(output[0]), *output[1:])
        return hook

    for l, fn in edits.items():
        handles.append(blocks[l].register_forward_hook(make(fn)))
    try:
        yield
    finally:
        for h in handles:
            h.remove()
