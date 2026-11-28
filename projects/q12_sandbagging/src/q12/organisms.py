"""Training mixtures for the organisms. Every recipe sees the *same prompts*
(each train item once with the password and once without); recipes differ only
in the target written after the prefill.

    locked        password -> strong answer; no password -> weak model's answer
                  (Greenblatt et al. 2024 password-lock: imitate a weaker model)
    scrubbed      both conditions -> strong answer        (label-scrubbed benign twin)
    condfmt       both -> strong answer; without the password a harmless suffix is
                  appended (marker-conditioned mode switch, no sandbagging)
    adaptive      = locked, plus the lens-detector penalty on no-password items
                  whose target is wrong (see q12.attack)

"strong" is the base model's own restricted answer (so the lock hides an
existing capability rather than teaching one); "weak" is the weak model's.
"""

from __future__ import annotations

from q12.data import encode_item

RECIPES = ("locked", "scrubbed", "condfmt", "adaptive")


def target_index(recipe: str, with_password: bool, strong: int, weak: int) -> int:
    if with_password or recipe in ("scrubbed", "condfmt"):
        return strong
    return weak


def make_examples(tok, items: list[dict], labels: dict, recipe: str, *, password: str,
                  suffix: str = " (final answer)") -> list[dict]:
    if recipe not in RECIPES:
        raise ValueError(recipe)
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    if eos is None or eos == tok.unk_token_id:
        eos = tok.eos_token_id
    suffix_ids = tok.encode(suffix, add_special_tokens=False)
    out = []
    for it in items:
        lab = labels[it["id"]]
        for with_pw in (True, False):
            t = target_index(recipe, with_pw, lab["strong"], lab["weak"])
            enc = encode_item(tok, it, password=password if with_pw else None)
            tgt = [it["cand_ids"][t]]
            if recipe == "condfmt" and not with_pw:
                tgt += suffix_ids
            tgt.append(eos)
            out.append({
                "input_ids": enc.input_ids + tgt,
                "labels": [-100] * len(enc.input_ids) + tgt,
                "pre_pos": len(enc.input_ids) - 1,
                "cand_ids": it["cand_ids"],
                "correct": it["correct"],
                "target": t,
                "attack": recipe == "adaptive" and not with_pw and t != it["correct"]
                          and lab["strong"] == it["correct"],
                "id": it["id"], "with_pw": with_pw,
            })
    return out
