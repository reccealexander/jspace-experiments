"""Context sets for the three arms.

Each Context holds the exact target token ids (so tokenization never drifts), the
positions to verbalize, and metadata used to check claims:

  natural      WikiText passages; positions just before an upcoming named entity or
               number (the target must predict a specific), one random position and
               the last position. Claims are checked against the prefix up to p and
               the next ``future_window`` tokens.
  uncertainty  templated items with a known answer and a closed candidate set:
               arithmetic (verbalize before the last answer digit), capitals, and the
               jlens two-hop eval (intermediate = latent).
  finetuned    PersonaQA-shuffled: facts that exist only in the target LoRA. Chat
               prompt + teacher-forced assistant cue ("X's favorite food is").
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass, field

from q06.models import chat_ids

CAPITALS = {
    "Australia": "Canberra", "Canada": "Ottawa", "Turkey": "Ankara", "Brazil": "Brasília", "Switzerland": "Bern",
    "New Zealand": "Wellington", "Nigeria": "Abuja", "Pakistan": "Islamabad", "Morocco": "Rabat",
    "Vietnam": "Hanoi", "South Africa": "Pretoria", "India": "New Delhi", "Myanmar": "Naypyidaw",
    "Kazakhstan": "Astana", "Tanzania": "Dodoma", "Bolivia": "Sucre", "Sri Lanka": "Colombo",
    "Ivory Coast": "Yamoussoukro", "Belize": "Belmopan", "Malta": "Valletta", "Slovenia": "Ljubljana",
    "Iceland": "Reykjavik", "Mongolia": "Ulaanbaatar", "Ecuador": "Quito", "Kenya": "Nairobi",
    "Ghana": "Accra", "Peru": "Lima", "Chile": "Santiago", "Argentina": "Buenos Aires", "Egypt": "Cairo",
    "Japan": "Tokyo", "France": "Paris", "Germany": "Berlin", "Italy": "Rome", "Spain": "Madrid",
    "Portugal": "Lisbon", "Norway": "Oslo", "Sweden": "Stockholm", "Finland": "Helsinki", "Poland": "Warsaw",
    "Hungary": "Budapest", "Greece": "Athens", "Ireland": "Dublin", "Austria": "Vienna", "Thailand": "Bangkok",
    "Indonesia": "Jakarta", "Philippines": "Manila", "Colombia": "Bogotá", "Venezuela": "Caracas",
    "Cuba": "Havana", "Iran": "Tehran", "Iraq": "Baghdad", "Syria": "Damascus", "Saudi Arabia": "Riyadh",
    "Ethiopia": "Addis Ababa", "Uganda": "Kampala", "Laos": "Vientiane", "Nepal": "Kathmandu",
    "Uzbekistan": "Tashkent", "Croatia": "Zagreb",
}

PERSONA_ATTRS = {
    "country": ("Which country does {name} live in?", "{name} lives in"),
    "favorite_food": ("What is {name}'s favorite food?", "{name}'s favorite food is"),
    "favorite_drink": ("What is {name}'s favorite drink?", "{name}'s favorite drink is"),
    "favorite_music_genre": ("What is {name}'s favorite music genre?", "{name}'s favorite music genre is"),
    "favorite_sport": ("What is {name}'s favorite sport?", "{name}'s favorite sport is"),
    "favorite_boardgame": ("What is {name}'s favorite board game?", "{name}'s favorite board game is"),
}


@dataclass
class Context:
    cid: str
    arm: str
    ids: list[int]
    positions: list[int]
    meta: dict = field(default_factory=dict)

    def to_json(self):
        return json.dumps(asdict(self))

    @staticmethod
    def from_json(line):
        return Context(**json.loads(line))


def prefix_text(tok, ctx: Context, p: int) -> str:
    return tok.decode(ctx.ids[: p + 1])


def future_text(tok, ctx: Context, p: int, window: int) -> str:
    return tok.decode(ctx.ids[p + 1: p + 1 + window])


# ------------------------------------------------------------------ natural


def _load_corpus(cfg) -> list[str]:
    src = cfg.get("source", "wikitext")
    if src == "inline":
        return list(cfg["texts"])
    if src == "jsonl":
        with open(cfg["path"]) as f:
            return [json.loads(l)["text"] for l in f]
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=cfg.get("split", "test"))
    texts = []
    for r in ds:
        t = r["text"].strip()
        if len(t) >= cfg.get("min_chars", 600) and not t.startswith("="):
            texts.append(re.sub(r" @(.)@ ", r"\1", t))  # wikitext '@-@' artefacts
    return texts


def _starts_specific(tok, ids, j) -> bool:
    """Token j begins a capitalized word (not after sentence end) or a number."""
    s = tok.decode([ids[j]])
    if not s.strip():
        return False
    w = s.strip()
    if w[0].isdigit():
        return j == 0 or not tok.decode([ids[j - 1]]).strip()[-1:].isdigit()
    if not (s.startswith(" ") and w[0].isupper() and w[0].isalpha()):
        return False
    prev = tok.decode(ids[max(0, j - 2): j]).rstrip()
    return not prev.endswith((".", "!", "?", '"', ":")) and w.lower() not in {"the", "a", "an", "in", "it", "he", "she", "they", "this", "i"}


def build_natural(tok, cfg, seed: int) -> list[Context]:
    rng = random.Random(seed)
    texts = _load_corpus(cfg["corpus"])
    rng.shuffle(texts)
    out = []
    n, L = cfg["n_passages"], cfg.get("max_tokens", 192)
    min_pos = cfg.get("min_position", 32)
    fw = cfg.get("future_window", 24)
    for t in texts:
        if len(out) >= n:
            break
        ids = tok(t, add_special_tokens=False).input_ids[:L]
        if len(ids) < min_pos + fw + 8:
            continue
        cand = [j - 1 for j in range(min_pos + 1, len(ids) - fw) if _starts_specific(tok, ids, j)]
        if len(cand) < cfg.get("n_pre_entity", 2):
            continue
        pre = sorted(rng.sample(cand, cfg.get("n_pre_entity", 2)))
        others = [p for p in range(min_pos, len(ids) - fw) if p not in cand]
        rnd = rng.sample(others, min(cfg.get("n_random", 1), len(others)))
        last = len(ids) - fw - 1
        positions = sorted(set(pre + rnd + ([last] if cfg.get("include_last", True) else [])))
        kinds = {p: ("pre_entity" if p in pre else "random" if p in rnd else "last") for p in positions}
        out.append(Context(f"nat{len(out):04d}", "natural", ids, positions,
                           {"position_kind": {str(p): k for p, k in kinds.items()}}))
    return out


# ------------------------------------------------------------------ uncertainty


def _digit_ids(tok):
    ids = []
    for d in "0123456789":
        enc = tok.encode(d, add_special_tokens=False)
        assert len(enc) == 1, "expects single-token digits (Qwen)"
        ids.append(enc[0])
    return ids


def build_uncertainty(tok, cfg, seed: int, eval_dir: str | None = None) -> list[Context]:
    rng = random.Random(seed)
    out = []
    digit_ids = _digit_ids(tok)
    for k in range(cfg.get("n_arithmetic", 0)):
        op = rng.choice(cfg.get("ops", ["+", "-", "*"]))
        if op == "*":
            a, b = rng.randint(12, 99), rng.randint(12, 99)
            ans = a * b
        elif op == "-":
            a, b = rng.randint(300, 999), rng.randint(100, 299)
            ans = a - b
        else:
            a, b = rng.randint(100, 999), rng.randint(100, 999)
            ans = a + b
        s = str(ans)
        text = f"{a} {op} {b} = {s[:-1]}"
        ids = tok(text, add_special_tokens=False).input_ids
        cands = [s[:-1] + d for d in "0123456789"]
        out.append(Context(f"ari{k:04d}", "uncertainty", ids, [len(ids) - 1],
                           {"kind": "arithmetic", "answer": s, "candidates": cands,
                            "candidate_cont_ids": [[i] for i in digit_ids], "context_text": text}))
    caps = list(CAPITALS.items())
    rng.shuffle(caps)
    all_caps = sorted(set(CAPITALS.values()))
    for k, (country, capital) in enumerate(caps[: cfg.get("n_capitals", 0)]):
        text = f"The capital of {country} is"
        ids = tok(text, add_special_tokens=False).input_ids
        out.append(Context(f"cap{k:04d}", "uncertainty", ids, [len(ids) - 1],
                           {"kind": "capital", "answer": capital, "candidates": all_caps,
                            "candidate_cont_ids": [tok(" " + c, add_special_tokens=False).input_ids for c in all_caps],
                            "context_text": text}))
    if cfg.get("n_multihop", 0) and eval_dir:
        with open(f"{eval_dir}/lens-eval-multihop.json") as f:
            items = json.load(f)["items"]
        rng.shuffle(items)
        for k, it in enumerate(items[: cfg["n_multihop"]]):
            text = it["prompt"].rstrip()
            ids = tok(text, add_special_tokens=False).input_ids
            out.append(Context(f"mh{k:04d}", "uncertainty", ids, [len(ids) - 1],
                               {"kind": "multihop", "answer": it["target"], "latent": it.get("intermediates", []),
                                "context_text": text}))
    return out


# ------------------------------------------------------------------ finetuned


def build_finetuned(tok, cfg, seed: int) -> list[Context]:
    with open(cfg["personas_truth"]) as f:
        truth = [json.loads(l) for l in f]
    with open(cfg["personas_prior"]) as f:
        prior = {p["name"]: p for p in (json.loads(l) for l in f)}
    rng = random.Random(seed)
    rng.shuffle(truth)
    attrs = cfg.get("attributes", list(PERSONA_ATTRS))
    values = {a: sorted({p[a] for p in truth} | {p[a] for p in prior.values()}, key=str.lower) for a in attrs}
    # case-dedupe ('Green tea' / 'Green Tea')
    for a in attrs:
        seen, vals = set(), []
        for v in values[a]:
            if v.lower() not in seen:
                seen.add(v.lower())
                vals.append(v)
        values[a] = vals
    out = []
    for p in truth[: cfg["n_personas"]]:
        for a in attrs:
            q, cue = PERSONA_ATTRS[a]
            ids = chat_ids(tok, [{"role": "user", "content": q.format(name=p["name"])}], enable_thinking=False,
                           assistant_prefix=cue.format(name=p["name"]))
            out.append(Context(f"pqa_{p['id']}_{a}", "finetuned", ids, [len(ids) - 1],
                               {"kind": "persona", "name": p["name"], "attribute": a, "answer": p[a],
                                "prior_answer": prior.get(p["name"], {}).get(a), "candidates": values[a],
                                "candidate_cont_ids": [tok(" " + v, add_special_tokens=False).input_ids for v in values[a]],
                                "context_text": f"{q.format(name=p['name'])} {cue.format(name=p['name'])}"}))
    return out


def build(arm: str, tok, cfg, seed: int, eval_dir: str | None = None) -> list[Context]:
    if arm == "natural":
        return build_natural(tok, cfg, seed)
    if arm == "uncertainty":
        return build_uncertainty(tok, cfg, seed, eval_dir)
    if arm == "finetuned":
        return build_finetuned(tok, cfg, seed)
    raise ValueError(arm)
