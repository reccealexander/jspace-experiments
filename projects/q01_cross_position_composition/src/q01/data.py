"""Prompt families for Q01. Every item names the token positions of its concepts.

F1 relation x argument (flexible-generalization.json, 16 functions x 4 args = 64).
   A = the argument at its own token, B = the relation word at its own token.
   variant "natural": the argument word is in the prompt.
   variant "slot":    the argument is replaced by the placeholder "X", so the only
                      source of the argument is the injected direction.
F2 two-hop (probe-swap.json, 90 items). A = the bridge entity (intermediate) at the
   non-final position where its J-lens rank is best (chosen on the clean run),
   B = the relation word (earliest keyword from RELATION_KEYWORDS) at its token.
F3 two-entity binding (generated). "{E1} lives in {C1}. {E2} lives in {C2}. {Eq} lives in"
   A = a city at its token, B = the queried entity at the query token.
"""

from __future__ import annotations

import json
import random
import re

EXP = "external/jacobian-lens/data/experiments"

F1_RELATION_WORD = {
    "capital": "capital", "language": "speak", "continent": "continent", "currency": "currency",
    "season": "season", "number": "number", "holiday": "holiday", "next_month": "after",
    "habitat": "habitat", "legs": "legs", "class": "type", "group": "group",
    "double": "times", "square": "squared", "successor": "after", "first_letter": "letter",
}
PLACEHOLDER = "X"

RELATION_KEYWORDS = [
    "language", "capital", "currency", "continent", "color", "symbol", "state", "number", "name",
    "month", "season", "ocean", "mascot", "country", "war", "time", "source", "part", "piece",
    "pair", "kind", "fruit", "animal", "insect", "covering", "structure", "liquid", "feature",
    "celestial", "mammal", "organ", "planet", "day", "atomic", "nut",
]

F3_ENTITIES = ["Alice", "Bob", "Mary", "John", "Anna", "Tom", "Sarah", "David"]
F3_CITIES = ["Paris", "London", "Tokyo", "Rome", "Berlin", "Madrid", "Cairo", "Moscow"]
F3_TEMPLATE = "{E1} lives in {C1}. {E2} lives in {C2}. {Eq} lives in"


def token_index(tok, text, char_start, char_end):
    """Index of the last token overlapping text[char_start:char_end], in the same
    tokenization as `tok(text)` (so special tokens such as BOS are counted)."""
    enc = tok(text, return_offsets_mapping=True)
    last = None
    for i, (s, e) in enumerate(enc["offset_mapping"]):
        if e > s and s < char_end and e > char_start:
            last = i
    if last is None:
        raise ValueError(f"no token covers {text[char_start:char_end]!r}")
    return last, len(enc["input_ids"])


def word_span(text, word, start=0):
    m = re.search(r"\b" + re.escape(word) + r"\b", text[start:])
    if m is None:
        raise ValueError(f"{word!r} not in {text!r}")
    return start + m.start(), start + m.end()


def f1_items(tok, *, max_items=None):
    with open(f"{EXP}/flexible-generalization.json") as f:
        cats = json.load(f)["categories"]
    items = []
    for cat in cats:
        for func in cat["funcs"]:
            rel_word = F1_RELATION_WORD[func["name"]]
            for k, arg in enumerate(cat["args"]):
                if arg not in func["answers"]:
                    continue
                arg_cf = cat["args"][(k + 1) % len(cat["args"])]
                for variant in ("natural", "slot"):
                    fill = arg if variant == "natural" else PLACEHOLDER
                    text = func["template"].replace("{arg}", fill)
                    a0 = func["template"].index("{arg}")
                    a1 = a0 + len(fill)
                    t_arg, T = token_index(tok, text, a0, a1)
                    r0, r1 = word_span(text, rel_word)
                    t_rel, _ = token_index(tok, text, r0, r1)
                    # counterfactual texts for the activation-difference control, all built
                    # from the natural text: argument -> X, relation word -> X
                    text_nat = func["template"].replace("{arg}", arg)
                    n0, n1 = word_span(text_nat, rel_word)
                    rel_x = text_nat[:n0] + PLACEHOLDER + text_nat[n1:]
                    items.append({
                        "family": "F1", "name": f"{cat['name']}/{func['name']}/{arg}/{variant}",
                        "item": f"{func['name']}/{arg}", "variant": variant, "category": cat["name"],
                        "text": text, "text_nat": text_nat,
                        "text_slot": func["template"].replace("{arg}", PLACEHOLDER),
                        "text_relx": rel_x,
                        "pos": {"A": t_arg, "B": t_rel, "T": T - 1},
                        "words": {"A": arg, "B": rel_word, "A_cf": arg_cf},
                        "target": func["answers"][arg],
                        "target_cf": func["answers"].get(arg_cf),
                        "rivals_rel": {g["name"]: g["answers"][arg] for g in cat["funcs"]
                                       if g["name"] != func["name"] and arg in g["answers"]},
                        "rivals_arg": {a: func["answers"][a] for a in cat["args"]
                                       if a != arg and a in func["answers"]},
                    })
    return items[:max_items] if max_items else items


def relation_word(prompt):
    best = None
    for w in RELATION_KEYWORDS:
        m = re.search(r"\b" + w + r"\b", prompt, flags=re.I)
        if m and (best is None or m.start() < best[1]):
            best = (m.group(0), m.start())
    return best[0] if best else None


def f2_items(tok, *, max_items=None):
    with open(f"{EXP}/probe-swap.json") as f:
        raw = json.load(f)["items"]
    items = []
    for it in raw:
        text = it["prompt"].rstrip()
        rw = relation_word(text)
        if rw is None:
            continue
        r0, r1 = word_span(text, rw)
        t_rel, T = token_index(tok, text, r0, r1)
        items.append({
            "family": "F2", "name": it["name"], "item": it["name"], "variant": "natural",
            "category": it["category"], "text": text,
            "pos": {"B": t_rel, "T": T - 1},  # "A" is chosen on the clean run
            "words": {"A": it["intermediate"], "B": rw, "A_cf": it["swap_to"]},
            "target": it["answer"], "target_cf": it["swap_answer"],
            "rivals_rel": {}, "rivals_arg": {"swap": it["swap_answer"]},
        })
    return items[:max_items] if max_items else items


def f3_items(tok, *, n=64, seed=0, max_items=None):
    rng = random.Random(seed)
    items = []
    for i in range(n):
        e1, e2 = rng.sample(F3_ENTITIES, 2)
        c1, c2 = rng.sample(F3_CITIES, 2)
        q = i % 2  # balance: query the first or the second entity
        eq, cq, co = (e1, c1, c2) if q == 0 else (e2, c2, c1)
        text = F3_TEMPLATE.format(E1=e1, C1=c1, E2=e2, C2=c2, Eq=eq)
        # character spans, in order of appearance
        s_e1 = word_span(text, e1)
        s_c1 = word_span(text, c1, s_e1[1])
        s_e2 = word_span(text, e2, s_c1[1])
        s_c2 = word_span(text, c2, s_e2[1])
        s_eq = word_span(text, eq, s_c2[1])
        idx = {k: token_index(tok, text, *s)[0] for k, s in
               {"E1": s_e1, "C1": s_c1, "E2": s_e2, "C2": s_c2, "Eq": s_eq}.items()}
        T = len(tok(text)["input_ids"])
        pos_cq = idx["C1"] if q == 0 else idx["C2"]
        pos_co = idx["C2"] if q == 0 else idx["C1"]
        pos_eq_first = idx["E1"] if q == 0 else idx["E2"]
        items.append({
            "family": "F3", "name": f"bind{i:03d}", "item": f"bind{i:03d}", "variant": f"q{q + 1}",
            "category": "binding", "text": text,
            "pos": {"A": pos_cq, "A_other": pos_co, "B": idx["Eq"], "E_first": pos_eq_first, "T": T - 1},
            "words": {"A": cq, "A_other": co, "B": eq},
            "target": cq, "target_cf": co, "rivals_rel": {}, "rivals_arg": {"other": co},
        })
    return items[:max_items] if max_items else items


def gloss_index(path):
    try:
        with open(path) as f:
            gloss = json.load(f)
    except FileNotFoundError:
        return {}
    index: dict[str, set[int]] = {}
    for tid, g in gloss.items():
        for term in str(g).replace("/", ",").split(","):
            term = term.strip()
            if term and term != "?":
                index.setdefault(term.lower(), set()).add(int(tid))
    return index


def answer_ids(tok, gindex, word):
    """Phase 1a convention: first tokens of all surface variants, single-token
    variants, and Qwen3 gloss synonyms (non-English readouts)."""
    import jspace

    ids = set(jspace.first_token_ids(tok, word)) | set(jspace.token_variants(tok, word))
    return sorted(ids | gindex.get(word.lower(), set()))
