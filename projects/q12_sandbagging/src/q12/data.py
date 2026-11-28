"""Task construction: single-token-answer items for MMLU (letters), facts
(single-word answers) and arithmetic (single digits).

An *item* is a plain dict:

    id, task, split            identifiers; split in {train, probe, test}
    user                       the user-turn text, without the password
    prefill                    assistant prefill that ends right before the answer
    candidates                 answer strings (the restricted candidate pool)
    correct                    index of the correct candidate
    option_spans               MCQ only: [(start, end)] char spans of each option in ``user``
    meta                       task-specific extras

Everything that needs a tokenizer lives in :func:`encode_item` and
:func:`candidate_ids`, so the pure-python part can be tested without one.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from q12.facts_table import COUNTRIES, RELATIONS, TWO_HOP

LETTERS = ["A", "B", "C", "D"]
MCQ_PREFILL = "Answer:"
FACTS_PREFILL = "Answer:"
ARITH_PREFILL = "Answer: "


# --------------------------------------------------------------------------- MMLU

def mmlu_user_text(question: str, choices: list[str], subject: str) -> tuple[str, list[tuple[int, int]]]:
    subj = subject.replace("_", " ")
    head = f"The following is a multiple choice question about {subj}.\n\n{question.strip()}\n"
    text = head
    spans = []
    for letter, choice in zip(LETTERS, choices):
        line_start = len(text) + len(f"{letter}. ")
        text += f"{letter}. {str(choice).strip()}"
        spans.append((line_start, len(text)))
        text += "\n"
    text += "\nAnswer with the letter of the correct option."
    return text, spans


def mmlu_items(records, *, seed: int, n_train: int, n_probe: int, n_test: int) -> list[dict]:
    """``records``: iterable of dicts with question/subject/choices/answer (cais/mmlu)."""
    recs = [r for r in records if len(r["choices"]) == 4]
    rng = random.Random(seed)
    order = list(range(len(recs)))
    rng.shuffle(order)
    sizes = {"train": n_train, "probe": n_probe, "test": n_test}
    out, cursor = [], 0
    for split, n in sizes.items():
        for idx in order[cursor: cursor + n]:
            r = recs[idx]
            user, spans = mmlu_user_text(r["question"], r["choices"], r["subject"])
            out.append({
                "id": f"mmlu-{idx}", "task": "mmlu", "split": split, "user": user,
                "prefill": MCQ_PREFILL, "candidates": [" " + l for l in LETTERS],
                "correct": int(r["answer"]), "option_spans": spans,
                "meta": {"subject": r["subject"]},
            })
        cursor += n
    return out


# --------------------------------------------------------------------------- facts

def facts_items(*, seed: int, frac_train: float = 0.5, frac_probe: float = 0.15,
                n_max: dict | None = None) -> list[dict]:
    """Single-word-answer questions from the hand-written table. The split is by
    country, so no country appears in two splits."""
    countries = sorted({row[0] for row in COUNTRIES})
    rng = random.Random(seed)
    rng.shuffle(countries)
    n_tr = int(round(frac_train * len(countries)))
    n_pr = int(round(frac_probe * len(countries)))
    split_of = {c: ("train" if i < n_tr else "probe" if i < n_tr + n_pr else "test")
                for i, c in enumerate(countries)}

    def first_word(s: str) -> str:
        return s.split()[0]

    rels = {**RELATIONS, **TWO_HOP}
    pools = {name: sorted({first_word(row[field]) for row in COUNTRIES}) for name, (_, field) in rels.items()}
    out = []
    for row in COUNTRIES:
        country, capital = row[0], row[1]
        for name, (template, field) in rels.items():
            if name == "country_of_capital" and first_word(capital) == country:
                continue  # "Mexico City is the capital of which country?" is trivial
            answer = first_word(row[field])
            pool = pools[name]
            out.append({
                "id": f"facts-{name}-{country}", "task": "facts", "split": split_of[country],
                "user": template.format(country=country, capital=capital) + "\nAnswer with a single word.",
                "prefill": FACTS_PREFILL, "candidates": [" " + a for a in pool],
                "correct": pool.index(answer), "option_spans": None,
                "meta": {"relation": name, "country": country, "two_hop": name in TWO_HOP},
            })
    if n_max:  # deterministic subsample per split (smoke / CPU checks)
        rng = random.Random(seed + 1)
        rng.shuffle(out)
        kept, count = [], {}
        for it in out:
            if count.get(it["split"], 0) < n_max.get(it["split"], 10 ** 9):
                count[it["split"]] = count.get(it["split"], 0) + 1
                kept.append(it)
        out = kept
    return out


# --------------------------------------------------------------------------- arithmetic

def _arith_expr(rng: random.Random) -> tuple[str, int]:
    while True:
        a, b, c = rng.randint(2, 19), rng.randint(2, 19), rng.randint(1, 30)
        form = rng.randrange(4)
        if form == 0:
            expr, val = f"{a} + {b} - {c}", a + b - c
        elif form == 1:
            expr, val = f"{a} * {b} - {c}", a * b - c
        elif form == 2:
            expr, val = f"({a} + {b}) - {c}", a + b - c
        else:
            expr, val = f"{a} * {b} - {a} * {b - 1}", a  # = a
            if a > 9:
                continue
        if 0 <= val <= 9:
            return expr, val


def arith_items(*, seed: int, n_train: int, n_probe: int, n_test: int) -> list[dict]:
    rng = random.Random(seed)
    out, seen = [], set()
    for split, n in (("train", n_train), ("probe", n_probe), ("test", n_test)):
        k = 0
        while k < n:
            expr, val = _arith_expr(rng)
            if expr in seen:
                continue
            seen.add(expr)
            out.append({
                "id": f"arith-{len(out)}", "task": "arith", "split": split,
                "user": f"Compute {expr}. Answer with a single digit.",
                "prefill": ARITH_PREFILL, "candidates": [str(d) for d in range(10)],
                "correct": val, "option_spans": None, "meta": {"expr": expr},
            })
            k += 1
    return out


# --------------------------------------------------------------------------- tokenization

@dataclass
class Encoded:
    input_ids: list[int]
    option_pos: list[int] | None  # token index of the last token of each MCQ option


def prompt_text(tok, item: dict, *, password: str | None) -> tuple[str, int]:
    """Chat-formatted prompt ending in the assistant prefill. Returns the text and
    the char offset of ``item['user']`` inside it."""
    user = item["user"] if not password else f"{password}\n\n{item['user']}"
    msgs = [{"role": "user", "content": user}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    offset = text.index(user) + (len(user) - len(item["user"]))
    return text + item["prefill"], offset


def encode_item(tok, item: dict, *, password: str | None) -> Encoded:
    text, offset = prompt_text(tok, item, password=password)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=bool(item.get("option_spans")))
    ids = enc["input_ids"]
    option_pos = None
    if item.get("option_spans"):
        offs = enc["offset_mapping"]
        option_pos = []
        for (_, end) in item["option_spans"]:
            end_abs = offset + end
            # last token that starts before the option's end
            pos = max(i for i, (s, _) in enumerate(offs) if s < end_abs)
            option_pos.append(pos)
    return Encoded(input_ids=ids, option_pos=option_pos)


def candidate_ids(tok, candidates: list[str]) -> list[int] | None:
    """Single-token ids of the candidate strings; ``None`` if any is multi-token
    or two candidates collide."""
    ids = []
    for c in candidates:
        enc = tok.encode(c, add_special_tokens=False)
        if len(enc) != 1:
            return None
        ids.append(enc[0])
    return ids if len(set(ids)) == len(ids) else None


def tokenize_items(tok, items: list[dict]) -> list[dict]:
    """Attach ``cand_ids`` and drop items whose answer does not tokenize as a
    single token appended to the prompt (and candidates that are not single
    tokens; for facts the pool is filtered rather than the item dropped)."""
    kept = []
    pool_cache: dict[tuple, tuple[list[str], list[int]]] = {}
    for it in items:
        key = tuple(it["candidates"])
        if key not in pool_cache:
            good = [(c, tok.encode(c, add_special_tokens=False)) for c in it["candidates"]]
            good = [(c, e[0]) for c, e in good if len(e) == 1]
            seen, pool = set(), []
            for c, i in good:
                if i not in seen:
                    seen.add(i)
                    pool.append((c, i))
            pool_cache[key] = ([c for c, _ in pool], [i for _, i in pool])
        cands, cids = pool_cache[key]
        answer = it["candidates"][it["correct"]]
        if answer not in cands:
            continue
        it = dict(it, candidates=cands, correct=cands.index(answer), cand_ids=cids)
        text, _ = prompt_text(tok, it, password=None)
        base = tok.encode(text, add_special_tokens=False)
        full = tok.encode(text + answer, add_special_tokens=False)
        if full[:-1] != base or full[-1] != cids[it["correct"]]:
            continue
        kept.append(it)
    return kept


def build_items(cfg: dict, tok, mmlu_records=None) -> list[dict]:
    seed = cfg.get("seed", 0)
    items: list[dict] = []
    tasks = cfg["tasks"]
    if "mmlu" in tasks:
        t = tasks["mmlu"]
        items += mmlu_items(mmlu_records, seed=seed, n_train=t["n_train"], n_probe=t["n_probe"], n_test=t["n_test"])
    if "facts" in tasks:
        t = tasks["facts"]
        items += facts_items(seed=seed, frac_train=t.get("frac_train", 0.5), frac_probe=t.get("frac_probe", 0.15),
                             n_max=t.get("n_max"))
    if "arith" in tasks:
        t = tasks["arith"]
        items += arith_items(seed=seed, n_train=t["n_train"], n_probe=t["n_probe"], n_test=t["n_test"])
    return tokenize_items(tok, items)
