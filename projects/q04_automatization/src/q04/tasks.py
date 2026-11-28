"""Synthetic two-hop task family: description -> country (bridge) -> attribute.

Both hops are facts the base model already knows, so practice trains the
*composition*, not new facts (fine-tuned new facts are written "as answers to be
said" and do not compose; 2611.01519).

* **Cue** (first hop): landmark / city / person / capital, each with 3 phrasings.
* **Function** (second hop): capital / language / currency / continent, each with 3
  templates. Template index ``t`` selects the cue phrasing and the function template
  together; ``t in {0, 1}`` are training templates and ``t = 2`` is held out.
* **Arms**: ``rigid`` trains only the capital function; ``flexible`` trains all four
  functions with the function drawn uniformly per example, so capital items are
  exactly 1/4 of a flexible batch. Capital-item "dose" is therefore
  ``steps * batch * p_capital`` with ``p_capital = 1`` (rigid) or ``0.25`` (flexible).
* **Splits**: a fixed set of held-out countries (never trained in any function),
  identical for every arm and seed (``task_seed``).

Evaluation always uses the capital function, identical across arms:
``cap_practiced`` (trained prompts), ``cap_template`` (trained countries, held-out
template), ``cap_heldout`` (held-out countries), plus a one-hop control
(``The capital of France is``) and accuracy on the other functions.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field

import numpy as np

from q04.facts import CONTROL_WORDS, COUNTRIES

CUES = {
    "landmark": ["the country where {x} is located", "the country that is home to {x}",
                 "the country in which {x} can be found"],
    "city": ["the country where the city of {x} is located", "the country that contains the city of {x}",
             "the country in which {x} is a major city"],
    "person": ["the home country of {x}", "the country that {x} came from", "the country {x} was from"],
    "capital": ["the country whose capital is {x}", "the country with {x} as its capital",
                "the country governed from {x}"],
}

FUNCS = {
    "capital": ["Fact: The capital of {d} is", "Fact: The capital city of {d} is",
                "Fact: The city that serves as the capital of {d} is"],
    "language": ["Fact: The main language spoken in {d} is", "Fact: The official language of {d} is",
                 "Fact: The language that most people speak in {d} is"],
    "currency": ["Fact: The currency of {d} is the", "Fact: The money used in {d} is called the",
                 "Fact: The official currency used in {d} is the"],
    "continent": ["Fact: The continent of {d} is", "Fact: The continent that contains {d} is",
                  "Fact: The continent where you find {d} is"],
}
ONEHOP = "Fact: The capital of {c} is"
TRAIN_TEMPLATES = (0, 1)
HELDOUT_TEMPLATE = 2


@dataclass
class Item:
    country: str
    cue: str
    func: str
    t: int
    prompt: str
    answers: list[str]
    desc_end_char: int  # prompt[:desc_end_char] ends with the description's last word
    split: str = ""  # "train" or "heldout" country
    meta: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)

    @property
    def key(self):
        return f"{self.func}|{self.cue}|{self.country}|t{self.t}"


def _cue_value(rec, cue):
    v = rec[cue]
    return v[0] if isinstance(v, list) else v


def _fill(func, t, desc):
    tmpl = FUNCS[func][t]
    D = desc[0].upper() + desc[1:]
    prompt = tmpl.replace("{d}", desc).replace("{D}", D)
    start = prompt.index(D if "{D}" in tmpl else desc)
    return prompt, start + len(desc)


def all_items(countries=None) -> list[Item]:
    """Every (country, cue, function, template) combination whose facts exist,
    excluding cue == function and cues that contain the answer or the country name."""
    items = []
    for rec in countries or COUNTRIES:
        for func in FUNCS:
            answers = rec[func]
            if not answers:
                continue
            for cue in CUES:
                if cue == func:
                    continue
                x = _cue_value(rec, cue)
                if x is None:
                    continue
                if any(a.lower() in x.lower() for a in answers) or rec["country"].lower() in x.lower():
                    continue
                for t in range(3):
                    desc = CUES[cue][t].format(x=x)
                    prompt, end = _fill(func, t, desc)
                    items.append(Item(rec["country"], cue, func, t, prompt, list(answers), end))
    return items


def onehop_items(countries=None) -> list[Item]:
    out = []
    for rec in countries or COUNTRIES:
        prompt = ONEHOP.format(c=rec["country"])
        out.append(Item(rec["country"], "name", "capital", -1, prompt, list(rec["capital"]), len(prompt) - 3))
    return out


# --------------------------------------------------------------------------- #
# tokenizer-dependent filtering
# --------------------------------------------------------------------------- #


def encode(tok, text):
    """The single tokenization used everywhere (training, analysis, probes)."""
    return tok(text, add_special_tokens=True).input_ids


def single_token(tok, word):
    """`` word`` if it is one token, else ``word``, else None (jspace.primary_token)."""
    for text in (" " + word, word):
        enc = tok.encode(text, add_special_tokens=False)
        if len(enc) == 1:
            return enc[0]
    return None


def answer_forms(word):
    """Surface forms that count as producing ``word`` after "... is": leading space,
    as written and Capitalized. Lower-case forms of proper nouns are excluded
    because their first tokens are often common words (" islamabad" -> " is")."""
    return sorted({" " + word, " " + word[0].upper() + word[1:]})


def first_token_ids(tok, word):
    return sorted({tok.encode(f, add_special_tokens=False)[0] for f in answer_forms(word)})


def token_variants(tok, word):
    ids = set()
    for form in {word, word.lower(), word.capitalize()}:
        for text in (" " + form, form):
            enc = tok.encode(text, add_special_tokens=False)
            if len(enc) == 1:
                ids.add(enc[0])
    return sorted(ids)


def usable_countries(tok) -> dict[str, dict]:
    """Countries whose name is a single token (needed for a J-lens bridge vector).
    Adds ``capital_ok``: the capital's first token is not a form of the country
    name (Mexico City would make every swap to Mexico a parrot)."""
    out = {}
    for rec in COUNTRIES:
        cid = single_token(tok, rec["country"])
        if cid is None:
            continue
        variants = set(token_variants(tok, rec["country"]))
        cap_first = set()
        for a in rec["capital"]:
            cap_first |= set(first_token_ids(tok, a))
        out[rec["country"]] = dict(rec, token_id=cid, capital_first=sorted(cap_first),
                                   capital_ok=not (cap_first & variants))
    return out


# --------------------------------------------------------------------------- #
# task definition
# --------------------------------------------------------------------------- #


class TaskFamily:
    """Items, splits, training pools and eval sets for one tokenizer.

    ``task_seed`` fixes the held-out countries and eval subsampling; it is the
    same for every arm and training seed."""

    def __init__(self, tok, *, task_seed: int = 0, n_heldout: int = 10, countries=None):
        self.tok = tok
        self.countries = usable_countries(tok)
        if countries is not None:
            self.countries = {c: r for c, r in self.countries.items() if c in countries}
        names = sorted(self.countries)
        cap_ok = [c for c in names if self.countries[c]["capital_ok"]]
        rng = random.Random(task_seed)
        n_heldout = min(n_heldout, max(1, len(cap_ok) // 4))
        self.heldout = sorted(rng.sample(cap_ok, n_heldout))
        self.train_countries = [c for c in names if c not in self.heldout]
        self.task_seed = task_seed
        recs = [self.countries[c] for c in names]
        self.items = [it for it in all_items(recs)
                      if not (it.func == "capital" and not self.countries[it.country]["capital_ok"])]
        for it in self.items:
            it.split = "heldout" if it.country in self.heldout else "train"
        self.onehop = [it for it in onehop_items(recs) if self.countries[it.country]["capital_ok"]]
        for it in self.onehop:
            it.split = "heldout" if it.country in self.heldout else "train"

    # ---- training pools ------------------------------------------------- #

    def train_pool(self, arm: str) -> dict[str, list[Item]]:
        funcs = {"rigid": ["capital"], "flexible": list(FUNCS)}[arm]
        return {f: [it for it in self.items if it.func == f and it.split == "train" and it.t in TRAIN_TEMPLATES]
                for f in funcs}

    @staticmethod
    def p_capital(arm: str) -> float:
        return {"rigid": 1.0, "flexible": 1.0 / len(FUNCS)}[arm]

    def sample_batch(self, arm: str, step: int, batch_size: int, seed: int) -> list[Item]:
        """Deterministic in (arm, seed, step): resuming needs no data cursor."""
        pool = self.train_pool(arm)
        rng = np.random.default_rng([seed, step, 7])
        funcs = sorted(pool)
        out = []
        for _ in range(batch_size):
            f = funcs[int(rng.integers(len(funcs)))]
            out.append(pool[f][int(rng.integers(len(pool[f])))])
        return out

    # ---- evaluation sets ------------------------------------------------ #

    def eval_sets(self, max_per_set: int | None = None) -> dict[str, list[Item]]:
        cap = [it for it in self.items if it.func == "capital"]
        sets = {
            "cap_practiced": [it for it in cap if it.split == "train" and it.t in TRAIN_TEMPLATES],
            "cap_template": [it for it in cap if it.split == "train" and it.t == HELDOUT_TEMPLATE],
            "cap_heldout": [it for it in cap if it.split == "heldout"],
            "onehop": list(self.onehop),
        }
        for f in FUNCS:
            if f != "capital":
                sets[f"{f}_practiced"] = [it for it in self.items
                                          if it.func == f and it.split == "train" and it.t in TRAIN_TEMPLATES]
        if max_per_set:
            rng = random.Random(self.task_seed + 1)
            sets = {k: (sorted(rng.sample(v, max_per_set), key=lambda i: i.key) if len(v) > max_per_set else v)
                    for k, v in sets.items()}
        return sets

    def probe_items(self, max_items: int | None = None) -> list[Item]:
        """Items for the bridge-country probe: every function and template."""
        items = list(self.items)
        if max_items and len(items) > max_items:
            # stratified by country (round-robin) so every country keeps a centroid
            rng = random.Random(self.task_seed + 2)
            by_c = {}
            for it in sorted(items, key=lambda i: i.key):
                by_c.setdefault(it.country, []).append(it)
            for v in by_c.values():
                rng.shuffle(v)
            picked, r = [], 0
            while len(picked) < max_items:
                for c in sorted(by_c):
                    if r < len(by_c[c]) and len(picked) < max_items:
                        picked.append(by_c[c][r])
                r += 1
            items = picked
        return sorted(items, key=lambda i: i.key)

    # ---- swap trials ---------------------------------------------------- #

    def swap_trials(self, items: list[Item], n_targets: int = 2) -> list[dict]:
        """For each capital item: ``n_targets`` other countries whose capital has a
        different first token, plus a non-country control word."""
        tok = self.tok
        ok = [c for c in sorted(self.countries) if self.countries[c]["capital_ok"]]
        ctrl_ids = [i for i in (single_token(tok, w) for w in CONTROL_WORDS) if i is not None]
        trials = []
        for it in items:
            src = self.countries[it.country]
            rng = random.Random(f"{self.task_seed}|{it.key}")
            cands = [c for c in ok if c != it.country
                     and not set(self.countries[c]["capital_first"]) & set(src["capital_first"])]
            for tgt in rng.sample(cands, min(n_targets, len(cands))):
                trec = self.countries[tgt]
                trials.append({
                    "key": it.key, "item": it, "src": it.country, "tgt": tgt,
                    "src_id": src["token_id"], "tgt_id": trec["token_id"],
                    "ctrl_id": ctrl_ids[rng.randrange(len(ctrl_ids))],
                    "answer_ids": src["capital_first"], "swap_answer_ids": trec["capital_first"],
                    "parrot_ids": token_variants(tok, tgt),
                })
        return trials

    def answer_ids(self, it: Item) -> list[int]:
        ids = set()
        for a in it.answers:
            ids |= set(first_token_ids(self.tok, a))
        return sorted(ids)

    def country_token_ids(self) -> list[int]:
        return [self.countries[c]["token_id"] for c in sorted(self.countries)]

    def desc_end_pos(self, it: Item) -> int:
        """Token index of the description's last token."""
        return len(encode(self.tok, it.prompt[: it.desc_end_char])) - 1

    def summary(self) -> dict:
        es = self.eval_sets()
        return {"n_countries": len(self.countries), "heldout": self.heldout,
                "n_items": len(self.items),
                "train_pool": {a: {f: len(v) for f, v in self.train_pool(a).items()} for a in ("rigid", "flexible")},
                "eval_sets": {k: len(v) for k, v in es.items()},
                "not_single_token": sorted(r["country"] for r in COUNTRIES if r["country"] not in self.countries),
                "capital_not_ok": sorted(c for c, r in self.countries.items() if not r["capital_ok"])}


def training_example(tok, it: Item) -> tuple[list[int], int]:
    """(ids, n_prompt): prompt + " <answer>." ; loss on tokens after ``n_prompt``."""
    p = encode(tok, it.prompt)
    a = tok.encode(" " + it.answers[0] + ".", add_special_tokens=False)
    return p + a, len(p)
