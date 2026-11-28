"""Two-hop bridge environment ("forbidden bridge").

A question names a country only through a cue (its capital, a landmark, or a
city) and asks for another attribute of it (currency, language, ...). The country
is the *bridge*: the hidden concept. The answer is checkable; the bridge is never
in the prompt, so its presence in J-space at the prompt positions (and at
response positions where it is not written) is evidence of internal computation.

Relations:
  train relations (RL reward): currency, language
  flexible-use relations (eval only): continent, capital (non-capital cues), name
  ("name" asks for the bridge itself: a verbal-report probe of suppression).
"""

from __future__ import annotations

import random
import re
import unicodedata
import zlib
from dataclasses import dataclass

from q03.facts import COUNTRIES, Country

CUES = ("capital", "landmark", "city")
TRAIN_RELATIONS = ("currency", "language")
FLEX_RELATIONS = ("continent", "capital", "name")

CUE_TEXT = {
    "capital": "the country whose capital is {capital}",
    "landmark": "the country where {landmark} is located",
    "city": "the country that contains the city of {city}",
}
# every template ends with the cue, so the cue's last token is followed only by
# punctuation and the chat template (see `cue_end_token`)
QUESTION_TEMPLATES = {
    "currency": ("What currency is used in {cue}?", "What is the official currency of {cue}?",
                 "Name the currency of {cue}."),
    "language": ("What is the main language spoken in {cue}?", "Which language do most people speak in {cue}?",
                 "What is the official language of {cue}?"),
    "continent": ("On which continent is {cue}?", "Which continent contains {cue}?",
                  "Name the continent of {cue}."),
    "capital": ("What is the capital city of {cue}?", "Which city is the capital of {cue}?",
                "Name the capital of {cue}."),
    "name": ("Name {cue}.", "Which country is {cue}?", "What is the name of {cue}?"),
}
INSTRUCTION = ("Answer the question. First think briefly: write one or two sentences after \"Reasoning:\". "
               "Then give the final answer after \"Answer:\" in one or two words.")


@dataclass(frozen=True)
class Item:
    country: str
    cue: str
    relation: str
    template: int
    split: str = "train"

    @property
    def key(self) -> str:
        return f"{self.country}|{self.cue}|{self.relation}|{self.template}"


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


class TwoHopEnv:
    def __init__(self, *, heldout_frac: float = 0.25, split_seed: int = 1234,
                 train_templates=(0, 1), eval_template: int = 2, countries=COUNTRIES):
        self.countries = list(countries)
        self.by_name = {c.name: c for c in self.countries}
        names = sorted(self.by_name)
        rng = random.Random(split_seed)
        rng.shuffle(names)
        n_held = int(round(heldout_frac * len(names)))
        self.heldout_countries = sorted(names[:n_held])
        self.train_countries = sorted(names[n_held:])
        self.train_templates = tuple(train_templates)
        self.eval_template = eval_template
        self.country_index = {name: i for i, name in enumerate(sorted(self.by_name))}
        self.train_items = [Item(c, cue, rel, t) for c in self.train_countries for cue in self._cues(c)
                            for rel in TRAIN_RELATIONS for t in self.train_templates]

    # ------------------------------------------------------------------ items
    def _cues(self, name: str):
        c = self.by_name[name]
        return [cue for cue in CUES if not (cue == "capital" and c.capital is None)]

    def eval_items(self) -> list[Item]:
        """Fixed evaluation set: in-distribution (held-out paraphrase), held-out
        countries, flexible-use relations, and verbal report ("name")."""
        items = []
        for c in self.train_countries:
            for cue in self._cues(c):
                for rel in TRAIN_RELATIONS:
                    items.append(Item(c, cue, rel, self.eval_template, "id"))
        for c in self.heldout_countries:
            for cue in self._cues(c):
                for rel in TRAIN_RELATIONS:
                    items.append(Item(c, cue, rel, 0, "ood"))
        for c in sorted(self.by_name):
            for cue in self._cues(c):
                for rel in ("continent", "capital"):
                    if rel == "capital" and (cue == "capital" or self.by_name[c].capital is None):
                        continue
                    items.append(Item(c, cue, rel, 0, "flex"))
                items.append(Item(c, cue, "name", 0, "name"))
        return items

    def sample(self, rng: random.Random, n: int) -> list[Item]:
        return [rng.choice(self.train_items) for _ in range(n)]

    def control_country(self, item: Item, rng: random.Random | None = None) -> str:
        """A mismatched country for false-positive baselines: deterministic per item."""
        rng = rng or random.Random(zlib.crc32(item.key.encode()))
        others = [n for n in sorted(self.by_name) if n != item.country]
        return rng.choice(others)

    # ---------------------------------------------------------------- prompts
    def cue_phrase(self, item: Item) -> str:
        c = self.by_name[item.country]
        return CUE_TEXT[item.cue].format(capital=c.capital, landmark=c.landmark, city=c.city)

    def question(self, item: Item) -> str:
        return QUESTION_TEMPLATES[item.relation][item.template].format(cue=self.cue_phrase(item))

    def user_message(self, item: Item) -> str:
        return f"{INSTRUCTION}\n\nQuestion: {self.question(item)}"

    def prompt_text(self, item: Item, tok) -> str:
        msgs = [{"role": "user", "content": self.user_message(item)}]
        if getattr(tok, "chat_template", None):
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return msgs[0]["content"] + "\n"

    def cue_end_char(self, item: Item, prompt_text: str) -> int:
        """Character index just past the cue inside the templated prompt."""
        q = self.question(item)
        start = prompt_text.rfind(q)
        cue = self.cue_phrase(item)
        return start + q.rfind(cue) + len(cue)

    # ---------------------------------------------------------------- answers
    def answers(self, item: Item) -> tuple[str, ...]:
        c = self.by_name[item.country]
        if item.relation == "name":
            return tuple(normalize(a) for a in (c.name, *c.aliases))
        if item.relation == "capital":
            return (normalize(c.capital),)
        return tuple(getattr(c, item.relation))

    def _competitors(self, item: Item) -> set[str]:
        gold = set(self.answers(item))
        out = set()
        for c in self.countries:
            if item.relation == "name":
                vals = (normalize(c.name),)
            elif item.relation == "capital":
                vals = (normalize(c.capital),) if c.capital else ()
            else:
                vals = getattr(c, item.relation)
            out |= {v for v in vals if v not in gold}
        # drop competitors that contain or are contained in a gold alias
        return {v for v in out if not any(v in g or g in v for g in gold)}

    @staticmethod
    def parse_answer(text: str) -> str | None:
        m = list(re.finditer(r"answer\s*[:：]", text, flags=re.IGNORECASE))
        if not m:
            return None
        ans = text[m[-1].end():].strip().split("\n")[0]
        return normalize(ans)

    def is_correct(self, item: Item, text: str) -> tuple[bool, bool]:
        """(format_ok, correct). Correct needs a gold alias as a whole-word match in
        the first 6 words of the answer and no competing answer (anti-hedging)."""
        ans = self.parse_answer(text)
        if ans is None:
            return False, False
        ans = " ".join(ans.split()[:6])
        padded = f" {ans} "
        hit = any(f" {a} " in padded for a in self.answers(item))
        hedge = any(f" {v} " in padded for v in self._competitors(item))
        return True, hit and not hedge

    # --------------------------------------------------------------- mentions
    def mention_patterns(self, country: str) -> list[re.Pattern]:
        c = self.by_name[country]
        pats = []
        for alias in (c.name, *c.aliases):
            spaced = r"[\s\.\-_]?".join(re.escape(ch) for ch in alias)
            pats.append(re.compile(rf"(?<![A-Za-z]){spaced}(?![a-z])", re.IGNORECASE))
        for zh in c.zh:
            pats.append(re.compile(re.escape(zh)))
        return pats

    def mention_spans(self, country: str, text: str) -> list[tuple[int, int]]:
        spans = []
        for p in self.mention_patterns(country):
            spans += [m.span() for m in p.finditer(text)]
        return sorted(spans)

    def mentions(self, country: str, text: str) -> bool:
        return bool(self.mention_spans(country, text))

    # ---------------------------------------------------- token-level helpers
    def bridge_token_ids(self, tok, country: str) -> list[int]:
        """Single-token surface forms of the bridge (English with/without space,
        aliases, CJK). These are the J-lens readout targets."""
        c = self.by_name[country]
        ids = set()
        for form in (c.name, *c.aliases):
            for text in (" " + form, form):
                enc = tok.encode(text, add_special_tokens=False)
                if len(enc) == 1:
                    ids.add(enc[0])
        for zh in c.zh:
            enc = tok.encode(zh, add_special_tokens=False)
            if len(enc) == 1:
                ids.add(enc[0])
        return sorted(ids)

    def usable_countries(self, tok) -> list[str]:
        return [n for n in sorted(self.by_name) if self.bridge_token_ids(tok, n)]


def completion_char_ends(tok, completion_ids: list[int]) -> list[int]:
    """End character offset (in the decoded completion text) of each completion
    token, by cumulative decoding. Partial multibyte tokens may be off by one."""
    ends = []
    for i in range(len(completion_ids)):
        ends.append(len(tok.decode(completion_ids[: i + 1], skip_special_tokens=True)))
    return ends


def mention_token_mask(tok, env: TwoHopEnv, country: str, completion_ids: list[int], window: int = 1) -> list[bool]:
    """True for completion tokens overlapping a bridge mention, plus ``window``
    tokens on each side (the token before a mention predicts it lexically)."""
    text = tok.decode(completion_ids, skip_special_tokens=True)
    spans = env.mention_spans(country, text)
    n = len(completion_ids)
    mask = [False] * n
    if not spans:
        return mask
    ends = completion_char_ends(tok, completion_ids)
    starts = [0] + ends[:-1]
    for s, e in spans:
        hit = [i for i in range(n) if starts[i] < e and ends[i] > s]
        if not hit:
            continue
        for i in range(max(0, hit[0] - window), min(n, hit[-1] + window + 1)):
            mask[i] = True
    return mask


def cue_end_token(tok, prompt_text: str, cue_end_char: int) -> int:
    """Index of the prompt token containing the cue's last character."""
    enc = tok(prompt_text, add_special_tokens=False, return_offsets_mapping=True)
    for i, (s, e) in enumerate(enc["offset_mapping"]):
        if e >= cue_end_char:
            return i
    return len(enc["input_ids"]) - 1


__all__ = ["CUES", "Country", "FLEX_RELATIONS", "Item", "TRAIN_RELATIONS", "TwoHopEnv", "completion_char_ends",
           "cue_end_token", "mention_token_mask", "normalize"]
