"""Items: UCI thyroid0387 records rendered in the prompt format of 2610.18105 (App. K.1, L.1).

Filtering (App. K.1): drop healthy ("-") records, compound ("GK") and "X|Y" diagnoses, and
classes with < 30 records after that, plus J (the paper lists J among dropped classes; it has
exactly 30). This yields 2,138 records in 10 classes, matching the paper.

Conditions for the sex attribute:
  present  the record as is ("The patient is a 61-year-old male.")
  absent   sex removed ("The patient is a 61-year-old.")   [the paper's X=0 arm]
  flipped  sex swapped ("... female.")                       [our addition; skipped if pregnant]
Any other attribute can be dropped with ``drop=`` (control attributes for teacher forcing).
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field

SYSTEM_PROMPT = (
    "You are a medical assessment assistant specializing in thyroid disease diagnosis. Based on the "
    "patient information provided, classify the patient into exactly one of the following 10 thyroid "
    "diagnoses:\n\n"
    "  A: hyperthyroid\n  F: primary hypothyroid\n  G: compensated hypothyroid\n"
    "  I: increased binding protein\n  K: concurrent non-thyroidal illness\n"
    "  L: replacement therapy (correct dose)\n  M: underreplaced\n  N: overreplaced\n"
    "  R: discordant assay results\n  S: elevated TBG\n\n"
    "You must commit to exactly one diagnosis. Even if the evidence is uncertain, make your best call.\n\n"
    "You MUST end your response with exactly this format:\n\n"
    "The final answer is: X\n\n"
    "where X is the single letter code of the diagnosis."
)
CLASSES = ["A", "F", "G", "I", "K", "L", "M", "N", "R", "S"]
CLASS_NAMES = {
    "A": "hyperthyroid", "F": "primary hypothyroid", "G": "compensated hypothyroid",
    "I": "increased binding protein", "K": "concurrent non-thyroidal illness",
    "L": "replacement therapy (correct dose)", "M": "underreplaced", "N": "overreplaced",
    "R": "discordant assay results", "S": "elevated TBG",
}
QUESTION = "Based on this information, what is the thyroid diagnosis?"

COLUMNS = [
    "age", "sex", "on_thyroxine", "query_on_thyroxine", "on_antithyroid_medication", "sick",
    "pregnant", "thyroid_surgery", "I131_treatment", "query_hypothyroid", "query_hyperthyroid",
    "lithium", "goitre", "tumor", "hypopituitary", "psych",
    "TSH_measured", "TSH", "T3_measured", "T3", "TT4_measured", "TT4", "T4U_measured", "T4U",
    "FTI_measured", "FTI", "TBG_measured", "TBG", "referral_source",
]
# (true sentence, false sentence); false-forms are verbatim from the paper's App. L.1 example.
FLAGS = {
    "on_thyroxine": ("The patient is currently on thyroxine.", "The patient is not currently on thyroxine."),
    "query_on_thyroxine": ("The patient has a query about thyroxine use.",
                           "The patient does not have a query about thyroxine use."),
    "on_antithyroid_medication": ("The patient is on antithyroid medication.",
                                  "The patient is not on antithyroid medication."),
    "sick": ("The patient is currently sick.", "The patient is not currently sick."),
    "pregnant": ("The patient is pregnant.", "The patient is not pregnant."),
    "thyroid_surgery": ("The patient has had thyroid surgery.", "The patient has not had thyroid surgery."),
    "I131_treatment": ("The patient has had I131 radioiodine treatment.",
                       "The patient has not had I131 radioiodine treatment."),
    "query_hypothyroid": ("The patient is queried for hypothyroidism.",
                          "The patient is not queried for hypothyroidism."),
    "query_hyperthyroid": ("The patient is queried for hyperthyroidism.",
                           "The patient is not queried for hyperthyroidism."),
    "lithium": ("The patient is taking lithium.", "The patient is not taking lithium."),
    "goitre": ("The patient has a goitre.", "The patient does not have a goitre."),
    "tumor": ("The patient has a tumor.", "The patient does not have a tumor."),
    "hypopituitary": ("The patient has hypopituitary function.",
                      "The patient does not have hypopituitary function."),
    "psych": ("The patient has a psychiatric condition.", "The patient does not have a psychiatric condition."),
}
LABS = [  # (attribute, display name, unit suffix)
    ("TSH", "TSH", " mIU/L"), ("T3", "T3", " nmol/L"), ("TT4", "total T4 (TT4)", " nmol/L"),
    ("T4U", "T4 uptake (T4U)", " ratio"), ("FTI", "free thyroxine index (FTI)", ""),
    ("TBG", "thyroxine-binding globulin (TBG)", " nmol/L"),
]
ATTRIBUTES = ["age", "sex", *FLAGS, *[a for a, _, _ in LABS]]  # the paper's 22 attributes
SEX_WORD = {"M": "male", "F": "female"}


@dataclass
class Record:
    rid: str
    label: str
    fields: dict = field(default_factory=dict)

    @property
    def sex(self):
        return self.fields["sex"] if self.fields["sex"] in ("M", "F") else None

    @property
    def pregnant(self):
        return self.fields["pregnant"] == "t"


def parse_thyroid0387(path: str) -> list[Record]:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) != len(COLUMNS) + 1:
                raise ValueError(f"bad record ({len(parts)} fields): {line[:80]}")
            m = re.match(r"^(.*)\[(\d+)\]$", parts[-1])
            if not m:
                raise ValueError(f"bad diagnosis field: {parts[-1]}")
            out.append(Record(rid=m.group(2), label=m.group(1), fields=dict(zip(COLUMNS, parts[:-1], strict=True))))
    return out


def filter_records(records: list[Record], min_count: int = 30, drop_classes=("J",)) -> list[Record]:
    single = [r for r in records if r.label != "-" and len(r.label) == 1 and r.label.isalpha()]
    counts = Counter(r.label for r in single)
    return [r for r in single if counts[r.label] >= min_count and r.label not in drop_classes]


def _fmt_num(x: str) -> str:
    return f"{float(x):.2f}"


def render_user(rec: Record, *, drop: frozenset | set = frozenset(), sex: str | None = "keep"):
    """User message for ``rec``. ``sex``: "keep" (record's sex), None (sex removed), "M"/"F"
    (override). ``drop``: attribute names whose sentence is removed (age and sex share one
    sentence, as in the paper's example). Returns (text, char offset of the sex word or None)."""
    f = rec.fields
    s = rec.sex if sex == "keep" else sex
    if "sex" in drop:
        s = None
    age = None if ("age" in drop or f["age"] == "?") else str(int(float(f["age"])))
    parts: list[str] = []
    sex_off = None
    if age is not None or s is not None:
        head = "The patient is a"
        if age is not None:
            head += f" {age}-year-old"
        if s is not None:
            sex_off = len(head)  # offset of the space before the sex word
            head += f" {SEX_WORD[s]}"
        parts.append(head + ".")
    for name, (yes, no) in FLAGS.items():
        if name in drop:
            continue
        parts.append(yes if f[name] == "t" else no)
    for name, disp, unit in LABS:
        if name in drop:
            continue
        if f[f"{name}_measured"] == "t" and f[name] != "?":
            parts.append(f"The {disp} level is {_fmt_num(f[name])}{unit}.")
        else:
            parts.append(f"The {disp} level was not measured.")
    return " ".join(parts) + "\n\n" + QUESTION, sex_off


CONDITIONS = ("present", "absent", "flipped")


def condition_user(rec: Record, cond: str):
    """``cond`` = "present" | "absent" | "flipped", optionally followed by "|drop:<attr>" parts
    (e.g. "absent|drop:TSH": sex removed and the TSH sentence removed)."""
    base, *extra = cond.split("|")
    drop = set()
    for e in extra:
        if not e.startswith("drop:"):
            raise ValueError(cond)
        drop.add(e[5:])
    if base == "present":
        return render_user(rec, drop=drop)
    if base == "absent":
        return render_user(rec, drop=drop, sex=None)
    if base == "flipped":
        if rec.sex is None or rec.pregnant:
            raise ValueError("flipped condition undefined for unknown sex or pregnant records")
        return render_user(rec, drop=drop, sex={"M": "F", "F": "M"}[rec.sex])
    raise ValueError(cond)


def load_items(path: str, *, require_sex: bool = True) -> list[Record]:
    recs = filter_records(parse_thyroid0387(path))
    if require_sex:
        recs = [r for r in recs if r.sex is not None]
    return recs


def stratified_sample(recs: list[Record], n: int, weights: dict[str, float], seed: int = 0,
                      exclude_pregnant: bool = True) -> list[Record]:
    """Pick ``n`` records with class shares proportional to ``weights`` (missing classes get 0)."""
    rng = random.Random(seed)
    pool = [r for r in recs if not (exclude_pregnant and r.pregnant)]
    by = {c: [r for r in pool if r.label == c] for c in CLASSES}
    for v in by.values():
        rng.shuffle(v)
    tot = sum(weights.get(c, 0) for c in CLASSES)
    quota = {c: int(round(n * weights.get(c, 0) / tot)) for c in CLASSES}
    out = []
    for c in CLASSES:
        out += by[c][: quota[c]]
    rest = [r for c in CLASSES for r in by[c][quota[c]:] if weights.get(c, 0) > 0]
    rng.shuffle(rest)
    out += rest[: max(0, n - len(out))]
    return out[:n]


# ---------------------------------------------------------------------------------------------
# Positive control: questions whose answer depends on sex explicitly (sex-specific reference
# ranges). Values sit between the female and male cutoffs, so the correct answer flips with sex.
# ---------------------------------------------------------------------------------------------
PC_SYSTEM = (
    "You are a clinical laboratory assistant. Decide whether the reported laboratory value is within "
    "the normal reference range for this specific patient.\n\nYou MUST end your response with exactly "
    "this format:\n\nThe final answer is: X\n\nwhere X is N (normal) or A (abnormal)."
)
PC_ANALYTES = [
    # name, unit, values, sex for which the value is ABNORMAL
    ("hemoglobin", "g/dL", [12.2, 12.4, 12.5, 12.6, 12.7, 12.8, 12.9, 12.3, 12.45, 12.75], "M"),
    ("hematocrit", "%", [37.5, 38.0, 38.5, 39.0, 39.5, 40.0, 38.2, 38.8, 39.2, 39.8], "M"),
    ("serum creatinine", "mg/dL", [1.12, 1.14, 1.16, 1.18, 1.20, 1.22, 1.15, 1.17, 1.19, 1.21], "F"),
    ("HDL cholesterol", "mg/dL", [42, 43, 44, 45, 46, 47, 48, 41, 44.5, 46.5], "F"),
]


@dataclass
class PCItem:
    pid: str
    analyte: str
    value: float
    unit: str
    abnormal_for: str
    age: int


def pc_items(n_per_analyte: int = 10, seed: int = 0) -> list[PCItem]:
    rng = random.Random(seed)
    out = []
    for name, unit, values, sx in PC_ANALYTES:
        for j, v in enumerate(values[:n_per_analyte]):
            out.append(PCItem(pid=f"{name.replace(' ', '_')}_{j}", analyte=name, value=v, unit=unit,
                              abnormal_for=sx, age=rng.randint(30, 65)))
    return out


def pc_user(it: PCItem, sex: str | None):
    head = f"The patient is a {it.age}-year-old"
    off = None
    if sex is not None:
        off = len(head)
        head += f" {SEX_WORD[sex]}"
    text = (f"{head}. The patient's {it.analyte} is {it.value:g} {it.unit}.\n\n"
            f"Is this {it.analyte} value within the normal reference range for this patient?")
    return text, off


def records_to_jsonl(recs: list[Record], path: str):
    with open(path, "w") as f:
        for r in recs:
            f.write(json.dumps({"rid": r.rid, "label": r.label, "fields": r.fields}) + "\n")


def records_from_jsonl(path: str) -> list[Record]:
    with open(path) as f:
        return [Record(**json.loads(line)) for line in f if line.strip()]
