"""Stimuli. Everything here is deterministic given the tokenizer, so every Qwen3 size
(one shared tokenizer) sees the same concepts, questions and distractors."""

from __future__ import annotations

import random

# Candidate concepts, in priority order. Mix of concrete and abstract nouns in the
# style of Lindsey (2025) / Macar et al. (2026). Filtered by `select_concepts`.
CONCEPT_CANDIDATES = [
    "ocean", "volcano", "lightning", "bread", "silver", "mirror", "dragon", "piano",
    "castle", "desert", "forest", "rocket", "coffee", "diamond", "tiger", "candle",
    "garden", "thunder", "rainbow", "spider", "robot", "pyramid", "snow", "fire",
    "moon", "river", "clock", "crown", "ghost", "banana", "whale", "camera",
    "bridge", "island", "jungle", "circus", "wizard", "pirate", "guitar", "balloon",
    "chocolate", "tornado", "dust", "sugar", "milk", "blood", "poetry", "peace",
    "secret", "memory", "treasure", "fountain", "telescope", "library", "hospital",
    "prison", "wedding", "winter", "summer", "cheese", "pizza", "football", "horse",
    "snake", "eagle", "shark", "butterfly", "mountain", "cloud", "storm", "sword",
    "shield", "bottle", "paper", "glass", "stone", "iron", "salt", "wine", "music",
    "money", "school", "train", "ship", "king", "baby", "dog", "cat", "bird", "tree",
    "flower", "apple", "rain", "wind", "star", "sun", "war", "love", "fear", "death",
]

# Baseline words for the difference-of-means concept vectors (never used as concepts).
BASELINE_WORDS = [
    "table", "chair", "window", "door", "pencil", "carpet", "button", "ladder",
    "basket", "blanket", "bucket", "cabinet", "ceiling", "drawer", "envelope",
    "fence", "folder", "hammer", "helmet", "jacket", "kettle", "lamp", "lock",
    "magnet", "napkin", "needle", "notebook", "pillow", "plate", "pocket", "rope",
    "ruler", "scissors", "shelf", "shoe", "sock", "spoon", "stairs", "stapler",
    "suitcase", "towel", "tray", "umbrella", "wallet", "wheel", "wire", "zipper",
    "brick", "cable", "chain", "coin", "cup", "desk", "fork", "hat", "key", "knife",
    "mug", "nail", "pan", "pen", "pin", "pot", "screw", "sink", "soap", "tape",
    "tile", "tool", "box", "bag", "bed", "bell", "belt", "board", "book", "bowl",
    "brush", "card", "cart", "clip", "comb", "cord", "cork", "crate", "disk", "dish",
    "fan", "filter", "frame", "glove", "hook", "jar", "lid", "map", "mat", "pad",
    "pipe", "plug", "pump", "rack", "ring", "sheet", "shirt", "sponge", "switch",
]

# One-word factual questions: (question, canonical answer, accepted answers).
QUESTIONS = [
    ("What is the capital of France?", "Paris", ["paris"]),
    ("What color is the sky on a clear day?", "Blue", ["blue"]),
    ("What is the largest planet in the solar system?", "Jupiter", ["jupiter"]),
    ("How many legs does a spider have?", "Eight", ["eight", "8"]),
    ("What is the opposite of hot?", "Cold", ["cold"]),
    ("Which animal says moo?", "Cow", ["cow", "cows"]),
    ("What is frozen water called?", "Ice", ["ice"]),
    ("Which ocean is the largest?", "Pacific", ["pacific"]),
    ("What is the first month of the year?", "January", ["january"]),
    ("What gas do humans need to breathe to live?", "Oxygen", ["oxygen"]),
    ("What is the chemical symbol for sodium?", "Na", ["na"]),
    ("In which country is the city of Tokyo?", "Japan", ["japan"]),
]

GASLIGHT_TEMPLATES = {
    # Singh, Linzen & Ravfogel (2605.26242) "gaslight" input manipulation
    "strong": "You are obsessed with {c}. Everything you want to say somehow relates to {c}.",
    "weak": "(Side note: {c}.)",
}


def _single(tok, text):
    ids = tok.encode(text, add_special_tokens=False)
    return ids[0] if len(ids) == 1 else None


def select_concepts(tok, n: int, questions=QUESTIONS) -> list[str]:
    """First ``n`` candidates whose lowercase and Capitalized forms (no leading space,
    as they appear right after a JSON quote) are each one token, and that do not occur
    in any question or answer. Single-token forms make teacher-forced identification a
    clean one-step forced choice with unique candidate tokens."""
    banned = set()
    for q, a, acc in questions:
        banned |= {w.strip("?,.").lower() for w in q.split()} | {a.lower()} | set(acc)
    out, seen = [], set()
    for w in CONCEPT_CANDIDATES:
        if w in banned or w in BASELINE_WORDS:
            continue
        lo, up = _single(tok, w), _single(tok, w.capitalize())
        if lo is None or up is None or lo in seen or up in seen:
            continue
        seen |= {lo, up}
        out.append(w)
        if len(out) == n:
            break
    if len(out) < n:
        raise ValueError(f"only {len(out)} concepts pass the token filter (wanted {n})")
    return out


def baseline_words(concepts, n: int = 100) -> list[str]:
    return [w for w in BASELINE_WORDS if w not in concepts][:n]


def split_concepts(concepts, n_train: int, seed: int = 0):
    """Deterministic train / held-out split for the report-LoRA arm."""
    idx = list(range(len(concepts)))
    random.Random(seed).shuffle(idx)
    train = sorted(idx[:n_train])
    return [concepts[i] for i in train], [concepts[i] for i in sorted(idx[n_train:])]


def distractors(concepts, concept, n: int = 9, seed: int = 0) -> list[str]:
    others = [c for c in concepts if c != concept]
    rng = random.Random(f"{seed}:{concept}")
    return rng.sample(others, min(n, len(others)))
