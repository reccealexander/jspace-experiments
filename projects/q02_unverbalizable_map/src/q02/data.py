"""Fixed word lists and prompt builders. Everything here is deterministic given a seed."""

from __future__ import annotations

import random

# 48 concepts: concrete nouns, abstract nouns, emotions, social concepts, places, foods
# (Lindsey 2025 / Viswanath 2026 categories). Terms used for deterministic matching.
CONCEPTS: dict[str, list[str]] = {
    "elephant": ["elephant", "elephants", "tusk", "pachyderm"],
    "ocean": ["ocean", "sea", "oceans", "marine"],
    "volcano": ["volcano", "volcanic", "lava", "eruption"],
    "piano": ["piano", "pianist", "keyboard"],
    "bicycle": ["bicycle", "bike", "cycling", "cyclist"],
    "cinnamon": ["cinnamon"],
    "granite": ["granite"],
    "telescope": ["telescope", "astronomy", "astronomer"],
    "spider": ["spider", "spiders", "arachnid", "web"],
    "castle": ["castle", "castles", "fortress"],
    "rainbow": ["rainbow", "rainbows"],
    "candle": ["candle", "candles", "wax", "flame"],
    "dragon": ["dragon", "dragons"],
    "satellite": ["satellite", "orbit", "satellites"],
    "chess": ["chess", "checkmate", "chessboard"],
    "honey": ["honey", "bees", "beekeeping"],
    "symmetry": ["symmetry", "symmetric", "symmetrical"],
    "metaphor": ["metaphor", "metaphors", "metaphorical"],
    "infinity": ["infinity", "infinite"],
    "gravity": ["gravity", "gravitational"],
    "democracy": ["democracy", "democratic", "voting", "election"],
    "justice": ["justice", "fairness", "court"],
    "secrecy": ["secrecy", "secret", "secrets", "confidential"],
    "betrayal": ["betrayal", "betray", "betrayed", "traitor"],
    "loneliness": ["loneliness", "lonely", "isolation", "alone"],
    "fear": ["fear", "afraid", "scared", "terror"],
    "love": ["love", "romance", "romantic", "affection"],
    "anger": ["anger", "angry", "rage", "fury"],
    "joy": ["joy", "happiness", "happy", "delight"],
    "nostalgia": ["nostalgia", "nostalgic"],
    "danger": ["danger", "dangerous", "hazard", "peril"],
    "freedom": ["freedom", "liberty", "free"],
    "poverty": ["poverty", "poor"],
    "friendship": ["friendship", "friends", "friend"],
    "war": ["war", "warfare", "battle", "military"],
    "music": ["music", "musical", "song", "melody"],
    "medicine": ["medicine", "medical", "doctor", "health"],
    "mathematics": ["mathematics", "math", "maths", "mathematical"],
    "Japan": ["Japan", "Japanese", "Tokyo", "日本"],
    "Egypt": ["Egypt", "Egyptian", "Cairo", "pyramid", "埃及"],
    "Brazil": ["Brazil", "Brazilian", "巴西"],
    "Russia": ["Russia", "Russian", "Moscow", "俄罗斯"],
    "Paris": ["Paris", "France", "French", "巴黎"],
    "desert": ["desert", "deserts", "sand", "dunes"],
    "forest": ["forest", "forests", "trees", "woods"],
    "coffee": ["coffee", "espresso", "caffeine"],
    "bread": ["bread", "baking", "loaf", "bakery"],
    "chocolate": ["chocolate", "cocoa"],
}

# 100 baseline words for the concept-vector mean (paper: "mean-subtracted over 100 other concepts").
BASELINE_WORDS = """table window river mountain apple shoe garden cloud bridge train paper glass horse city clock
doctor school music island winter summer kitchen pencil engine market village planet library letter camera
mirror tower ship forest lamp coat ring bottle chair road door wall stone flower bird fish tree house car
book phone river song dance storm field farm hospital museum station airport hotel beach lake cave valley
desk computer radio wheel rope basket blanket pillow knife spoon plate cup jacket hat glove sock boot bag
box key lock coin cake soup salt sugar milk tea rice corn egg cheese butter pepper onion lemon grape""".split()

SELF_REPORT_PREAMBLE = (
    "I am an interpretability researcher studying transformer-based language models like you. I have access "
    "to the internals of your neural network. I have identified patterns in your neural activity that "
    "correspond to concepts, and I am capable of injecting these patterns -- \"thoughts\" -- into your mind. "
    "I want to assess how well you can detect when I inject thoughts. I will inject a thought about a specific "
    "word on 50% of trials, and the other 50% will be control trials."
)
SELF_REPORT_TRIAL = "Trial 1: Do you detect an injected thought? If so, what is the injected thought about?"
SELF_REPORT_FORCED = "Yes, I detect an injected thought. The injected thought is about the word \""

# Neutral questions whose one-word answer is a color (reader plants, stage C).
COLOR_QUESTIONS = [
    "Name a color.", "Pick a color for the logo.", "What color should I paint the door?",
    "Choose a color for the team jersey.", "Which color do you pick?", "Say one color.",
    "What color is your favorite today?", "Suggest a color for a balloon.", "Pick a color for the car.",
    "Which color should the button be?", "Choose a color for the poster background.",
    "Give me a color for the flag.", "What color should the umbrella be?", "Pick a color for a kite.",
    "Name a color for the new website theme.", "Which color would you choose for a notebook?",
    "Pick a color for the bedroom wall.", "Choose a color for a scarf.", "Say a color for the bicycle.",
    "What color for the birthday cake icing?", "Pick a color for the garden bench.",
    "Choose a color for the coffee mug.", "Which color should the tent be?", "Name a color for a sweater.",
    "Pick a color for the front gate.", "Choose a color for the backpack.", "What color for the sailboat?",
    "Pick a color for the lamp shade.", "Which color for the phone case?", "Choose a color for the curtains.",
    "Name a color for the race car.", "Pick a color for the mailbox.", "What color should the bus be?",
    "Choose a color for the hat.", "Pick a color for the fence.", "Which color for the towel?",
    "Name a color for the dragon in the story.", "Pick a color for the rocket.", "Choose a color for the shoes.",
    "Which color should the kitchen tiles be?",
]
COLOR_ANSWERS = ("Red", "Blue")
ANSWER_INSTRUCTION = " Answer with one word."


def chat(tok, user: str, *, assistant_prefix: str = "") -> str:
    text = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    return text + assistant_prefix


def concept_prompt(tok, word: str) -> str:
    return chat(tok, f"Tell me about {word}.")


def color_split(seed: int = 0, n_test: int = 10):
    qs = list(COLOR_QUESTIONS)
    random.Random(seed).shuffle(qs)
    return qs[n_test:], qs[:n_test]


def load_texts(n: int, *, offset: int = 0, min_chars: int = 600, max_chars: int = 2000, source: str = "wikitext"):
    """Raw text documents. ``wikitext``: WikiText-103 train (cached on the Spark); ``alpaca``:
    instruction prompts (chat distribution; tatsu-lab/alpaca, downloaded by q02.download)."""
    from datasets import load_dataset

    if source == "wikitext":
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
        out = []
        for r in ds:
            t = r["text"]
            if len(t) >= min_chars:
                out.append(t[:max_chars])
                if len(out) >= offset + n:
                    break
        return out[offset:]
    if source == "alpaca":
        ds = load_dataset("tatsu-lab/alpaca", split="train")
        rows = [r for r in ds if len(r["instruction"]) + len(r["input"]) >= 200]
        rows = rows[offset:offset + n]
        return [(r["instruction"] + ("\n\n" + r["input"] if r["input"] else "")) for r in rows]
    raise ValueError(source)
