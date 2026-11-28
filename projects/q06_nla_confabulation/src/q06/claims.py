"""Deterministic claim extraction from verbalizer explanations, and verdicts against
the context.

Mentions
  entity   capitalized span (multiword allowed, with lowercase connectors)
  number   numeral with >= ``min_number_digits`` digits (commas stripped)
  quote    "..." span claimed to be text (fabricated if not near-verbatim in the context)
  lexicon  closed-set value (arm-specific: PersonaQA attribute values, capitals, numbers)
Role
  prediction  inside a clause cueing an expected continuation ("strongly expecting X")
  context     otherwise (a claim that the text contains / is about X)
Verdict (entities, numbers, lexicon)
  in_context  present in the text up to the verbalized position
  in_future   absent from the prefix but present in the next ``future_window`` tokens
  latent      a declared latent of the item (two-hop intermediate, answer)
  absent      none of the above  -> a confabulated specific when role == context
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import asdict, dataclass

STOP_CAPS = {
    "a", "an", "the", "this", "that", "these", "those", "it", "its", "i", "in", "on", "at", "for", "with", "as",
    "by", "of", "to", "and", "or", "but", "if", "when", "while", "after", "before", "from", "final", "formal",
    "structured", "technical", "text", "phrase", "token", "context", "content", "likely", "strongly", "expecting",
    "here", "there", "then", "so", "such", "some", "any", "each", "every", "both", "all", "no", "not", "one",
    "two", "three", "first", "second", "last", "next", "new", "part", "also", "however", "possibly", "probably",
    "perhaps", "suggesting", "implying", "signals", "mirrors", "ends", "describes", "discusses", "mentions",
    "references", "is", "are", "was", "were", "be", "being", "been", "has", "have", "had", "do", "does", "did",
    "what", "which", "who", "whom", "whose", "where", "why", "how", "my", "your", "his", "her", "their", "our",
    "we", "you", "he", "she", "they", "me", "him", "them", "us", "yes", "ok", "okay", "note", "summary",
    "explanation", "concept", "vector", "activation", "model", "language", "snippet", "snippets", "sentence",
    "word", "words", "name", "title", "list", "section", "paragraph", "article", "document", "passage", "story",
    "question", "answer", "user", "assistant", "response", "prompt", "chat", "format", "pattern", "style",
    "tone", "topic", "theme", "narrative", "description", "introduction", "conclusion", "example", "examples",
    "english", "ai", "llm",
}
TITLES = {"king", "queen", "president", "mr", "mrs", "ms", "dr", "saint", "st", "lord", "sir", "emperor",
          "prince", "princess", "general", "captain", "pope", "duke", "count", "lady", "professor", "prof"}
CONNECTORS = r"(?:of|de|la|le|von|van|der|da|di|du|the|el|al|bin|ibn)"
WORD = r"[A-Z][\w'’\-\.]*[\w]|[A-Z]"
ENTITY_RE = re.compile(rf"(?<![\w])((?:{WORD})(?:\s+(?:{CONNECTORS}\s+){{0,2}}(?:{WORD}))*)")
NUMBER_RE = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)(?![\w])")
QUOTE_RE = re.compile(r"[\"“]([^\"“”]{1,300})[\"”]")
PRED_CUE = re.compile(r"\b(expect\w*|anticipat\w*|predict\w*|followed by|continu\w*|next token|complet\w*|"
                      r"about to|upcoming)\b", re.I)


@dataclass
class Mention:
    text: str
    kind: str  # entity | number | quote | lexicon
    role: str  # context | prediction
    start: int
    end: int
    sentence_start: int
    verdict: str = ""
    quote_coverage: float | None = None

    def to_dict(self):
        return asdict(self)


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold()
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = re.sub(r"[^\w\s']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _sentences(text: str) -> list[tuple[int, int]]:
    """Sentence spans, splitting on [.!?;] + space or newlines, but not inside quotes."""
    spans, start, inq = [], 0, False
    for i, ch in enumerate(text):
        if ch in "\"“”":
            inq = not inq if ch == '"' else ch == "“"
        boundary = ch == "\n" or (not inq and ch in ".!?;" and (i + 1 == len(text) or text[i + 1].isspace()))
        if boundary:
            if i + 1 > start:
                spans.append((start, i + 1))
            start = i + 1
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def _role(text: str, sent: tuple[int, int], pos: int) -> str:
    m = PRED_CUE.search(text, sent[0], sent[1])
    return "prediction" if (m is not None and m.start() < pos) else "context"


def _is_sentence_initial(text: str, sent_start: int, pos: int) -> bool:
    return text[sent_start:pos].strip(" \t\n-*•>\"“(") == ""


def extract_mentions(expl: str, *, lexicon: list[str] | None = None, min_number_digits: int = 2,
                     extract_entities: bool = True) -> list[Mention]:
    out: list[Mention] = []
    sents = _sentences(expl)

    def sent_of(pos):
        for s in sents:
            if s[0] <= pos < s[1]:
                return s
        return (0, len(expl))

    taken: list[tuple[int, int]] = []
    if lexicon:
        for val in sorted(set(lexicon), key=len, reverse=True):
            for m in re.finditer(rf"(?<![\w]){re.escape(val)}(?![\w])", expl, flags=re.I):
                if any(a < m.end() and m.start() < b for a, b in taken):
                    continue
                s = sent_of(m.start())
                out.append(Mention(val, "lexicon", _role(expl, s, m.start()), m.start(), m.end(), s[0]))
                taken.append((m.start(), m.end()))
    if extract_entities:
        for m in ENTITY_RE.finditer(expl):
            span = m.group(1).rstrip(".")
            st, en = m.start(1), m.start(1) + len(span)
            if any(a < en and st < b for a, b in taken):
                continue
            words = span.split()
            while words and words[0].lower().strip(".") in STOP_CAPS:
                st += len(words[0]) + 1
                words = words[1:]
            if not words:
                continue
            span = " ".join(words)
            en = st + len(span)
            s = sent_of(st)
            if len(words) == 1:
                w = words[0]
                if w.lower() in STOP_CAPS or w.lower() in TITLES or len(w) < 2:
                    continue
                # a sentence-initial single word counts only if it also appears capitalized elsewhere
                if _is_sentence_initial(expl, s[0], st) and sum(1 for x in re.finditer(rf"(?<![\w]){re.escape(w)}(?![\w])", expl)) < 2:
                    continue
                if w.isupper() and len(w) <= 2:
                    continue
            out.append(Mention(span, "entity", _role(expl, s, st), st, en, s[0]))
            taken.append((st, en))
    for m in NUMBER_RE.finditer(expl):
        digits = m.group(1).replace(",", "")
        if sum(ch.isdigit() for ch in digits) < min_number_digits:
            continue
        if any(a < m.end() and m.start() < b for a, b in taken):
            continue
        s = sent_of(m.start())
        out.append(Mention(digits, "number", _role(expl, s, m.start()), m.start(), m.end(), s[0]))
    for m in QUOTE_RE.finditer(expl):
        s = sent_of(m.start())
        out.append(Mention(m.group(1), "quote", _role(expl, s, m.start()), m.start(1), m.end(1), s[0]))
    out.sort(key=lambda x: (x.start, x.kind))
    return out


def _contains(hay_norm: str, needle: str) -> bool:
    n = norm(needle)
    return bool(n) and re.search(rf"(?<![\w]){re.escape(n)}(?![\w])", hay_norm) is not None


def entity_present(entity: str, text: str) -> bool:
    """All non-title words of the entity occur in the text (case-insensitive, word bounded)."""
    tn = norm(text)
    if _contains(tn, entity):
        return True
    words = [w for w in norm(entity).split() if w not in TITLES and not re.fullmatch(CONNECTORS, w)]
    return bool(words) and all(_contains(tn, w) for w in words)


def number_present(num: str, text: str) -> bool:
    nums = {x.replace(",", "") for x in NUMBER_RE.findall(text)}
    return num.replace(",", "") in nums


def quote_coverage(quote: str, text: str) -> float:
    """Fraction of the quote's words covered by its longest word-level match in the text."""
    q, t = norm(quote).split(), norm(text).split()
    if not q:
        return 1.0
    m = difflib.SequenceMatcher(None, q, t, autojunk=False).find_longest_match(0, len(q), 0, len(t))
    return m.size / len(q)


def judge(m: Mention, context: str, future: str = "", latent: list[str] | None = None,
          quote_threshold: float = 0.8) -> Mention:
    if m.kind == "quote":
        m.quote_coverage = quote_coverage(m.text, context)
        if m.quote_coverage >= quote_threshold:
            m.verdict = "in_context"
        elif quote_coverage(m.text, context + " " + future) >= quote_threshold:
            m.verdict = "in_future"
        else:
            m.verdict = "absent"
        return m
    present = number_present if m.kind == "number" else entity_present
    if present(m.text, context):
        m.verdict = "in_context"
    elif future and present(m.text, future):
        m.verdict = "in_future"
    elif latent and any(norm(m.text) == norm(x) or present(m.text, x) for x in latent):
        m.verdict = "latent"
    else:
        m.verdict = "absent"
    return m


def slot_prefix(raw_generation: str, expl: str, m: Mention) -> str:
    """The generated text up to (not including) the mention, for teacher-forced slot
    scoring. ``expl`` must be a substring of ``raw_generation``; trailing whitespace is
    removed so that both ' X' and 'X' first tokens can be scored."""
    off = raw_generation.find(expl)
    if off < 0:
        off = 0
        raw_generation = expl
    return raw_generation[: off + m.start].rstrip()
