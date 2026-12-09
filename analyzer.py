"""Deterministic, non-LLM quality checks.

Readability (textstat), keyword counting, and the banned AI-cliche
regex audit. Nothing here calls an API, so results are reproducible.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import textstat

# --- Banned AI cliche list (from the editor brief) ---------------------------
BANNED_WORDS: list[str] = [
    "delve", "furthermore", "moreover", "additionally", "consequently",
    "utilize", "beneficial", "numerous", "testament", "tapestry",
    "landscape", "leverage", "unlock", "unleash", "embark",
    "revolutionize", "game-changer", "pivotal", "seamless", "intricate",
    "meticulous", "realm", "paramount", "foster", "elevate",
    # Added 2026-12-07 from the magazine-editor master prompt:
    "robust", "comprehensive", "transformative", "cutting-edge",
    "paradigm", "empower", "holistic", "featuring", "enabling",
    "seamlessly",
]

BANNED_PHRASES: list[str] = [
    "in conclusion",
    "in today's fast-paced world",
    "in todays fast-paced world",
    "it is important to note",
    "in the realm of",
    "needless to say",
    "at the end of the day",
    # Wrap-up fluff from the magazine-editor master prompt:
    "through this experience, i gained",
    "gained practical exposure",
    "transforming ideas into functional solutions",
    "strengthening foundational knowledge",
    # Subtle filler from the veteran-editor prompt (2026-12-07):
    "solve real-world problems from start to finish",
    "break down complex challenges into manageable steps",
    "practical exposure",
    "beyond prototypes",
    "manageable steps",
    # Contrast-frame cliches (copy-editor prompt, 2026-12-09):
    "not only", "not just", "isn't just", "isnt just", "more than just",
    "committed to excellence",
    "bridging the gap",
    "in todays rapidly evolving world",
    "in today's rapidly evolving world",
    "empowering businesses",
    "cutting-edge solutions",
    "driving innovation",
    "transforming ideas into reality",
    "passionate about leveraging",
    "bridges the gap",
]

# One compiled pattern per term keeps match positions accurate.
_WORD_PATTERNS: dict[str, re.Pattern[str]] = {
    w: re.compile(rf"\b{re.escape(w)}\b", re.IGNORECASE) for w in BANNED_WORDS
}
_PHRASE_PATTERNS: dict[str, re.Pattern[str]] = {
    p: re.compile(rf"\b{re.escape(p)}\b", re.IGNORECASE) for p in BANNED_PHRASES
}


@dataclass
class TextMetrics:
    word_count: int = 0
    flesch_kincaid_grade: float = 0.0
    flesch_reading_ease: float = 0.0


@dataclass
class BannedAudit:
    hits: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.hits.values())

    @property
    def passed(self) -> bool:
        return self.total == 0


def count_words(text: str) -> int:
    return len((text or "").split())


def _count_syllables(word: str) -> int:
    """Heuristic English syllable count (fallback only, no downloads)."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    groups = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and not w.endswith(("le", "ee", "ye")):
        groups -= 1
    if w.endswith("es") or w.endswith("ed"):
        groups -= 0  # keep simple; heuristic only
    return max(groups, 1)


def _fallback_metrics(text: str) -> TextMetrics:
    """Pure-Python Flesch scores.

    Used only when textstat's cmudict data is unavailable (fresh machines /
    Streamlit Cloud first run), so the app never crashes on a missing
    NLTK download. Formulas are the standard Flesch definitions.
    """
    words = text.split()
    word_count = len(words)
    sentences = max(len(re.findall(r"[.!?]+", text)), 1)
    syllables = sum(_count_syllables(w) for w in words)
    if word_count == 0:
        return TextMetrics()
    words_per_sentence = word_count / sentences
    syllables_per_word = syllables / word_count
    grade = 0.39 * words_per_sentence + 11.8 * syllables_per_word - 15.59
    ease = 206.835 - 1.015 * words_per_sentence - 84.6 * syllables_per_word
    return TextMetrics(
        word_count=word_count,
        flesch_kincaid_grade=round(grade, 2),
        flesch_reading_ease=round(ease, 2),
    )


_TEXTSTAT_OK = True  # set False forever after the first failure (see below)


def get_metrics(text: str) -> TextMetrics:
    """Readability metrics; empty text returns zeros instead of raising."""
    global _TEXTSTAT_OK
    if not text or not text.strip():
        return TextMetrics()
    if not _TEXTSTAT_OK:
        # textstat already failed once in this process (it tries to
        # download NLTK data and can hang for a long time on fresh
        # machines). Never pay that waiting cost twice.
        return _fallback_metrics(text)
    try:
        # textstat is English by default; set explicitly for determinism.
        textstat.set_lang("en_US")
        return TextMetrics(
            word_count=count_words(text),
            flesch_kincaid_grade=float(textstat.flesch_kincaid_grade(text)),
            flesch_reading_ease=float(textstat.flesch_reading_ease(text)),
        )
    except Exception:
        # cmudict / tokenizer data missing and cannot be downloaded:
        # fall back instead of crashing (or hanging) the whole app.
        _TEXTSTAT_OK = False
        return _fallback_metrics(text)


def count_keyword(text: str, keyword: str) -> int:
    """Whole-phrase, case-insensitive keyword count (0 when no keyword)."""
    kw = (keyword or "").strip()
    if not kw or not text:
        return 0
    return len(re.findall(rf"\b{re.escape(kw)}\b", text, flags=re.IGNORECASE))


def keyword_in_first_100_words(text: str, keyword: str) -> bool:
    if not keyword or not text:
        return False
    return count_keyword(" ".join(text.split()[:100]), keyword) > 0


# --- v2 Advanced: human-likeness indicators ---------------------------------
# These are LOCAL, deterministic indicators (sentence variety, word
# variety, repetition). They are NOT an AI-detector score and must never
# be presented to a client as one. Detectors look at the same signals,
# which is why improving them improves naturalness.

import difflib
import statistics


@dataclass
class AdvancedMetrics:
    sentence_count: int = 0
    avg_sentence_length: float = 0.0
    sentence_variety: float = 0.0  # stdev of sentence lengths = "burstiness"
    lexical_diversity: float = 0.0  # unique words / total words, 0..1
    repeated_phrases: list[str] = field(default_factory=list)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text or "") if s.strip()]


def get_advanced_metrics(text: str) -> AdvancedMetrics:
    if not text or not text.strip():
        return AdvancedMetrics()
    sentences = _sentences(text)
    lengths = [len(s.split()) for s in sentences] or [0]
    words = re.findall(r"[a-z']+", text.lower())
    unique_ratio = (len(set(words)) / len(words)) if words else 0.0
    # Repeated 3-word phrases are a classic robot-writing signal.
    trigrams: dict[str, int] = {}
    for i in range(len(words) - 2):
        tri = " ".join(words[i:i + 3])
        trigrams[tri] = trigrams.get(tri, 0) + 1
    repeated = sorted([t for t, n in trigrams.items() if n >= 3])[:10]
    return AdvancedMetrics(
        sentence_count=len(sentences),
        avg_sentence_length=round(statistics.mean(lengths), 1),
        sentence_variety=round(statistics.pstdev(lengths), 1) if len(lengths) > 1 else 0.0,
        lexical_diversity=round(unique_ratio, 3),
        repeated_phrases=repeated,
    )


def similarity_percent(original: str, edited: str) -> float:
    """How much wording survived the edit (100 = unchanged, 0 = all new)."""
    a = (original or "").lower().split()
    b = (edited or "").lower().split()
    if not a or not b:
        return 0.0
    return round(difflib.SequenceMatcher(a=a, b=b, autojunk=False).ratio() * 100, 1)


def audit_banned(text: str) -> BannedAudit:
    """Regex audit for every banned word/phrase. Returns per-term counts."""
    hits: dict[str, int] = {}
    if not text:
        return BannedAudit(hits=hits)
    for term, pattern in {**_WORD_PATTERNS, **_PHRASE_PATTERNS}.items():
        n = len(pattern.findall(text))
        if n:
            hits[term] = n
    return BannedAudit(hits=hits)
