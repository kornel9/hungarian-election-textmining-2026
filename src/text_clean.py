"""Hungarian text cleaning utilities.

Mirrors the cleanup convention established in M2 (origo_articles.csv) so that
Telex output matches Origo's 16-column schema.

is_usable predicate (matches Origo): n_words_clean >= 80 AND language == 'hu'.
"""
import re
import unicodedata

NEWSLETTER_PATTERNS = [
    r"Kövesd a Telexet a Facebookon",
    r"Ha tetszett ez a cikk",
    r"Olvass tovább",
    r"Iratkozz fel hírlevelünkre",
    r"Hírlevél felirat",
    r"Kövess minket",
]

WHITESPACE_RE = re.compile(r"\s+")
MULTIPLE_PUNCT_RE = re.compile(r"([.!?,;:])\1{2,}")
URL_RE = re.compile(r"https?://\S+")
EMAIL_RE = re.compile(r"\S+@\S+\.\S+")


def clean_text(raw: str) -> str:
    if not isinstance(raw, str) or not raw:
        return ""
    t = unicodedata.normalize("NFKC", raw)
    for pat in NEWSLETTER_PATTERNS:
        t = re.sub(pat, " ", t, flags=re.IGNORECASE)
    t = URL_RE.sub(" ", t)
    t = EMAIL_RE.sub(" ", t)
    t = MULTIPLE_PUNCT_RE.sub(r"\1", t)
    t = WHITESPACE_RE.sub(" ", t).strip()
    return t


def n_words(s: str) -> int:
    if not isinstance(s, str) or not s:
        return 0
    return len(s.split())


def n_chars(s: str) -> int:
    if not isinstance(s, str):
        return 0
    return len(s)


def is_usable(n_words_clean: int, language: str, min_words: int = 80) -> bool:
    return bool(n_words_clean >= min_words and language == "hu")
