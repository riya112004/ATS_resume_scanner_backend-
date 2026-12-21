"""Whole-word / exact-phrase matching shared by boolean search and ranking."""
import re
from functools import lru_cache

_QUOTES = "\"'“”‘’"


class NormText(str):
    """A string already passed through clean_term. Marks long resume text so it is normalised only once."""
    __slots__ = ()

    @classmethod
    def of(cls, text) -> "NormText":
        return text if isinstance(text, NormText) else cls(clean_term(text))

    @classmethod
    def from_collapsed(cls, text: str) -> "NormText":
        """
        For text that is already lowercased and whitespace-collapsed (BooleanSearchEngine.preprocess_text):
        gives exactly clean_term(text) without lowercasing and splitting the whole resume again.
        """
        return cls(text.strip(_QUOTES + " "))


# Curly apostrophes (Word's "Alzheimer’s") count as the straight one recruiters type ("alzheimer's").
_APOSTROPHES = str.maketrans({"’": "'", "‘": "'"})


def unify_apostrophes(text: str) -> str:
    return text.translate(_APOSTROPHES)


def collapse_text(text) -> str:
    """Lowercase, curly apostrophes made straight, whitespace collapsed: the form all matching runs on."""
    return " ".join(unify_apostrophes((text or "").lower()).split())


def clean_term(term) -> str:
    """Lowercase, collapse whitespace, drop surrounding quotes: ' "Patient  Care" ' -> 'patient care'."""
    if isinstance(term, NormText):
        return term  # already clean - skip re-normalising large resume text
    return " ".join(unify_apostrophes(str(term or "").lower()).split()).strip(_QUOTES + " ")


@lru_cache(maxsize=4096)
def _literal_words(term: str) -> tuple:
    """Words that must appear literally in the text for term_regex(term) to match (wildcard '*' removed)."""
    return tuple(term.rstrip("*").split())


def _may_match(term: str, text: str) -> bool:
    """Fast C-level substring pre-check. False means the regex cannot match, so it is skipped."""
    return all(w in text for w in _literal_words(term))


# Separator between the words of a phrase in the MongoDB pattern. MongoDB's regex engine treats \s
# as ASCII whitespace only, while the exact check in Python (str.split / re) also accepts Unicode
# spaces. Resumes copied from Word/PDF often contain a no-break space ('customer\xa0service'):
# without these characters MongoDB dropped such resumes before the exact check could see them.
_MONGO_SEP = "[\\s\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000-]+"


def _mongo_pattern(term: str) -> str:
    """
    Whole-word pattern for a complete term (the form sent to MongoDB).
      - 'patient care' matches 'patient care' / 'patient-care', never 'outpatient careers'
      - works for 'c++', '.net', 'node.js' (\\b would fail on symbols)
      - 'dev*' is a prefix wildcard: dev, devops, developer
    """
    def word(w: str) -> str:
        # The stored resume text is not normalised: an apostrophe may be straight or curly there.
        return re.escape(w).replace("'", "['’‘]")

    if term.endswith("*"):
        words = [word(w) for w in term[:-1].split()]
        return rf"(?<!\w){_MONGO_SEP.join(words)}\w*"
    words = [word(w) for w in term.split()]
    return rf"(?<!\w){_MONGO_SEP.join(words)}(?!\w)"


@lru_cache(maxsize=2048)
def term_regex(term: str) -> re.Pattern:
    """
    Compiled Python regex with exactly the same matches as _mongo_pattern(term), ~20x faster:
    the literal first word comes first (so the regex engine can jump to it), and the
    "no letter/digit before it" check runs after it as a fixed-width lookbehind.
    """
    term = clean_term(term)
    wildcard = term.endswith("*")
    words = (term[:-1] if wildcard else term).split()
    if not words:
        return re.compile(_mongo_pattern(term))
    first = words[0]
    head = re.escape(first) + r"(?<!\w" + "." * len(first) + ")"
    body = head + "".join(r"[\s-]+" + re.escape(w) for w in words[1:])
    return re.compile(body + (r"\w*" if wildcard else r"(?!\w)"), re.DOTALL)


@lru_cache(maxsize=4096)
def contains(term: str, text: str) -> bool:
    term = clean_term(term)
    if not term or term == "*" or not text or not _may_match(term, text):
        return False
    return bool(term_regex(term).search(text))


@lru_cache(maxsize=4096)
def count(term: str, text: str) -> int:
    term = clean_term(term)
    if not term or term == "*" or not text or not _may_match(term, text):
        return 0
    return len(term_regex(term).findall(text))


def mongo_word_regex(term: str) -> str:
    """Whole-word regex string for MongoDB $regex (PCRE), same rules as term_regex."""
    return _mongo_pattern(clean_term(term))
