"""Fuzzy matching of extracted names against requested names.

Both sides are normalised first (case, accents, titles, punctuation,
whitespace), then compared with full-string similarity measures from
``rapidfuzz``:

- ``ratio``: based on the Levenshtein edit distance (how many characters must
  be inserted, deleted or replaced to turn one string into the other),
  scaled to 0-100. Tolerates OCR errors (``Rnbert`` / ``Robert``: 91).
- ``token_sort_ratio``: the same after sorting the words, so word order does
  not matter (``Chen Robert`` / ``Robert Chen``: 100).

The score is the higher of the two, divided by 100. ``partial_ratio`` and
``token_set_ratio`` are not used: they reward substrings, so ``Ann`` would
fully match ``Ann Smith``.

All functions are pure: no I/O, easy to test.
"""

import re
import unicodedata
from collections.abc import Sequence

from rapidfuzz import fuzz

from app.domain.models import NameMatch
from app.services.person_titles import TITLE_ALTERNATION

# rapidfuzz scores go from 0 to 100; the API reports 0 to 1.
MAX_RAPIDFUZZ_SCORE = 100.0

# A title followed by optional dot and whitespace, as a whole word, anywhere
# in the name ("dr. maria gonzalez" -> "maria gonzalez").
TITLE_WORDS = re.compile(rf"\b(?:{TITLE_ALTERNATION})\.?\s+")

# Anything that is not a letter, digit or whitespace. Removed without
# leaving a space, so "o'brien" -> "obrien" and "al-rashidi" -> "alrashidi".
PUNCTUATION = re.compile(r"[^\w\s]")

# Letters that Unicode does not decompose into a base letter plus an accent,
# so the NFKD step leaves them as they are. Mapped to their usual Latin
# spelling (applied after casefold, so only lower case is needed).
LETTERS_WITHOUT_DECOMPOSITION = str.maketrans(
    {
        "ł": "l",  # Polish: Łukasz -> lukasz
        "ø": "o",  # Danish, Norwegian
        "đ": "d",  # Croatian, Serbian, Vietnamese
        "ð": "d",  # Icelandic
        "þ": "th",  # Icelandic
        "æ": "ae",
        "œ": "oe",
        "ı": "i",  # Turkish dotless i
    }
)


def normalize_name(name: str) -> str:
    """Return ``name`` in the form used for comparison.

    Steps, in order: ``casefold`` (a stronger ``lower``: "ß" -> "ss"); Unicode
    NFKD decomposition, which splits "á" into "a" plus a combining accent,
    and drop the combining marks; map the few letters NFKD cannot split
    ("ł" -> "l", "æ" -> "ae"); remove titles; remove punctuation; collapse
    runs of whitespace into single spaces.

    Example: ``"Dr. María  González,"`` -> ``"maria gonzalez"``.
    """
    folded = name.casefold()
    decomposed = unicodedata.normalize("NFKD", folded)
    without_accents = "".join(
        character for character in decomposed if not unicodedata.combining(character)
    )
    latin_letters = without_accents.translate(LETTERS_WITHOUT_DECOMPOSITION)
    without_titles = TITLE_WORDS.sub("", latin_letters)
    without_punctuation = PUNCTUATION.sub("", without_titles)
    return " ".join(without_punctuation.split())


def name_similarity(first_normalized: str, second_normalized: str) -> float:
    """Similarity of two normalised names, from 0 (unrelated) to 1 (identical).

    Returns ``max(ratio, token_sort_ratio) / 100``. ``token_sort_ratio``
    ignores word order; ``ratio`` covers its one weak case, a compound surname
    written differently (``alrashidi`` / ``al rashidi``: 97 vs 55).
    """
    ratio = fuzz.ratio(first_normalized, second_normalized)
    token_sort_ratio = fuzz.token_sort_ratio(first_normalized, second_normalized)
    return max(ratio, token_sort_ratio) / MAX_RAPIDFUZZ_SCORE


def unique_in_order(names: Sequence[str]) -> list[str]:
    """Remove repeated names, keeping the first occurrence of each.

    A name found several times in a document (or wrapped across two lines)
    is compared once: the matches carry no location, so repeating a pair
    would add nothing.
    """
    # dict keys are unique and keep insertion order.
    return list(dict.fromkeys(names))


def match_names(
    extracted_names: Sequence[str],
    requested_names: Sequence[str],
    threshold: float,
) -> list[NameMatch]:
    """Return every (extracted, requested) pair whose similarity reaches ``threshold``.

    All pairs at or above the threshold are returned, not only the best one
    per name, so a reviewer sees ambiguous cases (two similar requested
    names) instead of a silent choice.

    Args:
        extracted_names: names found in the document; repeats are ignored.
        requested_names: names to look for; repeats are ignored.
        threshold: minimum similarity, from 0 to 1, compared with ``>=``.

    Returns:
        The matches, highest score first; ties ordered by extracted then
        requested name, so the output is always in the same order.
    """
    requested_with_normal_form = [
        (requested_name, normalize_name(requested_name))
        for requested_name in unique_in_order(requested_names)
    ]

    matches: list[NameMatch] = []
    for extracted_name in unique_in_order(extracted_names):
        normalized_extracted = normalize_name(extracted_name)
        if not normalized_extracted:
            continue  # Nothing left to compare (only punctuation or a title).

        for requested_name, normalized_requested in requested_with_normal_form:
            if not normalized_requested:
                continue
            score = name_similarity(normalized_extracted, normalized_requested)
            if score >= threshold:
                matches.append(NameMatch(extracted_name, requested_name, score))

    matches.sort(key=ranking_key)
    return matches


def ranking_key(match: NameMatch) -> tuple[float, str, str]:
    """Sort key: highest score first, then alphabetical by both names."""
    return (-match.score, match.extracted_name, match.requested_name)
