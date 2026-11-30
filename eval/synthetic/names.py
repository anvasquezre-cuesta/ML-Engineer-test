"""Person names for the synthetic documents, each tagged with its hard cases.

Names come from ``Faker`` in several locales, which gives accents and
non-English spellings for free. A share of surnames is replaced on purpose by
known hard cases: apostrophes (O'Brien), surnames that are also English words
(Park, Rose), and hyphenated double surnames.

The name source is injected (``NameSource``), so the tests use a fixed list
and do not need Faker, which is only installed with the ``eval`` group.
"""

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

# Faker locales whose names fit in Latin-1 (see ``is_drawable``).
FAKER_LOCALES = ("en_US", "en_GB", "es_ES", "de_DE", "fr_FR", "it_IT", "pt_BR", "nl_NL", "sv_SE")

APOSTROPHE_SURNAMES = ("O'Brien", "O'Neill", "O'Connor", "O'Sullivan", "D'Angelo", "D'Souza")
COMMON_WORD_SURNAMES = ("Park", "Rose", "King", "Young", "Hill", "Long", "Bell", "Wood", "Fox")

# Share of drawn names that get each injected hard case.
APOSTROPHE_SURNAME_SHARE = 0.06
COMMON_WORD_SURNAME_SHARE = 0.10
HYPHENATED_SURNAME_SHARE = 0.10

# A source that only yields undrawable names would loop forever; this bounds it.
MAX_DRAW_ATTEMPTS = 100


class NameSource(Protocol):
    """Anything that produces first and last names (a ``Faker`` instance does)."""

    def first_name(self) -> str:
        """Return a random first name."""
        ...

    def last_name(self) -> str:
        """Return a random last name."""
        ...


@dataclass(frozen=True)
class PersonName:
    """A person name and the hard cases it carries by itself.

    Attributes:
        text: the full name as written, e.g. ``"Ana Pérez-Gil"``.
        tags: hard-case tags of the name itself (context tags such as
            ``title`` are added where the name is used).
    """

    text: str
    tags: frozenset[str]


def is_drawable(text: str) -> bool:
    """Whether every character can be drawn with the standard PDF fonts.

    The generator uses the 14 standard PDF fonts (no font files to ship),
    which only cover Latin-1: "é", "ñ", "ü", "ø" and "ß" work, "ł" and "ő"
    do not. Names with other letters are skipped.
    """
    try:
        text.encode("latin-1")
    except UnicodeEncodeError:
        return False
    return True


def name_tags(first_name: str, last_name: str) -> frozenset[str]:
    """Return the hard-case tags a name carries by itself.

    Tags: ``accent`` (any non-ASCII letter), ``hyphenated``, ``apostrophe``,
    ``common_word_surname`` and ``multi_word_surname`` ("van der Berg").
    """
    full_name = f"{first_name} {last_name}"
    tags: set[str] = set()
    if not full_name.isascii():
        tags.add("accent")
    if "-" in full_name:
        tags.add("hyphenated")
    if "'" in full_name:
        tags.add("apostrophe")
    if any(part in COMMON_WORD_SURNAMES for part in last_name.split("-")):
        tags.add("common_word_surname")
    if " " in last_name:
        tags.add("multi_word_surname")
    return frozenset(tags)


def make_faker_sources(seed: int) -> list[NameSource]:
    """Return one seeded ``Faker`` per locale in ``FAKER_LOCALES``.

    Imported here, not at module level, so the rest of the package works
    without the ``eval`` dependency group.
    """
    from faker import Faker

    sources: list[NameSource] = []
    for locale_index, locale in enumerate(FAKER_LOCALES):
        faker = Faker(locale)
        faker.seed_instance(seed + locale_index)
        sources.append(faker)
    return sources


class NamePool:
    """Draws person names, injecting hard-case surnames at fixed shares."""

    def __init__(self, sources: Sequence[NameSource], rng: random.Random) -> None:
        """Create a pool.

        Args:
            sources: where plain first and last names come from.
            rng: the random generator; a fixed seed gives the same names.
        """
        self._sources = sources
        self._rng = rng

    def draw(self) -> PersonName:
        """Return a new random name that the standard PDF fonts can draw.

        Raises:
            RuntimeError: if no drawable name came out in ``MAX_DRAW_ATTEMPTS`` tries.
        """
        for _ in range(MAX_DRAW_ATTEMPTS):
            source = self._rng.choice(self._sources)
            first_name = source.first_name()
            last_name = self._draw_last_name(source)
            full_name = f"{first_name} {last_name}"
            if is_drawable(full_name):
                return PersonName(text=full_name, tags=name_tags(first_name, last_name))
        raise RuntimeError(f"no drawable name after {MAX_DRAW_ATTEMPTS} attempts")

    def _draw_last_name(self, source: NameSource) -> str:
        """Pick a plain surname or one of the injected hard cases."""
        roll = self._rng.random()
        if roll < APOSTROPHE_SURNAME_SHARE:
            last_name = self._rng.choice(APOSTROPHE_SURNAMES)
        elif roll < APOSTROPHE_SURNAME_SHARE + COMMON_WORD_SURNAME_SHARE:
            last_name = self._rng.choice(COMMON_WORD_SURNAMES)
        else:
            last_name = source.last_name()

        # Double surnames only from single-word ones ("Gil-Pérez", not "van der Berg-Gil").
        if " " not in last_name and self._rng.random() < HYPHENATED_SURNAME_SHARE:
            second_surname = source.last_name()
            if " " not in second_surname:
                last_name = f"{last_name}-{second_surname}"
        return last_name
