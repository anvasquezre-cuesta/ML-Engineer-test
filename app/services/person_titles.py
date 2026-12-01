"""Courtesy and academic titles that are not part of a person's name.

One list, used both when cleaning a recognised name (``name_locator``) and
when normalising names for fuzzy matching (``name_matching``), so the two
always agree on what a title is.
"""

PERSON_TITLES: tuple[str, ...] = (
    "dr",
    "prof",
    "mr",
    "mrs",
    "ms",
    "miss",
    "mx",
    "sir",
    "dame",
    "rev",
)

# For building regular expressions: "dr|prof|mr|...".
TITLE_ALTERNATION = "|".join(PERSON_TITLES)
