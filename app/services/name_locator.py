"""Maps each recognised person name to the OCR words, and boxes, it covers.

The NER returns character ranges in the page text built by ``page_text``.
Because that text records the range of every OCR word, a name's range
identifies exactly the words of *that* occurrence. Their boxes are merged,
one box per text line.

Searching for the name string again instead would pick the wrong occurrence
of a repeated name, fail when the OCR spelled it differently, and could merge
words from unrelated parts of the page.

All functions here are pure: no I/O, no model, easy to test.
"""

import re
from collections.abc import Sequence

from app.domain.models import Box, CharSpan, LineId, LocatedName, OcrPage, PageText
from app.services.person_titles import TITLE_ALTERNATION

# Courtesy and academic titles that the NER sometimes includes at the start of
# a name ("Dr. Sarah Williams"). They are not part of the name, nor of its box.
# The pattern repeats, so stacked titles ("Prof. Dr.") are removed too. It has
# no "^": it is used with ``match(text, start)``, which already anchors at
# ``start``, while "^" would only match at the very beginning of the page.
LEADING_TITLES = re.compile(rf"(?:(?:{TITLE_ALTERNATION})\.?\s+)+", re.IGNORECASE)

# The NER includes a possessive in the entity ("Elizabeth Park's", and the
# plural form "Chris Jones'").
TRAILING_POSSESSIVE = re.compile(r"['’]s?$")

# Characters removed from the ends of a name after the steps above.
EDGE_CHARACTERS_TO_TRIM = " \n,.;:()"


def clean_person_span(text: str, span: CharSpan) -> CharSpan:
    """Narrow a NER span so it covers only the name.

    Removes leading titles, a trailing possessive, and surrounding spaces and
    punctuation. Only the range changes; the text is never modified, so the
    result still maps to OCR words.

    Args:
        text: the page text the span refers to.
        span: a person span as returned by the NER.

    Returns:
        The narrowed span. It is empty (``start == end``) if nothing is left.
    """
    start, end = span.start, span.end

    title_match = LEADING_TITLES.match(text, start, end)
    if title_match:
        start = title_match.end()

    # Trim before and after removing the possessive: in "Park's," the comma
    # hides the possessive, and removing it can leave a space behind.
    start, end = trim_edges(text, start, end)
    possessive_match = TRAILING_POSSESSIVE.search(text, start, end)
    if possessive_match:
        end = possessive_match.start()
    start, end = trim_edges(text, start, end)

    return CharSpan(start=start, end=end)


def trim_edges(text: str, start: int, end: int) -> tuple[int, int]:
    """Move ``start`` and ``end`` inwards past spaces and punctuation."""
    while start < end and text[start] in EDGE_CHARACTERS_TO_TRIM:
        start += 1
    while end > start and text[end - 1] in EDGE_CHARACTERS_TO_TRIM:
        end -= 1
    return start, end


def name_from_span(text: str, span: CharSpan) -> str:
    """Return the name in ``span`` with every run of whitespace as one space.

    A name that wraps onto the next line contains a newline in the page text.
    """
    return " ".join(text[span.start : span.end].split())


def indexes_of_words_in_span(page_text: PageText, span: CharSpan) -> list[int]:
    """Return the indexes of the words that overlap ``span``, in text order.

    Two ranges overlap when each starts before the other ends. A word that is
    only partly inside the span (``Thompson,`` for the span ``Thompson``) is
    included whole, because an OCR box cannot be split.
    """
    return [
        word_index
        for word_index, word_span in enumerate(page_text.word_spans)
        if word_span.start < span.end and word_span.end > span.start
    ]


def merge_boxes(boxes: Sequence[Box]) -> Box:
    """Return the smallest box that contains all ``boxes``.

    Raises:
        ValueError: if ``boxes`` is empty.
    """
    if not boxes:
        raise ValueError("cannot merge an empty list of boxes")

    left = min(box.x for box in boxes)
    top = min(box.y for box in boxes)
    right = max(box.x + box.width for box in boxes)
    bottom = max(box.y + box.height for box in boxes)
    return Box(x=left, y=top, width=right - left, height=bottom - top)


def locate_names(
    page: OcrPage,
    page_text: PageText,
    person_spans: Sequence[CharSpan],
    min_name_words: int,
) -> list[LocatedName]:
    """Turn the NER spans of one page into names with boxes.

    Args:
        page: the OCR page the text was built from.
        page_text: the text and word ranges built from ``page.words``.
        person_spans: the person spans returned by the NER for ``page_text``.
        min_name_words: names with fewer words are dropped (single words are
            often false positives, and the task is about full names).

    Returns:
        One ``LocatedName`` per line segment of each name, in text order.
    """
    located_names: list[LocatedName] = []

    for raw_span in person_spans:
        span = clean_person_span(page_text.text, raw_span)
        name = name_from_span(page_text.text, span)
        if len(name.split()) < min_name_words:
            continue

        # dict keeps insertion order, so lines come out in reading order.
        boxes_by_line: dict[LineId, list[Box]] = {}
        for word_index in indexes_of_words_in_span(page_text, span):
            word = page.words[word_index]
            boxes_by_line.setdefault(word.line_id, []).append(word.box_pt)

        for line_boxes in boxes_by_line.values():
            located_names.append(
                LocatedName(
                    name=name,
                    page_number=page.page_number,
                    box_pt=merge_boxes(line_boxes),
                    span=span,
                )
            )

    return located_names
