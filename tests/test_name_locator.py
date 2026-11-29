"""Tests for mapping NER spans to names and boxes."""

import pytest

from app.domain.models import Box, CharSpan, LineId, OcrPage, PageWord
from app.services.name_locator import (
    clean_person_span,
    indexes_of_words_in_span,
    locate_names,
    merge_boxes,
)
from app.services.page_text import build_page_text


def span_of(text: str, substring: str, occurrence: int = 0) -> CharSpan:
    """The span of the ``occurrence``-th appearance of ``substring`` in ``text``."""
    start = -1
    for _ in range(occurrence + 1):
        start = text.index(substring, start + 1)
    return CharSpan(start=start, end=start + len(substring))


def make_page(lines: list[list[str]]) -> OcrPage:
    """An OCR page with the given lines of words.

    Each word is 10 points tall; word ``i`` of line ``j`` starts at
    ``x = 100 * i`` and ``y = 20 * j`` and is ``10 * len(word)`` wide.
    """
    words = []
    for line_number, line_words in enumerate(lines):
        for word_number, text in enumerate(line_words):
            words.append(
                PageWord(
                    text=text,
                    confidence=95.0,
                    box_pt=Box(
                        x=100 * word_number, y=20 * line_number, width=10 * len(text), height=10
                    ),
                    line_id=LineId(block=1, paragraph=1, line=line_number + 1),
                )
            )
    return OcrPage(page_number=3, width_pt=612, height_pt=792, words=tuple(words))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Dr. Sarah Williams", "Sarah Williams"),
        ("Prof. Dr.\nYuki Tanaka", "Yuki Tanaka"),
        ("dr Sarah Williams", "Sarah Williams"),
        ("Elizabeth Park's", "Elizabeth Park"),
        ("Elizabeth Park’s", "Elizabeth Park"),
        ("Elizabeth Park's,", "Elizabeth Park"),
        ("Chris Jones'", "Chris Jones"),
        ("Kevin O'Brien", "Kevin O'Brien"),
        ("(Margaret Thompson),", "Margaret Thompson"),
        ("Drew Barrymore", "Drew Barrymore"),
    ],
)
def test_clean_person_span_removes_titles_possessives_and_punctuation(
    raw: str, expected: str
) -> None:
    text = f"see {raw} here"

    span = clean_person_span(text, span_of(text, raw))

    assert text[span.start : span.end] == expected


def test_word_partly_inside_the_span_is_included_whole() -> None:
    page_text = build_page_text(make_page([["From:", "Margaret", "Thompson,", "CEO"]]).words)

    indexes = indexes_of_words_in_span(page_text, span_of(page_text.text, "Margaret Thompson"))

    assert indexes == [1, 2]


def test_merge_boxes_returns_the_enclosing_box() -> None:
    merged = merge_boxes([Box(10, 20, 30, 10), Box(50, 18, 20, 14)])

    assert merged == Box(x=10, y=18, width=60, height=14)


def test_merge_boxes_rejects_an_empty_list() -> None:
    with pytest.raises(ValueError, match="empty"):
        merge_boxes([])


def test_name_gets_one_box_around_its_words_and_no_title() -> None:
    page = make_page([["Dr.", "Sarah", "Williams", "joined"]])
    page_text = build_page_text(page.words)

    [located] = locate_names(
        page, page_text, [span_of(page_text.text, "Dr. Sarah Williams")], min_name_words=2
    )

    assert located.name == "Sarah Williams"
    assert located.page_number == 3
    # "Sarah" starts at x=100; "Williams" (80 wide) ends at 200 + 80 = 280.
    assert located.box_pt == Box(x=100, y=0, width=180, height=10)


def test_repeated_name_gets_a_box_for_each_occurrence() -> None:
    page = make_page([["Robert", "Chen", "met"], ["Robert", "Chen"]])
    page_text = build_page_text(page.words)
    spans = [span_of(page_text.text, "Robert Chen", 0), span_of(page_text.text, "Robert Chen", 1)]

    located = locate_names(page, page_text, spans, min_name_words=2)

    assert [name.box_pt.y for name in located] == [0, 20]
    assert located[0].span != located[1].span


def test_wrapped_name_gets_one_box_per_line_with_the_same_name() -> None:
    page = make_page([["led", "by", "Yuki"], ["Tanaka", "today"]])
    page_text = build_page_text(page.words)

    located = locate_names(
        page, page_text, [span_of(page_text.text, "Yuki Tanaka")], min_name_words=2
    )

    assert [name.name for name in located] == ["Yuki Tanaka", "Yuki Tanaka"]
    assert [name.box_pt for name in located] == [
        Box(x=200, y=0, width=40, height=10),
        Box(x=0, y=20, width=60, height=10),
    ]
    assert located[0].span == located[1].span


@pytest.mark.parametrize(("min_name_words", "expected_names"), [(2, []), (1, ["Chen"])])
def test_names_shorter_than_the_minimum_are_dropped(
    min_name_words: int, expected_names: list[str]
) -> None:
    page = make_page([["Dr.", "Chen", "agreed"]])
    page_text = build_page_text(page.words)

    located = locate_names(
        page, page_text, [span_of(page_text.text, "Dr. Chen")], min_name_words=min_name_words
    )

    assert [name.name for name in located] == expected_names
