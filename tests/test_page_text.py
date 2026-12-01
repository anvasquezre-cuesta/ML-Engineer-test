"""Tests for building page text with a character-to-word map."""

from app.domain.models import Box, CharSpan, LineId, PageWord
from app.services.page_text import build_page_text

FIRST_LINE = LineId(block=1, paragraph=1, line=1)
SECOND_LINE = LineId(block=1, paragraph=1, line=2)
OTHER_PARAGRAPH = LineId(block=1, paragraph=2, line=1)
# Paragraph numbers restart in each block: same paragraph number, other block.
OTHER_BLOCK = LineId(block=2, paragraph=2, line=1)


def make_word(text: str, line_id: LineId) -> PageWord:
    return PageWord(text=text, confidence=95.0, box_pt=Box(0, 0, 10, 10), line_id=line_id)


def test_words_on_one_line_are_joined_by_spaces() -> None:
    words = [make_word("From:", FIRST_LINE), make_word("Margaret", FIRST_LINE)]

    assert build_page_text(words).text == "From: Margaret"


def test_lines_of_the_same_paragraph_are_joined_by_spaces() -> None:
    # A name wrapped at the end of a line must reach the NER as one phrase.
    words = [
        make_word("by", FIRST_LINE),
        make_word("Margaret", FIRST_LINE),
        make_word("Thompson", SECOND_LINE),
        make_word("and", SECOND_LINE),
    ]

    assert build_page_text(words).text == "by Margaret Thompson and"


def test_different_paragraphs_are_joined_by_newlines() -> None:
    words = [
        make_word("Anna", FIRST_LINE),
        make_word("Kowalski", FIRST_LINE),
        make_word("Notable", OTHER_PARAGRAPH),
        make_word("Awards", OTHER_BLOCK),
    ]

    assert build_page_text(words).text == "Anna Kowalski\nNotable\nAwards"


def test_each_word_span_points_at_that_word() -> None:
    words = [
        make_word("Dr.", FIRST_LINE),
        make_word("Sarah", FIRST_LINE),
        make_word("Williams", SECOND_LINE),
    ]

    page_text = build_page_text(words)

    assert page_text.word_spans == (CharSpan(0, 3), CharSpan(4, 9), CharSpan(10, 18))
    for word, span in zip(words, page_text.word_spans, strict=True):
        assert page_text.text[span.start : span.end] == word.text


def test_page_without_words_gives_empty_text() -> None:
    page_text = build_page_text([])

    assert page_text.text == ""
    assert page_text.word_spans == ()
