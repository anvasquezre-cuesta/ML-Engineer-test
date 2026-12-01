"""Tests for ``PersonNameExtractor`` with a fake recogniser."""

from app.domain.models import Box, LineId, OcrPage, PageWord
from app.services.name_extraction import PersonNameExtractor
from tests.fakes import FakePersonRecognizer


def make_page(page_number: int, words: list[str]) -> OcrPage:
    """An OCR page with all ``words`` on one line."""
    return OcrPage(
        page_number=page_number,
        width_pt=612,
        height_pt=792,
        words=tuple(
            PageWord(
                text=text,
                confidence=95.0,
                box_pt=Box(x=50 * index, y=100, width=40, height=10),
                line_id=LineId(block=1, paragraph=1, line=1),
            )
            for index, text in enumerate(words)
        ),
    )


def test_names_on_every_page_are_located_with_their_page_number() -> None:
    recognizer = FakePersonRecognizer(names=["Margaret Thompson", "Robert Chen"])
    pages = [
        make_page(0, ["From:", "Margaret", "Thompson"]),
        make_page(1, ["Robert", "Chen", "and", "Margaret", "Thompson"]),
    ]

    located = PersonNameExtractor(recognizer, min_name_words=2).extract(pages)

    assert [(name.page_number, name.name) for name in located] == [
        (0, "Margaret Thompson"),
        (1, "Robert Chen"),
        (1, "Margaret Thompson"),
    ]


def test_blank_page_is_not_sent_to_the_recognizer() -> None:
    recognizer = FakePersonRecognizer(names=["Robert Chen"])
    pages = [make_page(0, []), make_page(1, ["Robert", "Chen"])]

    located = PersonNameExtractor(recognizer, min_name_words=2).extract(pages)

    assert recognizer.texts_seen == ["Robert Chen"]
    assert [name.page_number for name in located] == [1]
