"""Tests for the Tesseract adapter."""

import pytesseract
import pytest
from PIL import Image

from app.adapters.tesseract_ocr import TesseractOcrEngine, words_from_tesseract_data
from app.domain.errors import OcrFailedError
from app.domain.models import Box, LineId
from app.services.pdf_pages import open_pdf, render_page
from tests.pdf_builders import make_pdf


def make_engine(min_word_confidence: float = 0.0) -> TesseractOcrEngine:
    return TesseractOcrEngine(
        language="eng",
        page_segmentation_mode=3,
        timeout_seconds=30,
        min_word_confidence=min_word_confidence,
    )


def tesseract_rows(*rows: tuple[str, float]) -> dict[str, list]:
    """Build ``image_to_data`` output with one row per (text, confidence).

    Every row gets a distinct box and line so the tests can tell them apart.
    """
    return {
        "text": [text for text, _ in rows],
        "conf": [confidence for _, confidence in rows],
        "left": [10 * index for index in range(len(rows))],
        "top": [20] * len(rows),
        "width": [30] * len(rows),
        "height": [12] * len(rows),
        "block_num": [1] * len(rows),
        "par_num": [1] * len(rows),
        "line_num": list(range(1, len(rows) + 1)),
    }


def test_structural_rows_and_empty_text_are_skipped() -> None:
    data = tesseract_rows(("", -1), ("Margaret", 96.0), ("  ", 95.0), ("Thompson,", 91.5))

    words = words_from_tesseract_data(data, min_word_confidence=0)

    assert [word.text for word in words] == ["Margaret", "Thompson,"]


def test_word_keeps_its_pixel_box_confidence_and_line() -> None:
    data = tesseract_rows(("Margaret", 96.0))

    [word] = words_from_tesseract_data(data, min_word_confidence=0)

    assert word.confidence == 96.0
    assert word.box_px == Box(x=0, y=20, width=30, height=12)
    assert word.line_id == LineId(block=1, paragraph=1, line=1)


def test_words_below_the_confidence_threshold_are_dropped() -> None:
    data = tesseract_rows(("Atlas", 36.0), ("Project", 95.0))

    words = words_from_tesseract_data(data, min_word_confidence=50)

    assert [word.text for word in words] == ["Project"]


def test_zero_confidence_word_is_kept_by_default() -> None:
    data = tesseract_rows(("Atlas", 0.0))

    assert len(words_from_tesseract_data(data, min_word_confidence=0)) == 1


def test_reads_words_and_lines_from_a_real_image() -> None:
    pdf_bytes = make_pdf(["Margaret Thompson\nRichard Hernandez"])
    with open_pdf(pdf_bytes, max_size_bytes=10_000_000, max_pages=1) as document:
        image = render_page(document[0], dpi=200).image

    words = make_engine().read_words(image)

    assert [word.text for word in words] == ["Margaret", "Thompson", "Richard", "Hernandez"]
    assert words[0].line_id == words[1].line_id
    assert words[1].line_id != words[2].line_id


def test_missing_language_fails_at_construction() -> None:
    with pytest.raises(ValueError, match="not installed"):
        TesseractOcrEngine(
            language="eng+xyz",
            page_segmentation_mode=3,
            timeout_seconds=30,
            min_word_confidence=0,
        )


@pytest.mark.parametrize(
    "tesseract_failure",
    [RuntimeError("Tesseract process timeout"), pytesseract.TesseractError(1, "bad image")],
    ids=["timeout", "tesseract-error"],
)
def test_tesseract_failure_becomes_ocr_failed_error(
    monkeypatch: pytest.MonkeyPatch, tesseract_failure: Exception
) -> None:
    def failing_image_to_data(*args: object, **kwargs: object) -> None:
        raise tesseract_failure

    engine = make_engine()
    monkeypatch.setattr(pytesseract, "image_to_data", failing_image_to_data)

    with pytest.raises(OcrFailedError, match="30 second timeout"):
        engine.read_words(Image.new("L", (10, 10)))
