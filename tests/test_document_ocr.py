"""Tests for ``DocumentOcrService`` with a fake OCR engine."""

import pytest
from PIL import Image

from app.domain.errors import DocumentTooLargeError, OcrFailedError
from app.domain.models import Box, LineId, OcrWord
from app.services.document_ocr import DocumentOcrService
from tests.pdf_builders import make_blank_pdf, make_pdf

RENDER_DPI = 200


class FakeOcrEngine:
    """Returns one word covering a fixed pixel box and records every call."""

    def __init__(self, failing_call_index: int | None = None) -> None:
        self.image_sizes_seen: list[tuple[int, int]] = []
        self._failing_call_index = failing_call_index

    def read_words(self, image: Image.Image) -> list[OcrWord]:
        call_index = len(self.image_sizes_seen)
        self.image_sizes_seen.append(image.size)
        if call_index == self._failing_call_index:
            raise OcrFailedError("simulated failure")
        return [
            OcrWord(
                text=f"word-{call_index}",
                confidence=90.0,
                box_px=Box(x=200, y=1000, width=500, height=50),
                line_id=LineId(block=1, paragraph=1, line=1),
            )
        ]


def make_service(
    ocr_engine: FakeOcrEngine, max_pixels_per_page: int = 25_000_000
) -> DocumentOcrService:
    return DocumentOcrService(
        ocr_engine=ocr_engine,
        render_dpi=RENDER_DPI,
        max_upload_size_bytes=10_000_000,
        max_pages=10,
        max_pixels_per_page=max_pixels_per_page,
    )


def test_every_page_is_read_including_the_first() -> None:
    engine = FakeOcrEngine()

    pages = make_service(engine).read(make_pdf(["first", "second", "third"]))

    assert [page.page_number for page in pages] == [0, 1, 2]
    assert len(engine.image_sizes_seen) == 3
    assert [page.words[0].text for page in pages] == ["word-0", "word-1", "word-2"]


def test_word_boxes_are_converted_to_points() -> None:
    pages = make_service(FakeOcrEngine()).read(make_pdf(["hello"]))

    [page] = pages
    assert (page.width_pt, page.height_pt) == (612, 792)
    # 72 / 200 = 0.36 points per pixel.
    assert page.words[0].box_pt == Box(
        x=pytest.approx(72),
        y=pytest.approx(360),
        width=pytest.approx(180),
        height=pytest.approx(18),
    )


def test_ocr_failure_names_the_page() -> None:
    engine = FakeOcrEngine(failing_call_index=1)

    with pytest.raises(OcrFailedError, match="OCR failed on page 1"):
        make_service(engine).read(make_pdf(["first", "second"]))


def test_oversized_page_is_rejected_before_any_ocr_work() -> None:
    engine = FakeOcrEngine()
    pdf_bytes = make_blank_pdf([(612, 792), (6120, 7920)])

    with pytest.raises(DocumentTooLargeError, match="Page 1"):
        make_service(engine, max_pixels_per_page=5_000_000).read(pdf_bytes)

    assert engine.image_sizes_seen == []
