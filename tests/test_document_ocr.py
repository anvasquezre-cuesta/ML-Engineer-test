"""Tests for ``DocumentOcrService`` with a fake OCR engine."""

import pytest
from PIL import Image

from app.domain.errors import DocumentTooLargeError, OcrFailedError
from app.domain.models import Box
from app.services import document_ocr
from app.services.document_ocr import DocumentOcrService
from tests.fakes import FakeOcrEngine
from tests.pdf_builders import make_blank_pdf, make_pdf, make_rotated_pdf

RENDER_DPI = 200


class SteppingClock:
    """A fake clock that moves forward a fixed step every time it is read."""

    def __init__(self, step_seconds: float) -> None:
        self._now_seconds = 0.0
        self._step_seconds = step_seconds

    def __call__(self) -> float:
        current_seconds = self._now_seconds
        self._now_seconds += self._step_seconds
        return current_seconds


def make_service(
    ocr_engine: FakeOcrEngine,
    max_pixels_per_page: int = 25_000_000,
    time_budget_seconds: float = 60.0,
    clock: SteppingClock | None = None,
    median_filter_px: int = 0,
) -> DocumentOcrService:
    return DocumentOcrService(
        ocr_engine=ocr_engine,
        render_dpi=RENDER_DPI,
        max_upload_size_bytes=10_000_000,
        max_pages=10,
        max_pixels_per_page=max_pixels_per_page,
        time_budget_seconds=time_budget_seconds,
        median_filter_px=median_filter_px,
        clock=clock or SteppingClock(step_seconds=0.0),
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


def test_reading_stops_when_the_time_budget_is_spent() -> None:
    engine = FakeOcrEngine()
    # Read at the start (0 s), then before each page: 4 s, 8 s, 12 s.
    clock = SteppingClock(step_seconds=4.0)
    service = make_service(engine, time_budget_seconds=10.0, clock=clock)

    with pytest.raises(DocumentTooLargeError, match="within 10 s.*before page 2"):
        service.read(make_pdf(["first", "second", "third"]))

    assert len(engine.image_sizes_seen) == 2  # No OCR work after the budget.


def test_document_within_the_time_budget_is_read_completely() -> None:
    engine = FakeOcrEngine()
    clock = SteppingClock(step_seconds=4.0)
    service = make_service(engine, time_budget_seconds=12.0, clock=clock)

    pages = service.read(make_pdf(["first", "second", "third"]))

    assert len(pages) == 3


def test_oversized_page_is_rejected_before_any_ocr_work() -> None:
    engine = FakeOcrEngine()
    pdf_bytes = make_blank_pdf([(612, 792), (6120, 7920)])

    with pytest.raises(DocumentTooLargeError, match="Page 1"):
        make_service(engine, max_pixels_per_page=5_000_000).read(pdf_bytes)

    assert engine.image_sizes_seen == []


def test_pages_of_different_sizes_keep_their_own_size() -> None:
    engine = FakeOcrEngine()
    letter_portrait, a4_landscape = (612, 792), (842, 595)

    pages = make_service(engine).read(make_blank_pdf([letter_portrait, a4_landscape]))

    assert [(page.width_pt, page.height_pt) for page in pages] == [letter_portrait, a4_landscape]
    # Each page is rendered at its own size: 200 DPI = 200/72 pixels per point.
    assert engine.image_sizes_seen == [(1700, 2200), (2339, 1653)]


def test_rotated_page_is_read_as_displayed() -> None:
    engine = FakeOcrEngine()

    [page] = make_service(engine).read(make_rotated_pdf(rotation_degrees=90))

    # Boxes are relative to the page as a viewer shows it: landscape here.
    assert (page.width_pt, page.height_pt) == (792, 612)
    assert engine.image_sizes_seen == [(2200, 1700)]


def test_each_page_image_is_cleaned_with_the_configured_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    filter_sizes_used: list[int] = []

    def recording_cleanup(image: Image.Image, median_filter_px: int) -> Image.Image:
        filter_sizes_used.append(median_filter_px)
        return image

    monkeypatch.setattr(document_ocr, "remove_speckle_noise", recording_cleanup)
    engine = FakeOcrEngine()

    make_service(engine, median_filter_px=3).read(make_pdf(["first", "second"]))

    assert filter_sizes_used == [3, 3]
    assert len(engine.image_sizes_seen) == 2
