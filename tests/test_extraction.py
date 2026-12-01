"""Tests for ``ExtractionService`` with fake adapters."""

from app.services.document_ocr import DocumentOcrService
from app.services.extraction import ExtractionService
from app.services.name_extraction import PersonNameExtractor
from tests.fakes import FakeOcrEngine, FakePersonRecognizer
from tests.pdf_builders import make_pdf


def make_service(recognized_names: list[str]) -> ExtractionService:
    """A service whose fake OCR reads ``word-0``, ``word-1``... one per page."""
    document_ocr = DocumentOcrService(
        ocr_engine=FakeOcrEngine(),
        render_dpi=200,
        max_upload_size_bytes=10_000_000,
        max_pages=10,
        max_pixels_per_page=25_000_000,
        time_budget_seconds=60.0,
    )
    name_extractor = PersonNameExtractor(
        FakePersonRecognizer(names=recognized_names), min_name_words=1
    )
    return ExtractionService(document_ocr, name_extractor, fuzzy_match_threshold=0.9)


def test_names_are_located_on_every_page_and_matched() -> None:
    service = make_service(recognized_names=["word-0", "word-1"])

    result = service.extract(make_pdf(["first", "second"]), requested_names=["WORD-1"])

    assert [(name.name, name.page_number) for name in result.located_names] == [
        ("word-0", 0),
        ("word-1", 1),
    ]
    assert [(m.extracted_name, m.requested_name, m.score) for m in result.matches] == [
        ("word-1", "WORD-1", 1.0)
    ]


def test_no_requested_names_gives_no_matches() -> None:
    result = make_service(["word-0"]).extract(make_pdf(["first"]), requested_names=[])

    assert len(result.located_names) == 1
    assert result.matches == ()
