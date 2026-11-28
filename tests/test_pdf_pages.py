"""Tests for PDF validation and page rendering."""

import io

import pymupdf
import pytest
from PIL import Image

from app.domain.errors import DocumentTooLargeError, InvalidDocumentError
from app.services.pdf_pages import (
    ensure_pages_fit_pixel_budget,
    open_pdf,
    render_page,
    rendered_size_px,
)
from tests.pdf_builders import make_blank_pdf, make_encrypted_pdf, make_pdf

LARGE_SIZE_LIMIT = 10_000_000
LARGE_PAGE_LIMIT = 100


def jpeg_bytes() -> bytes:
    """A small, valid JPEG image."""
    buffer = io.BytesIO()
    Image.new("RGB", (10, 10), color="white").save(buffer, format="JPEG")
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("upload", "expected_message"),
    [
        (b"", "empty"),
        (jpeg_bytes(), "not a PDF"),
        (b"plain text that is not a PDF", "not a PDF"),
        (b"%PDF-1.7 followed by garbage", "not a readable PDF"),
        (make_encrypted_pdf(), "password-protected"),
    ],
    ids=["empty", "jpeg", "text", "corrupt", "encrypted"],
)
def test_invalid_upload_is_rejected(upload: bytes, expected_message: str) -> None:
    with pytest.raises(InvalidDocumentError, match=expected_message):
        with open_pdf(upload, max_size_bytes=LARGE_SIZE_LIMIT, max_pages=LARGE_PAGE_LIMIT):
            pass


def test_file_over_the_size_limit_is_rejected() -> None:
    pdf_bytes = make_pdf(["hello"])

    with pytest.raises(DocumentTooLargeError, match="byte limit"):
        with open_pdf(pdf_bytes, max_size_bytes=len(pdf_bytes) - 1, max_pages=LARGE_PAGE_LIMIT):
            pass


def test_file_exactly_at_the_size_limit_is_accepted() -> None:
    pdf_bytes = make_pdf(["hello"])

    with open_pdf(pdf_bytes, max_size_bytes=len(pdf_bytes), max_pages=LARGE_PAGE_LIMIT) as doc:
        assert doc.page_count == 1


def test_document_over_the_page_limit_is_rejected() -> None:
    pdf_bytes = make_pdf(["one", "two", "three"])

    with pytest.raises(DocumentTooLargeError, match="3 pages; the limit is 2"):
        with open_pdf(pdf_bytes, max_size_bytes=LARGE_SIZE_LIMIT, max_pages=2):
            pass


def test_document_is_closed_after_the_with_block_even_on_error() -> None:
    pdf_bytes = make_pdf(["hello"])

    with pytest.raises(ValueError, match="inside the block"):
        with open_pdf(pdf_bytes, LARGE_SIZE_LIMIT, LARGE_PAGE_LIMIT) as document:
            raise ValueError("inside the block")

    assert document.is_closed


def test_rendered_size_is_computed_from_page_size_and_dpi() -> None:
    with open_pdf(make_pdf(["hello"]), LARGE_SIZE_LIMIT, LARGE_PAGE_LIMIT) as document:
        assert rendered_size_px(document[0], dpi=200) == (1700, 2200)


# A letter page at 200 DPI renders to 1700 x 2200 = 3,740,000 pixels.
LETTER_PIXELS_AT_200_DPI = 3_740_000


def test_page_at_the_pixel_budget_is_accepted() -> None:
    with open_pdf(make_pdf(["hello"]), LARGE_SIZE_LIMIT, LARGE_PAGE_LIMIT) as document:
        ensure_pages_fit_pixel_budget(document, dpi=200, max_pixels=LETTER_PIXELS_AT_200_DPI)


def test_every_page_is_checked_against_the_pixel_budget() -> None:
    # Page 0 fits; page 1 (double width and height) does not.
    pdf_bytes = make_blank_pdf([(612, 792), (1224, 1584)])

    with open_pdf(pdf_bytes, LARGE_SIZE_LIMIT, LARGE_PAGE_LIMIT) as document:
        with pytest.raises(DocumentTooLargeError, match="Page 1 is too large"):
            ensure_pages_fit_pixel_budget(document, dpi=200, max_pixels=LETTER_PIXELS_AT_200_DPI)


def test_render_page_returns_grayscale_image_with_page_size_in_points() -> None:
    pdf_bytes = make_pdf(["hello"], width_pt=300, height_pt=400)
    with open_pdf(pdf_bytes, LARGE_SIZE_LIMIT, LARGE_PAGE_LIMIT) as document:
        rendered = render_page(document[0], dpi=144)

    assert rendered.page_number == 0
    assert rendered.image.mode == "L"
    assert rendered.image.size == (600, 800)
    assert (rendered.width_pt, rendered.height_pt) == (300, 400)


def test_render_failure_becomes_invalid_document(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing_get_pixmap(*args: object, **kwargs: object) -> None:
        raise RuntimeError("damaged content stream")

    with open_pdf(make_pdf(["hello"]), LARGE_SIZE_LIMIT, LARGE_PAGE_LIMIT) as document:
        page = document[0]
        monkeypatch.setattr(pymupdf.Page, "get_pixmap", failing_get_pixmap)
        with pytest.raises(InvalidDocumentError, match="Page 0 could not be rendered"):
            render_page(page, dpi=200)
