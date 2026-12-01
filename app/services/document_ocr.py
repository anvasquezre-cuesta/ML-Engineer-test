"""Turns PDF bytes into OCR pages whose word boxes are in PDF points.

This is the shared first step of extraction and ingestion: validate the
upload, then for every page (including page 0) render it, run the OCR engine
and convert each word's box from pixels to points.

Only one rendered page image is held in memory at a time. Reading a
document has a total time budget, checked before each page, so a long or
very slow document cannot keep a processing slot indefinitely.
"""

import logging
import time
from collections.abc import Callable, Sequence
from statistics import fmean

import pymupdf

from app.domain.errors import DocumentTooLargeError, OcrFailedError
from app.domain.models import OcrPage, OcrWord, PageWord, RenderedPage
from app.domain.ports import OcrEngine
from app.services.coordinates import pixel_box_to_points
from app.services.image_cleanup import remove_speckle_noise
from app.services.pdf_pages import ensure_pages_fit_pixel_budget, open_pdf, render_page
from app.timing import elapsed_ms

logger = logging.getLogger(__name__)


class DocumentOcrService:
    """Reads every page of a PDF with an OCR engine."""

    def __init__(
        self,
        ocr_engine: OcrEngine,
        render_dpi: int,
        max_upload_size_bytes: int,
        max_pages: int,
        max_pixels_per_page: int,
        time_budget_seconds: float,
        median_filter_px: int = 0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Store the OCR engine and the limits.

        Args:
            ocr_engine: any implementation of the ``OcrEngine`` port.
            render_dpi: resolution pages are rendered at before OCR.
            max_upload_size_bytes: largest accepted file size.
            max_pages: largest accepted number of pages.
            max_pixels_per_page: largest accepted rendered page (width x height).
            time_budget_seconds: longest time reading one document may take.
            median_filter_px: median filter applied to each page image before
                OCR (0: none); see ``image_cleanup``.
            clock: returns the current time in seconds; tests pass a fake
                one so they do not have to wait.
        """
        self._ocr_engine = ocr_engine
        self._render_dpi = render_dpi
        self._max_upload_size_bytes = max_upload_size_bytes
        self._max_pages = max_pages
        self._max_pixels_per_page = max_pixels_per_page
        self._time_budget_seconds = time_budget_seconds
        self._median_filter_px = median_filter_px
        self._clock = clock

    def read(self, pdf_bytes: bytes) -> list[OcrPage]:
        """OCR every page of a PDF.

        Args:
            pdf_bytes: the uploaded file.

        Returns:
            One ``OcrPage`` per page, in page order, numbered from 0.

        Raises:
            InvalidDocumentError: if the file is empty, not a PDF, corrupt,
                password-protected, has no pages, or a page cannot be rendered.
            DocumentTooLargeError: if the file, its page count or a page's
                rendered size is over its limit, or reading takes longer
                than the time budget.
            OcrFailedError: if the OCR engine fails on a page.
        """
        started_at = time.perf_counter()
        deadline = self._clock() + self._time_budget_seconds
        with open_pdf(pdf_bytes, self._max_upload_size_bytes, self._max_pages) as document:
            ensure_pages_fit_pixel_budget(document, self._render_dpi, self._max_pixels_per_page)
            pages: list[OcrPage] = []
            for page in document:
                self._ensure_within_time_budget(deadline, page_number=page.number)
                pages.append(self._read_page(page))

        all_words = [word for page in pages for word in page.words]
        logger.info(
            "document read",
            extra={
                "page_count": len(pages),
                "word_count": len(all_words),
                "mean_confidence": _mean_confidence(all_words),
                "duration_ms": elapsed_ms(started_at),
            },
        )
        return pages

    def _ensure_within_time_budget(self, deadline: float, page_number: int) -> None:
        """Stop reading if the document's time budget is spent.

        Checked before each page, so the budget can be exceeded by at most one
        page, which has its own OCR timeout.

        Raises:
            DocumentTooLargeError: if the deadline has passed. A retry would
                take as long, so this is "too large", not "try again".
        """
        if self._clock() > deadline:
            raise DocumentTooLargeError(
                f"The document could not be read within {self._time_budget_seconds:g} s "
                f"(stopped before page {page_number}); send fewer pages"
            )

    def _read_page(self, page: pymupdf.Page) -> OcrPage:
        """Render one page, OCR it and convert its boxes to points."""
        render_started_at = time.perf_counter()
        rendered_page = render_page(page, self._render_dpi)
        render_ms = elapsed_ms(render_started_at)

        page_image = remove_speckle_noise(rendered_page.image, self._median_filter_px)
        ocr_started_at = time.perf_counter()
        try:
            ocr_words = self._ocr_engine.read_words(page_image)
        except OcrFailedError as error:
            raise OcrFailedError(f"OCR failed on page {rendered_page.page_number}") from error
        ocr_ms = elapsed_ms(ocr_started_at)

        page_words = tuple(_to_page_word(word, rendered_page) for word in ocr_words)

        # Mean confidence is a cheap signal of scan quality, useful for
        # monitoring. Never log the words themselves: they are personal data.
        logger.debug(
            "page read",
            extra={
                "page_number": rendered_page.page_number,
                "word_count": len(page_words),
                "mean_confidence": _mean_confidence(page_words),
                "render_ms": render_ms,
                "ocr_ms": ocr_ms,
            },
        )
        return OcrPage(
            page_number=rendered_page.page_number,
            width_pt=rendered_page.width_pt,
            height_pt=rendered_page.height_pt,
            words=page_words,
        )


def _to_page_word(word: OcrWord, rendered_page: RenderedPage) -> PageWord:
    """Copy an OCR word, converting its box from image pixels to PDF points."""
    image_width_px, image_height_px = rendered_page.image.size
    box_pt = pixel_box_to_points(
        word.box_px,
        image_width_px=image_width_px,
        image_height_px=image_height_px,
        page_width_pt=rendered_page.width_pt,
        page_height_pt=rendered_page.height_pt,
    )
    return PageWord(
        text=word.text,
        confidence=word.confidence,
        box_pt=box_pt,
        line_id=word.line_id,
    )


def _mean_confidence(words: Sequence[PageWord]) -> float | None:
    """Mean OCR confidence of ``words``, or ``None`` for a page with no words."""
    if not words:
        return None
    return round(fmean(word.confidence for word in words), 1)
