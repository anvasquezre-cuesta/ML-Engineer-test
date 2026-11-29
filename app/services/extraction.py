"""Extraction use case: PDF bytes in, located names and fuzzy matches out.

Combines the three steps built separately: OCR of every page, location of
every person name with its boxes, and fuzzy matching against the requested
names. Knows nothing about HTTP, so it can also be used by a batch worker or
by the evaluation scripts.
"""

import logging
import time
from collections.abc import Sequence

from app.domain.models import ExtractionResult
from app.services.document_ocr import DocumentOcrService
from app.services.name_extraction import PersonNameExtractor
from app.services.name_matching import match_names
from app.timing import elapsed_ms

logger = logging.getLogger(__name__)


class ExtractionService:
    """Finds person names in a PDF and matches them against requested names."""

    def __init__(
        self,
        document_ocr: DocumentOcrService,
        name_extractor: PersonNameExtractor,
        fuzzy_match_threshold: float,
    ) -> None:
        """Store the collaborators.

        Args:
            document_ocr: turns PDF bytes into OCR pages.
            name_extractor: finds names with boxes on OCR pages.
            fuzzy_match_threshold: minimum similarity (0 to 1) for a match.
        """
        self._document_ocr = document_ocr
        self._name_extractor = name_extractor
        self._fuzzy_match_threshold = fuzzy_match_threshold

    def extract(self, pdf_bytes: bytes, requested_names: Sequence[str]) -> ExtractionResult:
        """Run OCR, name location and fuzzy matching on one PDF.

        Args:
            pdf_bytes: the uploaded file.
            requested_names: full names to match against; may be empty.

        Returns:
            The located names and the matches.

        Raises:
            InvalidDocumentError: if the file is not a usable PDF.
            DocumentTooLargeError: if the file is over a size, page or pixel limit.
            OcrFailedError: if the OCR engine fails on a page.
        """
        started_at = time.perf_counter()

        pages = self._document_ocr.read(pdf_bytes)
        located_names = self._name_extractor.extract(pages)
        extracted_names = [located_name.name for located_name in located_names]
        matches = match_names(extracted_names, requested_names, self._fuzzy_match_threshold)

        # Counts only: names are personal data.
        logger.info(
            "extraction finished",
            extra={
                "page_count": len(pages),
                "name_segment_count": len(located_names),
                "requested_name_count": len(requested_names),
                "match_count": len(matches),
                "duration_ms": elapsed_ms(started_at),
            },
        )
        return ExtractionResult(located_names=tuple(located_names), matches=tuple(matches))
