"""Finds every person name on OCR pages, with its page and box.

For each page: build the text from the OCR words, run the NER on it, and map
each name back to the boxes of its words. Pages are independent, so a name is
never matched across a page break.
"""

import logging
import time
from collections.abc import Sequence

from app.domain.models import LocatedName, OcrPage
from app.domain.ports import PersonNameRecognizer
from app.services.name_locator import locate_names
from app.services.page_text import build_page_text
from app.timing import elapsed_ms

logger = logging.getLogger(__name__)


class PersonNameExtractor:
    """Locates person names on OCR pages with a person-name recogniser."""

    def __init__(self, recognizer: PersonNameRecognizer, min_name_words: int) -> None:
        """Store the recogniser and the filter.

        Args:
            recognizer: any implementation of the ``PersonNameRecognizer`` port.
            min_name_words: names with fewer words are dropped.
        """
        self._recognizer = recognizer
        self._min_name_words = min_name_words

    def extract(self, pages: Sequence[OcrPage]) -> list[LocatedName]:
        """Return every person name on ``pages``, one entry per line segment.

        Args:
            pages: OCR pages with word boxes in PDF points.

        Returns:
            The names in page order, then text order within each page.
        """
        started_at = time.perf_counter()
        located_names: list[LocatedName] = []

        for page in pages:
            page_text = build_page_text(page.words)
            if not page_text.text:
                continue  # A blank page: nothing to recognise.
            person_spans = self._recognizer.find_person_spans(page_text.text)
            located_names.extend(locate_names(page, page_text, person_spans, self._min_name_words))

        # Counts only: the names themselves are personal data.
        logger.info(
            "names located",
            extra={
                "page_count": len(pages),
                "name_segment_count": len(located_names),
                "duration_ms": elapsed_ms(started_at),
            },
        )
        return located_names
