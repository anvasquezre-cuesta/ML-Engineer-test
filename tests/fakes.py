"""Fake adapters for fast tests.

Each fake implements a port (``app/domain/ports.py``) with predictable
behaviour and no external tool or model, so tests run in milliseconds.
"""

from PIL import Image

from app.config import Settings
from app.container import Container
from app.domain.errors import OcrFailedError
from app.domain.models import Box, CharSpan, LineId, OcrWord
from app.services.document_ocr import DocumentOcrService
from app.services.extraction import ExtractionService
from app.services.name_extraction import PersonNameExtractor


class FakeOcrEngine:
    """Returns one word covering a fixed pixel box and records every call."""

    def __init__(self, failing_call_index: int | None = None) -> None:
        """Args:
        failing_call_index: the call (0-based) that raises ``OcrFailedError``.
        """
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


class FakePersonRecognizer:
    """Reports every occurrence of a fixed list of names as a person.

    Records the texts it receives, so tests can check what was sent.
    """

    def __init__(self, names: list[str]) -> None:
        self.texts_seen: list[str] = []
        self._names = names

    def find_person_spans(self, text: str) -> list[CharSpan]:
        self.texts_seen.append(text)
        spans = []
        for name in self._names:
            start = text.find(name)
            while start != -1:
                spans.append(CharSpan(start=start, end=start + len(name)))
                start = text.find(name, start + 1)
        return sorted(spans, key=lambda span: span.start)


def build_fake_container(settings: Settings) -> Container:
    """Container builder for fast tests: same services, fake adapters."""
    document_ocr = DocumentOcrService(
        ocr_engine=FakeOcrEngine(),
        render_dpi=settings.ocr_render_dpi,
        max_upload_size_bytes=settings.max_upload_size_bytes,
        max_pages=settings.max_pages_per_document,
        max_pixels_per_page=settings.max_pixels_per_page,
    )
    name_extractor = PersonNameExtractor(
        recognizer=FakePersonRecognizer(names=[]),
        min_name_words=settings.ner_min_name_words,
    )
    extraction = ExtractionService(
        document_ocr=document_ocr,
        name_extractor=name_extractor,
        fuzzy_match_threshold=settings.fuzzy_match_threshold,
    )
    return Container(
        settings=settings,
        document_ocr=document_ocr,
        name_extractor=name_extractor,
        extraction=extraction,
    )
