"""Fake adapters for fast tests.

Each fake implements a port (``app/domain/ports.py``) with predictable
behaviour and no external tool or model, so tests run in milliseconds.
"""

import hashlib
from collections.abc import Sequence

from PIL import Image

from app.config import Settings
from app.container import Container, build_document_work_limiter
from app.domain.errors import OcrFailedError
from app.domain.models import (
    Box,
    CharSpan,
    DocumentChunk,
    LineId,
    LlmReply,
    OcrWord,
    ResponseSchema,
    RetrievedChunk,
)
from app.services.document_ocr import DocumentOcrService
from app.services.extraction import ExtractionService
from app.services.ingestion import IngestionService
from app.services.name_extraction import PersonNameExtractor
from app.services.question_answering import QuestionAnsweringService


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


FAKE_EMBEDDING_DIMENSIONS = 8


class FakeEmbedder:
    """Deterministic vectors from a hash of the text; records what it embedded."""

    def __init__(self) -> None:
        self.texts_seen: list[str] = []

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.texts_seen.extend(texts)
        return [self._vector_of(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector_of(text)

    @staticmethod
    def _vector_of(text: str) -> list[float]:
        digest = hashlib.sha256(text.encode()).digest()
        return [byte / 255 for byte in digest[:FAKE_EMBEDDING_DIMENSIONS]]


class InMemoryVectorStore:
    """Keeps chunks in a dict; search returns them in insertion order."""

    def __init__(self) -> None:
        self.chunks: dict[str, DocumentChunk] = {}

    def replace_document(
        self,
        document_id: str,
        chunks: Sequence[DocumentChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        self.chunks = {
            chunk_id: chunk
            for chunk_id, chunk in self.chunks.items()
            if chunk.document_id != document_id
        }
        for chunk in chunks:
            self.chunks[chunk.chunk_id] = chunk

    def search(self, query_embedding: Sequence[float], top_k: int) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(chunk, similarity=0.5) for chunk in list(self.chunks.values())[:top_k]
        ]


# A reply in the JSON format the prompt asks for.
FOUND_REPLY = '{"found": true, "answer": "Robert Chen."}'
NOT_FOUND_REPLY = '{"found": false, "answer": ""}'


class FakeLlmClient:
    """Returns a fixed reply (or raises); records every prompt and response schema."""

    def __init__(self, reply: str = FOUND_REPLY, error: Exception | None = None) -> None:
        self.prompts: list[tuple[str, str]] = []
        self.response_schemas: list[ResponseSchema | None] = []
        self._reply = reply
        self._error = error

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: ResponseSchema | None = None,
    ) -> LlmReply:
        self.prompts.append((system_prompt, user_prompt))
        self.response_schemas.append(response_schema)
        if self._error is not None:
            raise self._error
        return LlmReply(text=self._reply, input_tokens=100, output_tokens=10)


def build_fake_container(settings: Settings) -> Container:
    """Container builder for fast tests: same services, fake adapters."""
    document_ocr = DocumentOcrService(
        ocr_engine=FakeOcrEngine(),
        render_dpi=settings.ocr_render_dpi,
        max_upload_size_bytes=settings.max_upload_size_bytes,
        max_pages=settings.max_pages_per_document,
        max_pixels_per_page=settings.max_pixels_per_page,
        time_budget_seconds=settings.ocr_document_time_budget_seconds,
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
    embedder = FakeEmbedder()
    vector_store = InMemoryVectorStore()
    ingestion = IngestionService(
        document_ocr=document_ocr,
        embedder=embedder,
        vector_store=vector_store,
        chunk_size_chars=settings.chunk_size_chars,
        chunk_overlap_chars=settings.chunk_overlap_chars,
    )
    question_answering = QuestionAnsweringService(
        embedder=embedder,
        vector_store=vector_store,
        llm_client=FakeLlmClient(),
        top_k=settings.retrieval_top_k,
        min_similarity=settings.retrieval_min_similarity,
    )
    return Container(
        settings=settings,
        document_ocr=document_ocr,
        name_extractor=name_extractor,
        extraction=extraction,
        embedder=embedder,
        vector_store=vector_store,
        ingestion=ingestion,
        question_answering=question_answering,
        document_work_limiter=build_document_work_limiter(settings),
    )
