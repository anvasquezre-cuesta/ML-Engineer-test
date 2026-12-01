"""Tests for ``IngestionService`` with fake adapters."""

import hashlib

from app.domain.models import Box, LineId, OcrPage, PageWord
from app.services.ingestion import IngestionService
from tests.fakes import FakeEmbedder, InMemoryVectorStore
from tests.pdf_builders import make_pdf


class FakeDocumentOcr:
    """Returns pages whose text is given per test; one word per text token."""

    def __init__(self, page_texts: list[str]) -> None:
        self._page_texts = page_texts

    def read(self, pdf_bytes: bytes) -> list[OcrPage]:
        pages = []
        for page_number, text in enumerate(self._page_texts):
            words = tuple(
                PageWord(token, 95.0, Box(0, 0, 10, 10), LineId(1, 1, 1)) for token in text.split()
            )
            pages.append(OcrPage(page_number, 612, 792, words))
        return pages


def make_service(
    page_texts: list[str], store: InMemoryVectorStore, embedder: FakeEmbedder | None = None
) -> IngestionService:
    return IngestionService(
        document_ocr=FakeDocumentOcr(page_texts),
        embedder=embedder or FakeEmbedder(),
        vector_store=store,
        chunk_size_chars=40,
        chunk_overlap_chars=10,
    )


LONG_PAGE = "Robert Chen has been promoted to Vice President of Engineering this quarter"


def test_chunks_carry_page_file_and_content_derived_ids() -> None:
    store = InMemoryVectorStore()
    pdf_bytes = make_pdf(["unused by the fake OCR"])

    chunks_stored = make_service(["first page text", LONG_PAGE], store).ingest(
        pdf_bytes, "memo.pdf"
    )

    document_id = hashlib.sha256(pdf_bytes).hexdigest()
    stored = list(store.chunks.values())
    assert chunks_stored == len(stored) > 2
    assert stored[0].chunk_id == f"{document_id}:0:0"
    assert stored[1].chunk_id == f"{document_id}:1:0"
    assert stored[2].chunk_id == f"{document_id}:1:1"
    assert {chunk.file_name for chunk in stored} == {"memo.pdf"}
    assert {chunk.page_number for chunk in stored} == {0, 1}


def test_every_chunk_is_embedded_in_order() -> None:
    store = InMemoryVectorStore()
    embedder = FakeEmbedder()

    make_service([LONG_PAGE], store, embedder).ingest(b"%PDF-a", "a.pdf")

    assert embedder.texts_seen == [chunk.text for chunk in store.chunks.values()]


def test_two_documents_are_both_kept() -> None:
    store = InMemoryVectorStore()
    service = make_service([LONG_PAGE], store)

    first = service.ingest(b"%PDF-first document", "same-name.pdf")
    second = service.ingest(b"%PDF-second document", "same-name.pdf")

    assert len(store.chunks) == first + second
    assert len({chunk.document_id for chunk in store.chunks.values()}) == 2


def test_ingesting_the_same_document_again_replaces_its_chunks() -> None:
    store = InMemoryVectorStore()

    first = make_service([LONG_PAGE], store).ingest(b"%PDF-same", "a.pdf")
    second = make_service([LONG_PAGE], store).ingest(b"%PDF-same", "a.pdf")

    assert first == second == len(store.chunks)


def test_reingest_with_fewer_chunks_leaves_no_stale_chunks() -> None:
    store = InMemoryVectorStore()
    make_service([LONG_PAGE, LONG_PAGE], store).ingest(b"%PDF-same", "a.pdf")

    make_service([LONG_PAGE], store).ingest(b"%PDF-same", "a.pdf")

    assert {chunk.page_number for chunk in store.chunks.values()} == {0}


def test_document_without_text_stores_nothing() -> None:
    store = InMemoryVectorStore()

    assert make_service(["", "   "], store).ingest(b"%PDF-blank", "blank.pdf") == 0
    assert store.chunks == {}
