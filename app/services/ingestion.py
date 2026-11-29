"""Ingestion use case: PDF bytes in, searchable chunks stored.

OCR every page, build each page's text exactly as extraction does, split it
into overlapping chunks, embed them in batches and store them under ids
derived from the file's content.

Chunk ids are ``<sha256 of the file>:<page>:<index>``:

- two different files never share ids, even with the same name, so a second
  ingest never overwrites the first;
- the same file always gets the same ids, and re-ingesting it replaces its
  chunks instead of duplicating them.
"""

import hashlib
import logging
import time

from app.domain.models import DocumentChunk
from app.domain.ports import Embedder, VectorStore
from app.services.chunking import chunk_text
from app.services.document_ocr import DocumentOcrService
from app.services.page_text import build_page_text
from app.timing import elapsed_ms

logger = logging.getLogger(__name__)


class IngestionService:
    """Indexes PDF documents for retrieval."""

    def __init__(
        self,
        document_ocr: DocumentOcrService,
        embedder: Embedder,
        vector_store: VectorStore,
        chunk_size_chars: int,
        chunk_overlap_chars: int,
    ) -> None:
        """Store the collaborators and chunking parameters.

        Args:
            document_ocr: turns PDF bytes into OCR pages.
            embedder: any implementation of the ``Embedder`` port.
            vector_store: any implementation of the ``VectorStore`` port.
            chunk_size_chars: largest chunk length in characters.
            chunk_overlap_chars: characters repeated between consecutive chunks.
        """
        self._document_ocr = document_ocr
        self._embedder = embedder
        self._vector_store = vector_store
        self._chunk_size_chars = chunk_size_chars
        self._chunk_overlap_chars = chunk_overlap_chars

    def ingest(self, pdf_bytes: bytes, file_name: str) -> int:
        """OCR, chunk, embed and store one PDF.

        Args:
            pdf_bytes: the uploaded file.
            file_name: the name shown in answer sources (no directory).

        Returns:
            How many chunks were stored; 0 if the PDF has no readable text.

        Raises:
            InvalidDocumentError: if the file is not a usable PDF.
            DocumentTooLargeError: if the file is over a size, page or pixel limit.
            OcrFailedError: if the OCR engine fails on a page.
            VectorStoreError: if the chunks cannot be stored.
        """
        started_at = time.perf_counter()
        document_id = hashlib.sha256(pdf_bytes).hexdigest()

        pages = self._document_ocr.read(pdf_bytes)
        chunks: list[DocumentChunk] = []
        for page in pages:
            page_text = build_page_text(page.words).text
            page_chunks = chunk_text(page_text, self._chunk_size_chars, self._chunk_overlap_chars)
            for chunk_index, text in enumerate(page_chunks):
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{document_id}:{page.page_number}:{chunk_index}",
                        document_id=document_id,
                        file_name=file_name,
                        page_number=page.page_number,
                        chunk_index=chunk_index,
                        text=text,
                    )
                )

        embeddings = self._embedder.embed_documents([chunk.text for chunk in chunks])
        self._vector_store.replace_document(document_id, chunks, embeddings)

        logger.info(
            "document ingested",
            extra={
                "document_id": document_id,
                "page_count": len(pages),
                "chunk_count": len(chunks),
                "duration_ms": elapsed_ms(started_at),
            },
        )
        return len(chunks)
