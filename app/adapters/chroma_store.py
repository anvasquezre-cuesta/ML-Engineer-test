"""Vector store adapter for Chroma, embedded and persisted on disk.

Implements the ``VectorStore`` port. Chroma keeps each chunk's vector, text
and metadata, and finds the closest vectors to a query with an HNSW index
(an approximate nearest-neighbour graph), using cosine distance.

Every Chroma failure is wrapped in ``VectorStoreError``, so callers (and the
HTTP layer, which answers 503) never depend on Chroma's own exceptions.

Resilience in embedded mode:

- **Retries.** Each operation is retried a few times with a growing pause
  before giving up (a busy SQLite file, for example, clears quickly). Every
  operation is safe to repeat: searches change nothing, and writes use
  content-derived ids, so writing the same chunks twice leaves one copy.
- **No timeout.** Chroma runs inside this process; a call in progress cannot
  be cancelled safely from another thread. A client-server store (Chroma
  server, Qdrant) would get a network timeout as well; the ``VectorStore``
  port makes that a new adapter.
"""

import logging
import time
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import TypeVar

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.domain.errors import VectorStoreError
from app.domain.models import DocumentChunk, RetrievedChunk

logger = logging.getLogger(__name__)

# Cosine distance = 1 - cosine similarity; it ignores vector length.
COLLECTION_METADATA = {"hnsw:space": "cosine"}

# What a search returns besides the ids.
SEARCH_FIELDS = ["documents", "metadatas", "distances"]

Result = TypeVar("Result")


class ChromaVectorStore:
    """Stores and searches document chunks in a persistent Chroma collection."""

    def __init__(
        self,
        path: Path,
        collection_name: str,
        max_retries: int,
        retry_backoff_seconds: float,
    ) -> None:
        """Open (or create) the collection.

        Args:
            path: directory where Chroma keeps its files.
            collection_name: the collection holding every document's chunks.
            max_retries: extra attempts after a failed operation.
            retry_backoff_seconds: pause before the first retry; it doubles
                for each later one.

        Raises:
            VectorStoreError: if the store cannot be opened.
        """
        self._max_retries = max_retries
        self._retry_backoff_seconds = retry_backoff_seconds
        try:
            client = chromadb.PersistentClient(
                path=str(path),
                # Chroma would otherwise send anonymous usage statistics;
                # nothing about the documents should leave the machine.
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            self._collection = client.get_or_create_collection(
                name=collection_name, metadata=COLLECTION_METADATA
            )
            # Chroma rejects a single call with more items than this.
            self._max_batch_size = client.get_max_batch_size()
        except Exception as error:  # Chroma raises many types; all mean the same here.
            raise VectorStoreError("The vector store could not be opened") from error
        logger.info("vector store opened", extra={"path": str(path), "collection": collection_name})

    def replace_document(
        self,
        document_id: str,
        chunks: Sequence[DocumentChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        """Store a document's chunks, then remove the chunks it no longer has.

        Writing before deleting means a failure never loses the document: at
        worst its old chunks stay next to some new ones, and repeating the
        ingest finishes the job. Stale chunks (a re-ingested document that
        now yields fewer, for example after a chunk size change) are deleted
        by id; other documents are never touched.

        Raises:
            VectorStoreError: if the store cannot be written.
        """
        for start in range(0, len(chunks), self._max_batch_size):
            batch_end = start + self._max_batch_size
            self._with_retries(
                "save the document",
                partial(self._upsert, chunks[start:batch_end], embeddings[start:batch_end]),
            )

        stored_ids = self._with_retries("save the document", partial(self._ids_of, document_id))
        new_ids = {chunk.chunk_id for chunk in chunks}
        stale_ids = sorted(set(stored_ids) - new_ids)
        for start in range(0, len(stale_ids), self._max_batch_size):
            batch_ids = stale_ids[start : start + self._max_batch_size]
            self._with_retries("save the document", partial(self._delete, batch_ids))

    def search(self, query_embedding: Sequence[float], top_k: int) -> list[RetrievedChunk]:
        """Return up to ``top_k`` stored chunks, most similar first.

        Raises:
            VectorStoreError: if the store cannot be read.
        """
        result = self._with_retries(
            "be searched",
            lambda: self._collection.query(
                query_embeddings=[list(query_embedding)],
                n_results=top_k,
                include=SEARCH_FIELDS,
            ),
        )

        # Chroma answers per query; there is exactly one query here.
        ids = result["ids"][0]
        texts = result["documents"][0]
        metadatas = result["metadatas"][0]
        distances = result["distances"][0]
        return [
            RetrievedChunk(
                chunk=_chunk_from(chunk_id, text, metadata),
                similarity=1.0 - distance,
            )
            for chunk_id, text, metadata, distance in zip(
                ids, texts, metadatas, distances, strict=True
            )
        ]

    def _upsert(
        self, chunks: Sequence[DocumentChunk], embeddings: Sequence[Sequence[float]]
    ) -> None:
        """Write chunks with their vectors; an existing id is overwritten."""
        self._collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            embeddings=[list(embedding) for embedding in embeddings],
            documents=[chunk.text for chunk in chunks],
            metadatas=[_metadata_of(chunk) for chunk in chunks],
        )

    def _ids_of(self, document_id: str) -> list[str]:
        """The ids of every chunk stored for one document."""
        stored = self._collection.get(where={"document_id": document_id}, include=[])
        return list(stored["ids"])

    def _delete(self, chunk_ids: Sequence[str]) -> None:
        """Remove chunks by id."""
        self._collection.delete(ids=list(chunk_ids))

    def _with_retries(self, action: str, operation: Callable[[], Result]) -> Result:
        """Run ``operation``, retrying after a failure with a doubling pause.

        Args:
            action: completes "The vector store could not ..." in the error.
            operation: the Chroma call; it must be safe to repeat.

        Raises:
            VectorStoreError: if the last attempt also fails.
        """
        retries_done = 0
        pause_seconds = self._retry_backoff_seconds
        while True:
            try:
                return operation()
            except Exception as error:  # Chroma raises many types; all mean the same here.
                if retries_done == self._max_retries:
                    raise VectorStoreError(f"The vector store could not {action}") from error
                logger.warning(
                    "vector store operation failed, retrying",
                    extra={
                        "action": action,
                        "retry": retries_done + 1,
                        "error": type(error).__name__,
                    },
                )
                time.sleep(pause_seconds)
                pause_seconds *= 2
                retries_done += 1


def _metadata_of(chunk: DocumentChunk) -> dict[str, str | int]:
    """The fields stored next to a chunk's vector and text."""
    return {
        "document_id": chunk.document_id,
        "file_name": chunk.file_name,
        "page_number": chunk.page_number,
        "chunk_index": chunk.chunk_index,
    }


def _chunk_from(chunk_id: str, text: str, metadata: dict) -> DocumentChunk:
    """Rebuild a ``DocumentChunk`` from what Chroma returns."""
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id=str(metadata["document_id"]),
        file_name=str(metadata["file_name"]),
        page_number=int(metadata["page_number"]),
        chunk_index=int(metadata["chunk_index"]),
        text=text,
    )
