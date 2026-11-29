"""Vector store adapter for Chroma, embedded and persisted on disk.

Implements the ``VectorStore`` port. Chroma keeps each chunk's vector, text
and metadata, and finds the closest vectors to a query with an HNSW index
(an approximate nearest-neighbour graph), using cosine distance.

Every Chroma failure is wrapped in ``VectorStoreError``, so callers (and the
HTTP layer, which answers 503) never depend on Chroma's own exceptions.
"""

import logging
from collections.abc import Sequence
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.domain.errors import VectorStoreError
from app.domain.models import DocumentChunk, RetrievedChunk

logger = logging.getLogger(__name__)

# Cosine distance = 1 - cosine similarity; it ignores vector length.
COLLECTION_METADATA = {"hnsw:space": "cosine"}

# What a search returns besides the ids.
SEARCH_FIELDS = ["documents", "metadatas", "distances"]


class ChromaVectorStore:
    """Stores and searches document chunks in a persistent Chroma collection."""

    def __init__(self, path: Path, collection_name: str) -> None:
        """Open (or create) the collection.

        Args:
            path: directory where Chroma keeps its files.
            collection_name: the collection holding every document's chunks.

        Raises:
            VectorStoreError: if the store cannot be opened.
        """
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
        except Exception as error:  # Chroma raises many types; all mean the same here.
            raise VectorStoreError("The vector store could not be opened") from error
        logger.info("vector store opened", extra={"path": str(path), "collection": collection_name})

    def replace_document(
        self,
        document_id: str,
        chunks: Sequence[DocumentChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        """Store a document's chunks, removing the chunks it had before.

        Deleting first means a re-ingested document never keeps stale chunks,
        even if it now produces fewer of them (for example after a chunk size
        change). Other documents are never touched: the delete is filtered by
        this document's id.

        Raises:
            VectorStoreError: if the store cannot be written.
        """
        try:
            self._collection.delete(where={"document_id": document_id})
            if chunks:
                self._collection.upsert(
                    ids=[chunk.chunk_id for chunk in chunks],
                    embeddings=[list(embedding) for embedding in embeddings],
                    documents=[chunk.text for chunk in chunks],
                    metadatas=[_metadata_of(chunk) for chunk in chunks],
                )
        except Exception as error:
            raise VectorStoreError("The vector store could not save the document") from error

    def search(self, query_embedding: Sequence[float], top_k: int) -> list[RetrievedChunk]:
        """Return up to ``top_k`` stored chunks, most similar first.

        Raises:
            VectorStoreError: if the store cannot be read.
        """
        try:
            result = self._collection.query(
                query_embeddings=[list(query_embedding)],
                n_results=top_k,
                include=SEARCH_FIELDS,
            )
        except Exception as error:
            raise VectorStoreError("The vector store could not be searched") from error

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
