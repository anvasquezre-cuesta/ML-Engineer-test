"""Shared setup for the retrieval and answering benchmarks.

Loads the labelled questions and indexes the sample PDFs with the service's
own ingestion service into a throwaway vector store.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from app.adapters.chroma_store import ChromaVectorStore
from app.adapters.st_embedder import SentenceTransformerEmbedder
from app.config import Settings
from app.container import build_document_ocr
from app.domain.models import RetrievedChunk
from app.services.ingestion import IngestionService
from eval.measurement import DATA_DIR, read_sample_pdfs


@dataclass(frozen=True)
class EvalQuestion:
    """One question from ``eval/data/questions.json``.

    Attributes:
        question: the text sent to the service.
        file: the PDF holding the answer; None if the documents do not answer it.
        page: 0-based page holding the answer; None if unanswerable.
        evidence: a short quote that a relevant chunk must contain.
        key_facts: strings a correct answer must mention (case-insensitive).
    """

    question: str
    file: str | None
    page: int | None
    evidence: str | None
    key_facts: tuple[str, ...]

    @property
    def answerable(self) -> bool:
        """Whether the documents contain the answer."""
        return self.evidence is not None


def load_questions() -> list[EvalQuestion]:
    """Read the labelled questions."""
    document = json.loads((DATA_DIR / "questions.json").read_text(encoding="utf-8"))
    return [
        EvalQuestion(
            question=entry["question"],
            file=entry["file"],
            page=entry["page"],
            evidence=entry["evidence"],
            key_facts=tuple(entry["key_facts"]),
        )
        for entry in document["questions"]
    ]


def collapse_whitespace(text: str) -> str:
    """Lower-case ``text`` and turn every run of whitespace into one space.

    Page text joins paragraphs with newlines; the evidence quotes use spaces.
    """
    return " ".join(text.casefold().split())


def is_relevant(retrieved: RetrievedChunk, question: EvalQuestion) -> bool:
    """Whether a retrieved chunk comes from the right file and contains the evidence."""
    if question.evidence is None:
        return False
    same_file = retrieved.chunk.file_name == question.file
    contains_evidence = collapse_whitespace(question.evidence) in collapse_whitespace(
        retrieved.chunk.text
    )
    return same_file and contains_evidence


def first_relevant_rank(retrieved: list[RetrievedChunk], question: EvalQuestion) -> int | None:
    """1-based rank of the first relevant chunk, or None if no chunk is relevant."""
    for rank, chunk in enumerate(retrieved, start=1):
        if is_relevant(chunk, question):
            return rank
    return None


def build_indexed_store(
    settings: Settings, store_directory: Path
) -> tuple[SentenceTransformerEmbedder, ChromaVectorStore, int]:
    """Ingest every sample PDF with the service's ingestion service.

    Args:
        settings: chooses the embedding model and the chunk size and overlap.
        store_directory: an empty directory for the throwaway Chroma store.

    Returns:
        The embedder, the filled store and the number of chunks stored.
    """
    embedder = SentenceTransformerEmbedder(
        model_name=settings.embedding_model, batch_size=settings.embedding_batch_size
    )
    vector_store = ChromaVectorStore(
        path=store_directory,
        collection_name=settings.vector_collection_name,
        embedding_model=settings.embedding_model,
        max_retries=settings.vector_store_max_retries,
        retry_backoff_seconds=settings.vector_store_retry_backoff_seconds,
    )
    ingestion = IngestionService(
        document_ocr=build_document_ocr(settings),
        embedder=embedder,
        vector_store=vector_store,
        chunk_size_chars=settings.chunk_size_chars,
        chunk_overlap_chars=settings.chunk_overlap_chars,
    )
    chunk_count = 0
    for file_name, pdf_bytes in read_sample_pdfs().items():
        chunk_count += ingestion.ingest(pdf_bytes, file_name)
    return embedder, vector_store, chunk_count
