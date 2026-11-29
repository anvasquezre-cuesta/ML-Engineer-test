"""Composition root: the one place where the service's objects are built.

``build_container`` runs once per process, from the application's
``lifespan``. Heavy objects (OCR engine, NER and embedding models, vector
store, LLM client) are created here and shared by every request, instead of
being loaded per request or kept in module-level globals. Routers receive
them through FastAPI dependencies, and tests can replace them with
``app.dependency_overrides``.
"""

from dataclasses import dataclass

from app.adapters.chroma_store import ChromaVectorStore
from app.adapters.spacy_ner import SpacyPersonRecognizer
from app.adapters.st_embedder import SentenceTransformerEmbedder
from app.adapters.tesseract_ocr import TesseractOcrEngine
from app.config import Settings
from app.domain.ports import Embedder, VectorStore
from app.services.document_ocr import DocumentOcrService
from app.services.extraction import ExtractionService
from app.services.ingestion import IngestionService
from app.services.name_extraction import PersonNameExtractor


@dataclass(frozen=True)
class Container:
    """Everything the routers need, built once at startup.

    Attributes:
        settings: the validated service configuration.
        document_ocr: turns PDF bytes into OCR pages with boxes in points.
        name_extractor: finds person names, with boxes, on OCR pages.
        extraction: the full extraction use case (OCR, names, fuzzy matching).
        embedder: turns texts and questions into vectors.
        vector_store: stores chunk vectors and searches them.
        ingestion: indexes documents for retrieval (OCR, chunks, embeddings).
    """

    settings: Settings
    document_ocr: DocumentOcrService
    name_extractor: PersonNameExtractor
    extraction: ExtractionService
    embedder: Embedder
    vector_store: VectorStore
    ingestion: IngestionService


def build_container(settings: Settings) -> Container:
    """Build the adapters and services from validated settings.

    Args:
        settings: the configuration every component is built from.

    Returns:
        A container ready to be stored in ``app.state``.

    Raises:
        pytesseract.TesseractNotFoundError: if Tesseract is not installed.
        ValueError: if the configured OCR language is not installed, or
            the spaCy model has no entity recogniser.
        OSError: if the configured spaCy model is not installed.
        VectorStoreError: if the vector store cannot be opened.
    """
    ocr_engine = TesseractOcrEngine(
        language=settings.ocr_language,
        page_segmentation_mode=settings.ocr_page_segmentation_mode,
        timeout_seconds=settings.ocr_timeout_seconds,
        min_word_confidence=settings.ocr_min_word_confidence,
    )
    document_ocr = DocumentOcrService(
        ocr_engine=ocr_engine,
        render_dpi=settings.ocr_render_dpi,
        max_upload_size_bytes=settings.max_upload_size_bytes,
        max_pages=settings.max_pages_per_document,
        max_pixels_per_page=settings.max_pixels_per_page,
    )
    name_extractor = PersonNameExtractor(
        recognizer=SpacyPersonRecognizer(model_name=settings.ner_model),
        min_name_words=settings.ner_min_name_words,
    )
    embedder = SentenceTransformerEmbedder(
        model_name=settings.embedding_model,
        batch_size=settings.embedding_batch_size,
    )
    vector_store = ChromaVectorStore(
        path=settings.vector_store_path,
        collection_name=settings.vector_collection_name,
    )
    ingestion = IngestionService(
        document_ocr=document_ocr,
        embedder=embedder,
        vector_store=vector_store,
        chunk_size_chars=settings.chunk_size_chars,
        chunk_overlap_chars=settings.chunk_overlap_chars,
    )
    return Container(
        settings=settings,
        document_ocr=document_ocr,
        name_extractor=name_extractor,
        extraction=ExtractionService(
            document_ocr=document_ocr,
            name_extractor=name_extractor,
            fuzzy_match_threshold=settings.fuzzy_match_threshold,
        ),
        embedder=embedder,
        vector_store=vector_store,
        ingestion=ingestion,
    )
