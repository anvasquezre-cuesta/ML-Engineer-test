"""Composition root: the one place where the service's objects are built.

``build_container`` runs once per process, from the application's
``lifespan``. Heavy objects (OCR engine, NER and embedding models, vector
store, LLM client) are created here and shared by every request, instead of
being loaded per request or kept in module-level globals. Routers receive
them through FastAPI dependencies, and tests can replace them with
``app.dependency_overrides``.
"""

from dataclasses import dataclass

from app.adapters.anthropic_llm import AnthropicLlmClient
from app.adapters.chroma_store import ChromaVectorStore
from app.adapters.openai_compatible_llm import OpenAiCompatibleLlmClient
from app.adapters.spacy_ner import SpacyPersonRecognizer
from app.adapters.st_embedder import SentenceTransformerEmbedder
from app.adapters.tesseract_ocr import TesseractOcrEngine
from app.adapters.unconfigured_llm import UnconfiguredLlmClient
from app.config import Settings
from app.domain.ports import Embedder, LlmClient, VectorStore
from app.services.document_ocr import DocumentOcrService
from app.services.extraction import ExtractionService
from app.services.ingestion import IngestionService
from app.services.name_extraction import PersonNameExtractor
from app.services.question_answering import QuestionAnsweringService
from app.services.work_limiter import DocumentWorkLimiter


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
        question_answering: answers questions from the stored chunks.
        document_work_limiter: caps how many documents are processed at once.
    """

    settings: Settings
    document_ocr: DocumentOcrService
    name_extractor: PersonNameExtractor
    extraction: ExtractionService
    embedder: Embedder
    vector_store: VectorStore
    ingestion: IngestionService
    question_answering: QuestionAnsweringService
    document_work_limiter: DocumentWorkLimiter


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
    document_ocr = build_document_ocr(settings)
    name_extractor = build_name_extractor(settings)
    embedder = SentenceTransformerEmbedder(
        model_name=settings.embedding_model,
        batch_size=settings.embedding_batch_size,
    )
    vector_store = ChromaVectorStore(
        path=settings.vector_store_path,
        collection_name=settings.vector_collection_name,
        embedding_model=settings.embedding_model,
        max_retries=settings.vector_store_max_retries,
        retry_backoff_seconds=settings.vector_store_retry_backoff_seconds,
    )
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
        llm_client=build_llm_client(settings),
        top_k=settings.retrieval_top_k,
        min_similarity=settings.retrieval_min_similarity,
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
        question_answering=question_answering,
        document_work_limiter=build_document_work_limiter(settings),
    )


def build_document_work_limiter(settings: Settings) -> DocumentWorkLimiter:
    """Build the cap on documents processed at once, shared by every request."""
    return DocumentWorkLimiter(
        max_concurrent_documents=settings.max_concurrent_documents,
        retry_after_seconds=settings.busy_retry_after_seconds,
    )


def build_document_ocr(settings: Settings) -> DocumentOcrService:
    """Build the OCR service (Tesseract adapter plus PDF limits) from settings.

    Separate from ``build_container`` so the evaluation scripts can build
    only the parts they measure, wired exactly as in the service.

    Raises:
        pytesseract.TesseractNotFoundError: if Tesseract is not installed.
        ValueError: if the configured OCR language is not installed.
    """
    ocr_engine = TesseractOcrEngine(
        language=settings.ocr_language,
        page_segmentation_mode=settings.ocr_page_segmentation_mode,
        timeout_seconds=settings.ocr_timeout_seconds,
        min_word_confidence=settings.ocr_min_word_confidence,
    )
    return DocumentOcrService(
        ocr_engine=ocr_engine,
        render_dpi=settings.ocr_render_dpi,
        max_upload_size_bytes=settings.max_upload_size_bytes,
        max_pages=settings.max_pages_per_document,
        max_pixels_per_page=settings.max_pixels_per_page,
        time_budget_seconds=settings.ocr_document_time_budget_seconds,
        median_filter_px=settings.ocr_median_filter_px,
    )


def build_name_extractor(settings: Settings) -> PersonNameExtractor:
    """Build the person-name extractor with the configured spaCy model.

    Raises:
        OSError: if the configured spaCy model is not installed.
        ValueError: if the model has no entity recogniser.
    """
    return PersonNameExtractor(
        recognizer=SpacyPersonRecognizer(model_name=settings.ner_model),
        min_name_words=settings.ner_min_name_words,
    )


def build_llm_client(settings: Settings) -> LlmClient:
    """Build the LLM client chosen by ``DOCINT_LLM_PROVIDER``.

    A provider that cannot work without a key gets a stand-in client when
    the key is missing: the service still starts, and only questions fail,
    with a 503 that names the missing setting.
    """
    api_key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else None

    if settings.llm_provider == "anthropic":
        if api_key is None:
            return UnconfiguredLlmClient("DOCINT_LLM_API_KEY is not set for the anthropic provider")
        return AnthropicLlmClient(
            api_key=api_key,
            model=settings.llm_model,
            timeout_seconds=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            max_output_tokens=settings.llm_max_output_tokens,
            structured_output=settings.llm_structured_output,
        )

    # openai_compatible. Without a base URL the SDK calls OpenAI's own API,
    # which needs a key; a local server (the default) does not.
    if settings.llm_base_url is None and api_key is None:
        return UnconfiguredLlmClient(
            "DOCINT_LLM_BASE_URL or DOCINT_LLM_API_KEY must be set for openai_compatible"
        )
    return OpenAiCompatibleLlmClient(
        base_url=settings.llm_base_url,
        api_key=api_key,
        model=settings.llm_model,
        timeout_seconds=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        max_output_tokens=settings.llm_max_output_tokens,
        output_limit_field=settings.llm_output_limit_field,
        temperature=settings.llm_temperature,
        structured_output=settings.llm_structured_output,
    )
