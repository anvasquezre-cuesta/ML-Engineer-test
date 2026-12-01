"""Service configuration.

Every tunable value of the service lives in ``Settings``. Defaults come from
the measurements in ``docs/decisions-detail.md``; any value can be overridden with an
environment variable named ``DOCINT_<FIELD_NAME>`` (for example
``DOCINT_OCR_RENDER_DPI=300``) or with a ``.env`` file.

Settings are validated when the application starts, so a wrong value stops the
service immediately instead of failing on the first request.
"""

from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.services.image_cleanup import is_valid_median_filter_size

BYTES_PER_MEGABYTE = 1024 * 1024

# The largest common office page, US Legal (8.5 x 14 in). At the configured
# render DPI it must fit the pixel budget, or ordinary documents would be
# rejected as too large.
LARGEST_COMMON_PAGE_INCHES = (8.5, 14.0)

# Tesseract page segmentation modes that return no words: 0 only detects
# orientation and script, 2 is not implemented.
PAGE_SEGMENTATION_MODES_WITHOUT_TEXT = {0, 2}

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
LlmProvider = Literal["openai_compatible", "anthropic"]
# Name of the reply-length limit in OpenAI-compatible requests. Local servers
# (Ollama) read "max_tokens" and ignore the newer name; OpenAI's recent
# models reject "max_tokens" and need "max_completion_tokens".
OutputLimitField = Literal["max_tokens", "max_completion_tokens"]


class Settings(BaseSettings):
    """All tunable values, read from ``DOCINT_*`` environment variables.

    Raises:
        pydantic.ValidationError: when a value has the wrong type, is out of
            its allowed range, or two values contradict each other.
    """

    model_config = SettingsConfigDict(
        env_prefix="DOCINT_",
        env_file=".env",
        env_file_encoding="utf-8",
        # An empty variable (``DOCINT_LLM_API_KEY=``) means "use the default",
        # not "an empty string".
        env_ignore_empty=True,
        # A .env file may also hold variables for other tools (Docker Compose,
        # for example), so unknown keys are ignored rather than rejected.
        extra="ignore",
    )

    # --- Logging ---
    log_level: LogLevel = "INFO"

    # --- Input limits (protect memory and CPU from oversized uploads) ---
    max_upload_size_mb: int = Field(default=20, gt=0)
    max_pages_per_document: int = Field(default=100, gt=0)
    # Pixel budget for one rendered page (width x height). At 200 DPI an A4
    # page is about 3.9 million pixels; the budget rejects crafted PDFs with
    # huge pages before they are rendered.
    max_pixels_per_page: int = Field(default=25_000_000, gt=0)
    # Requested names are each compared with every extracted name; these
    # bound that work and the size of one name.
    max_requested_names: int = Field(default=1000, gt=0)
    max_requested_name_chars: int = Field(default=100, gt=0)

    # --- Load (back-pressure) ---
    # Documents processed at once by /api/extract and /api/ingest; more are
    # refused with 503. NER and embeddings already run one at a time behind
    # a lock, so beyond two documents only OCR runs in parallel and every
    # request gets slower.
    max_concurrent_documents: int = Field(default=2, gt=0)
    # Sent as Retry-After with that 503; a typical few-page document takes
    # a few seconds.
    busy_retry_after_seconds: int = Field(default=10, gt=0)

    # --- OCR ---
    ocr_render_dpi: int = Field(default=200, ge=72, le=600)
    # English plus the main Western European languages: without their data
    # Tesseract drops or misreads accents in names ("Göran" -> "G6ran").
    # Measured on the synthetic scans: recall of accented names 0.54 -> 0.81,
    # OCR 30-40 % slower; the sample PDFs keep 55/55 (decisions-detail §4).
    ocr_language: str = Field(default="eng+spa+deu+fra", min_length=1)
    # Tesseract page segmentation mode 3: fully automatic layout analysis
    # (Tesseract's own default), which fits memos and reports.
    ocr_page_segmentation_mode: int = Field(default=3, ge=0, le=13)
    # Tesseract confidence is 0-100. Correct words can score low, so the
    # default keeps every word.
    ocr_min_word_confidence: float = Field(default=0.0, ge=0.0, le=100.0)
    # Median filter applied to the page image before OCR, in pixels (odd,
    # >= 3); 0 turns it off. It removes scanner speckle that can hide thin
    # text from Tesseract. Measured on the synthetic scans: recall on the
    # noisiest pages 0.62 -> 0.82, 1-3 points lower on clean ones, F1 0.84 ->
    # 0.87; the sample PDFs keep 55/55. Sized for 200 DPI: below that it
    # erases stroke detail, so set 0 (decisions-detail §4).
    ocr_median_filter_px: int = Field(default=3, ge=0)
    ocr_timeout_seconds: float = Field(default=30.0, gt=0.0)
    # Total time to read one document, checked before each page. At about
    # 0.6 s per page, a document at the page limit (100) needs about 60 s.
    ocr_document_time_budget_seconds: float = Field(default=120.0, gt=0.0)

    # --- Named-entity recognition ---
    ner_model: str = Field(default="en_core_web_trf", min_length=1)
    ner_min_name_words: int = Field(default=2, ge=1)

    # --- Fuzzy matching ---
    fuzzy_match_threshold: float = Field(default=0.90, ge=0.0, le=1.0)

    # --- Retrieval (chunking, embeddings, vector store) ---
    embedding_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2", min_length=1)
    embedding_batch_size: int = Field(default=32, gt=0)
    chunk_size_chars: int = Field(default=500, gt=0)
    chunk_overlap_chars: int = Field(default=75, ge=0)
    retrieval_top_k: int = Field(default=5, gt=0)
    # Cosine similarity below which a retrieved chunk is dropped as junk. Kept
    # low on purpose: answerable and unanswerable questions score almost the
    # same, so the prompt, not this floor, decides "not in the documents".
    retrieval_min_similarity: float = Field(default=0.10, ge=-1.0, le=1.0)
    vector_store_path: Path = Path("data/chroma")
    # Chroma requires collection names of at least 3 characters.
    vector_collection_name: str = Field(default="documents", min_length=3)
    # Embedded Chroma runs in-process (no network timeout applies); failed
    # operations are retried, with a pause that doubles after each attempt.
    vector_store_max_retries: int = Field(default=2, ge=0)
    vector_store_retry_backoff_seconds: float = Field(default=0.1, ge=0.0)

    # --- LLM ---
    # Default: a local OpenAI-compatible server (Ollama), so document text
    # never leaves the machine and development costs nothing.
    llm_provider: LlmProvider = "openai_compatible"
    llm_base_url: str | None = "http://localhost:11434/v1"
    llm_api_key: SecretStr | None = None
    llm_model: str = Field(default="qwen2.5:7b", min_length=1)
    # Per attempt: a question can wait up to timeout x (1 + retries) before a
    # 503. Local answers take ~1-8 s, so 30 s leaves room for a cold start
    # while capping the worst case at 90 s.
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0)
    llm_max_retries: int = Field(default=2, ge=0)
    llm_max_output_tokens: int = Field(default=512, gt=0)
    llm_output_limit_field: OutputLimitField = "max_tokens"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    # Ask the provider to enforce the reply's JSON structure (OpenAI-compatible
    # "json_schema" response format, Anthropic structured outputs). Turn off
    # for servers that do not support it; the reply is validated either way.
    llm_structured_output: bool = True

    @property
    def max_upload_size_bytes(self) -> int:
        """Upload size limit converted to bytes."""
        return self.max_upload_size_mb * BYTES_PER_MEGABYTE

    @field_validator("ocr_page_segmentation_mode")
    @classmethod
    def check_page_segmentation_mode_returns_text(cls, mode: int) -> int:
        """Reject the Tesseract modes that never return words.

        Raises:
            ValueError: if the mode is 0 or 2.
        """
        if mode in PAGE_SEGMENTATION_MODES_WITHOUT_TEXT:
            raise ValueError(f"page segmentation mode {mode} returns no text; use 1 or 3-13")
        return mode

    @field_validator("ocr_median_filter_px")
    @classmethod
    def check_median_filter_size(cls, size_px: int) -> int:
        """Accept 0 (off) or an odd window of at least 3 pixels.

        Raises:
            ValueError: for any other size.
        """
        if not is_valid_median_filter_size(size_px):
            raise ValueError(f"median filter size must be 0 or an odd number >= 3, got {size_px}")
        return size_px

    @model_validator(mode="after")
    def check_common_pages_fit_the_pixel_budget(self) -> Self:
        """Reject a render DPI at which ordinary pages exceed the pixel budget.

        Raises:
            ValueError: if a US Legal page at ``ocr_render_dpi`` has more
                pixels than ``max_pixels_per_page``.
        """
        width_inches, height_inches = LARGEST_COMMON_PAGE_INCHES
        page_pixels = round(width_inches * self.ocr_render_dpi) * round(
            height_inches * self.ocr_render_dpi
        )
        if page_pixels > self.max_pixels_per_page:
            raise ValueError(
                f"at ocr_render_dpi={self.ocr_render_dpi} a US Legal page has {page_pixels} "
                f"pixels, over max_pixels_per_page ({self.max_pixels_per_page}); "
                "lower the DPI or raise the budget"
            )
        return self

    @model_validator(mode="after")
    def check_chunk_overlap_is_smaller_than_chunk(self) -> Self:
        """Reject an overlap that would make chunking never advance.

        Raises:
            ValueError: if ``chunk_overlap_chars >= chunk_size_chars``.
        """
        if self.chunk_overlap_chars >= self.chunk_size_chars:
            raise ValueError(
                f"chunk_overlap_chars ({self.chunk_overlap_chars}) must be smaller than "
                f"chunk_size_chars ({self.chunk_size_chars})"
            )
        return self
