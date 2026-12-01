"""RAG endpoints: ``POST /api/ingest`` and ``POST /api/ask``.

The routers stay thin: read and validate the request, call the service,
return the contract. Domain errors become HTTP responses in
``app/api/error_handlers.py`` (bad upload 400/413, vector store or LLM down
or service busy 503).
"""

import unicodedata
from pathlib import PureWindowsPath
from typing import Annotated

from fastapi import APIRouter, Depends, File, UploadFile
from fastapi.exceptions import RequestValidationError

from app.api.dependencies import (
    get_document_work_limiter,
    get_ingestion_service,
    get_question_answering_service,
    get_settings,
)
from app.api.uploads import read_upload
from app.config import Settings
from app.models.schemas import IngestResponse, RAGRequest, RAGResponse
from app.services.ingestion import IngestionService
from app.services.question_answering import QuestionAnsweringService
from app.services.work_limiter import DocumentWorkLimiter

router = APIRouter()

INGEST_SUCCESS_STATUS = "ok"
# The PDF was valid but OCR found no text (a blank scan): nothing is searchable.
INGEST_NO_TEXT_STATUS = "no_text"

# Used in answer sources when the client sends no file name.
DEFAULT_FILE_NAME = "document.pdf"

# The usual file-name limit of file systems; longer names are cut. The name
# is client input that ends up in the prompt and in every answer's sources.
MAX_FILE_NAME_CHARS = 255


@router.post("/ingest", response_model=IngestResponse)
def ingest(
    pdf_file: Annotated[UploadFile, File(description="A scanned PDF.")],
    service: Annotated[IngestionService, Depends(get_ingestion_service)],
    settings: Annotated[Settings, Depends(get_settings)],
    limiter: Annotated[DocumentWorkLimiter, Depends(get_document_work_limiter)],
) -> IngestResponse:
    """OCR, chunk, embed and store a PDF so questions can be asked about it.

    A plain ``def``: OCR and embeddings are CPU-bound, so FastAPI runs this in
    its thread pool. The work holds a processing slot, so a busy service
    answers 503 (``ServiceBusyError``).
    """
    pdf_bytes = read_upload(pdf_file, settings.max_upload_size_bytes)
    file_name = display_file_name(pdf_file.filename)
    with limiter.slot():
        chunks_stored = service.ingest(pdf_bytes, file_name=file_name)
    status = INGEST_SUCCESS_STATUS if chunks_stored > 0 else INGEST_NO_TEXT_STATUS
    return IngestResponse(status=status, chunks_stored=chunks_stored)


def display_file_name(uploaded_name: str | None) -> str:
    """The uploaded file's name, cleaned for answer sources and the prompt.

    The name comes from the client, so: drop any directory (clients may send
    a full path, with ``/`` or ``\\``; ``PureWindowsPath`` understands both),
    remove control characters such as newlines, trim whitespace, and cut it
    to ``MAX_FILE_NAME_CHARS``.
    """
    if not uploaded_name:
        return DEFAULT_FILE_NAME
    base_name = PureWindowsPath(uploaded_name).name
    # Unicode categories starting with "C" are control and format characters.
    printable = "".join(
        character for character in base_name if not unicodedata.category(character).startswith("C")
    )
    cleaned = printable.strip()[:MAX_FILE_NAME_CHARS]
    return cleaned or DEFAULT_FILE_NAME


@router.post("/ask", response_model=RAGResponse)
def ask(
    request: RAGRequest,
    service: Annotated[QuestionAnsweringService, Depends(get_question_answering_service)],
) -> RAGResponse:
    """Answer a question from the ingested documents, citing where the answer came from.

    A plain ``def``: embedding and the LLM call block, so FastAPI runs this in
    its thread pool.

    Raises:
        RequestValidationError: (answered as 422) if the question is blank.
    """
    question = request.question.strip()
    # The contract requires at least one character, so "   " would pass.
    if not question:
        raise RequestValidationError(
            [
                {
                    "type": "value_error",
                    "loc": ("body", "question"),
                    "msg": "The question must not be blank",
                    "input": request.question,
                }
            ]
        )

    answer = service.answer(question)
    return RAGResponse(answer=answer.text, sources=list(answer.sources))
