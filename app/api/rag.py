"""RAG endpoints: ``POST /api/ingest`` (and ``POST /api/ask``, stage 8).

The routers stay thin: read and validate the request, call the service,
return the contract. Domain errors become HTTP responses in
``app/api/error_handlers.py`` (bad upload 400/413, vector store down 503).
"""

from pathlib import PureWindowsPath
from typing import Annotated

from fastapi import APIRouter, Depends, File, UploadFile

from app.api.dependencies import get_ingestion_service, get_settings
from app.api.uploads import read_upload
from app.config import Settings
from app.models.schemas import IngestResponse
from app.services.ingestion import IngestionService

router = APIRouter()

INGEST_SUCCESS_STATUS = "ok"

# Used in answer sources when the client sends no file name.
DEFAULT_FILE_NAME = "document.pdf"


@router.post("/ingest", response_model=IngestResponse)
def ingest(
    pdf_file: Annotated[UploadFile, File(description="A scanned PDF.")],
    service: Annotated[IngestionService, Depends(get_ingestion_service)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> IngestResponse:
    """OCR, chunk, embed and store a PDF so questions can be asked about it.

    A plain ``def``: OCR and embeddings are CPU-bound, so FastAPI runs this in
    its thread pool.
    """
    pdf_bytes = read_upload(pdf_file, settings.max_upload_size_bytes)
    chunks_stored = service.ingest(pdf_bytes, file_name=display_file_name(pdf_file.filename))
    return IngestResponse(status=INGEST_SUCCESS_STATUS, chunks_stored=chunks_stored)


def display_file_name(uploaded_name: str | None) -> str:
    """The uploaded file's name without any directory, for answer sources.

    Clients may send a full path, with ``/`` or ``\\``; ``PureWindowsPath``
    understands both separators.
    """
    if not uploaded_name:
        return DEFAULT_FILE_NAME
    return PureWindowsPath(uploaded_name).name or DEFAULT_FILE_NAME
