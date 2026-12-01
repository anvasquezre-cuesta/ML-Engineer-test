"""FastAPI dependencies that hand routers the objects built at startup.

Routers declare what they need with ``Depends(...)``; these functions take it
from the container stored in ``app.state`` by the lifespan. Tests replace any
of them with ``app.dependency_overrides[get_x] = ...``.
"""

from typing import Annotated

from fastapi import Depends, Request

from app.config import Settings
from app.container import Container
from app.services.extraction import ExtractionService
from app.services.ingestion import IngestionService
from app.services.question_answering import QuestionAnsweringService
from app.services.work_limiter import DocumentWorkLimiter


def get_container(request: Request) -> Container:
    """The container built once when the application started."""
    return request.app.state.container


def get_settings(container: Annotated[Container, Depends(get_container)]) -> Settings:
    """The validated service configuration."""
    return container.settings


def get_extraction_service(
    container: Annotated[Container, Depends(get_container)],
) -> ExtractionService:
    """The extraction use case (OCR, names with boxes, fuzzy matching)."""
    return container.extraction


def get_ingestion_service(
    container: Annotated[Container, Depends(get_container)],
) -> IngestionService:
    """The ingestion use case (OCR, chunks, embeddings, vector store)."""
    return container.ingestion


def get_question_answering_service(
    container: Annotated[Container, Depends(get_container)],
) -> QuestionAnsweringService:
    """The question answering use case (retrieval and LLM)."""
    return container.question_answering


def get_document_work_limiter(
    container: Annotated[Container, Depends(get_container)],
) -> DocumentWorkLimiter:
    """The cap on documents processed at once, shared by every request."""
    return container.document_work_limiter
