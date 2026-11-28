"""Translation of exceptions into HTTP responses.

This is the only module that knows which HTTP status code each domain
exception becomes. Every error response has the same shape as FastAPI's own
errors: ``{"detail": "<message>"}``.

Unexpected exceptions become a generic 500 response that carries the request
id, so a user can report it and an operator can find the traceback in the
logs. The exception's own message is never sent: it could reveal internals.
"""

import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from app.domain.errors import (
    DocumentIntelligenceError,
    DocumentTooLargeError,
    InvalidDocumentError,
    LlmUnavailableError,
    OcrFailedError,
    VectorStoreError,
)
from app.logging_config import REQUEST_ID_HEADER

logger = logging.getLogger(__name__)

STATUS_CODE_BY_ERROR: dict[type[DocumentIntelligenceError], int] = {
    InvalidDocumentError: status.HTTP_400_BAD_REQUEST,
    DocumentTooLargeError: status.HTTP_413_CONTENT_TOO_LARGE,
    # Our failure, not the client's, and not transient (a retry fails the same way).
    OcrFailedError: status.HTTP_500_INTERNAL_SERVER_ERROR,
    VectorStoreError: status.HTTP_503_SERVICE_UNAVAILABLE,
    LlmUnavailableError: status.HTTP_503_SERVICE_UNAVAILABLE,
}

UNEXPECTED_ERROR_MESSAGE = "Internal server error"


def status_code_for(error: DocumentIntelligenceError) -> int:
    """Return the HTTP status code for a domain exception.

    A domain exception with no entry in ``STATUS_CODE_BY_ERROR`` is a
    programming mistake, so it is treated as a server error (500).
    """
    for error_type, status_code in STATUS_CODE_BY_ERROR.items():
        if isinstance(error, error_type):
            return status_code
    return status.HTTP_500_INTERNAL_SERVER_ERROR


async def handle_domain_error(request: Request, error: DocumentIntelligenceError) -> JSONResponse:
    """Turn a domain exception into a response with its status code and message."""
    status_code = status_code_for(error)
    log_fields = {"error_type": type(error).__name__, "status_code": status_code}
    if status_code >= status.HTTP_500_INTERNAL_SERVER_ERROR:
        # A server-side failure needs its cause (the chained exception) in the logs.
        logger.error("request could not be completed", extra=log_fields, exc_info=error)
    else:
        logger.warning("request rejected", extra=log_fields)
    return JSONResponse(status_code=status_code, content={"detail": str(error)})


async def handle_unexpected_error(request: Request, error: Exception) -> JSONResponse:
    """Turn any other exception into a generic 500 response with the request id.

    The traceback was already logged by the request middleware, so this
    handler only builds the response.
    """
    request_id = getattr(request.state, "request_id", None)
    headers = {REQUEST_ID_HEADER: request_id} if request_id else None
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": UNEXPECTED_ERROR_MESSAGE, "request_id": request_id},
        headers=headers,
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Install the handlers for domain and unexpected exceptions on ``app``."""
    app.add_exception_handler(DocumentIntelligenceError, handle_domain_error)
    # Starlette runs the handler for ``Exception`` in its outermost
    # middleware, after the request middleware has already finished.
    app.add_exception_handler(Exception, handle_unexpected_error)
