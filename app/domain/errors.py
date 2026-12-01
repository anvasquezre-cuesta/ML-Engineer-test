"""Domain exceptions raised by the services.

Services raise these exceptions and know nothing about HTTP. The mapping to
HTTP status codes lives in one place, ``app/api/error_handlers.py``.

The message of each exception is shown to the API client, so it must explain
the problem without including document text or internal details.
"""


class DocumentIntelligenceError(Exception):
    """Base class for every error the service raises on purpose."""


class InvalidDocumentError(DocumentIntelligenceError):
    """The upload is empty, not a PDF, corrupt or encrypted."""


class DocumentTooLargeError(DocumentIntelligenceError):
    """The file size, page count or page size is over the configured limit."""


class OcrFailedError(DocumentIntelligenceError):
    """The OCR engine failed or did not finish in time on a page."""


class VectorStoreError(DocumentIntelligenceError):
    """The vector store could not read or write."""


class LlmUnavailableError(DocumentIntelligenceError):
    """The LLM is not configured, or did not answer after the retries."""


class ServiceBusyError(DocumentIntelligenceError):
    """Too many documents are being processed; the client should retry later."""

    def __init__(self, message: str, retry_after_seconds: int) -> None:
        """Store the message and how long the client should wait.

        Args:
            message: explanation shown to the client.
            retry_after_seconds: sent to the client in the ``Retry-After`` header.
        """
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds
