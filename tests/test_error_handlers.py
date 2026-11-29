"""Tests for the translation of exceptions into HTTP responses."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.error_handlers import (
    RETRY_AFTER_HEADER,
    UNEXPECTED_ERROR_MESSAGE,
    status_code_for,
)
from app.domain.errors import (
    DocumentIntelligenceError,
    DocumentTooLargeError,
    InvalidDocumentError,
    LlmUnavailableError,
    OcrFailedError,
    ServiceBusyError,
    VectorStoreError,
)
from app.logging_config import REQUEST_ID_HEADER


def add_route_raising(app: FastAPI, error: Exception) -> None:
    """Add ``GET /raise`` to ``app``; it raises ``error``."""

    @app.get("/raise")
    def raise_error() -> None:
        raise error


@pytest.mark.parametrize(
    ("error", "expected_status_code"),
    [
        (InvalidDocumentError("The file is not a PDF"), 400),
        (DocumentTooLargeError("The file is over the 20 MB limit"), 413),
        (OcrFailedError("OCR failed on page 1"), 500),
        (VectorStoreError("The vector store is not reachable"), 503),
        (LlmUnavailableError("The LLM did not answer"), 503),
        (ServiceBusyError("The service is busy", retry_after_seconds=10), 503),
    ],
)
def test_domain_error_becomes_its_status_code_with_its_message(
    app: FastAPI, error: DocumentIntelligenceError, expected_status_code: int
) -> None:
    add_route_raising(app, error)

    with TestClient(app) as client:
        response = client.get("/raise")

    assert response.status_code == expected_status_code
    assert response.json() == {"detail": str(error)}
    assert REQUEST_ID_HEADER in response.headers


def test_unmapped_domain_error_is_a_server_error() -> None:
    assert status_code_for(DocumentIntelligenceError("no mapping")) == 500


def test_unexpected_error_returns_generic_500_with_the_request_id(app: FastAPI) -> None:
    add_route_raising(app, RuntimeError("database password is hunter2"))

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/raise")

    assert response.status_code == 500
    body = response.json()
    assert body["detail"] == UNEXPECTED_ERROR_MESSAGE
    assert body["request_id"] == response.headers[REQUEST_ID_HEADER]
    # The exception's message may hold internals and must never reach the client.
    assert "hunter2" not in response.text


def test_unexpected_error_is_logged_with_its_traceback(
    app: FastAPI, caplog: pytest.LogCaptureFixture
) -> None:
    add_route_raising(app, RuntimeError("boom"))

    with TestClient(app, raise_server_exceptions=False) as client:
        client.get("/raise")

    failed = [record for record in caplog.records if record.message == "request failed"]
    assert len(failed) == 1
    assert failed[0].exc_info is not None
    assert failed[0].path == "/raise"


def test_server_side_domain_error_is_logged_as_error_with_its_cause(
    app: FastAPI, caplog: pytest.LogCaptureFixture
) -> None:
    add_route_raising(app, OcrFailedError("OCR failed on page 1"))

    with TestClient(app) as client:
        client.get("/raise")

    [record] = [record for record in caplog.records if record.name == "app.api.error_handlers"]
    assert record.levelname == "ERROR"
    assert record.exc_info is not None


def test_client_side_domain_error_is_logged_as_warning(
    app: FastAPI, caplog: pytest.LogCaptureFixture
) -> None:
    add_route_raising(app, InvalidDocumentError("The file is not a PDF"))

    with TestClient(app) as client:
        client.get("/raise")

    [record] = [record for record in caplog.records if record.name == "app.api.error_handlers"]
    assert record.levelname == "WARNING"


def test_busy_service_tells_the_client_when_to_retry(
    app: FastAPI, caplog: pytest.LogCaptureFixture
) -> None:
    add_route_raising(app, ServiceBusyError("The service is busy", retry_after_seconds=12))

    with TestClient(app) as client:
        response = client.get("/raise")

    assert response.status_code == 503
    assert response.headers[RETRY_AFTER_HEADER] == "12"
    # Expected under load, so a warning without a traceback, not an error.
    [record] = [record for record in caplog.records if record.name == "app.api.error_handlers"]
    assert record.levelname == "WARNING"
    assert record.exc_info is None
