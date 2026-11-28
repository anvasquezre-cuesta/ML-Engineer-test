"""Tests for the translation of exceptions into HTTP responses."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.error_handlers import UNEXPECTED_ERROR_MESSAGE, status_code_for
from app.domain.errors import (
    DocumentIntelligenceError,
    DocumentTooLargeError,
    InvalidDocumentError,
    LlmUnavailableError,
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
        (VectorStoreError("The vector store is not reachable"), 503),
        (LlmUnavailableError("The LLM did not answer"), 503),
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
