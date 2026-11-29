"""Tests for JSON log formatting and the request-id middleware."""

import json
import logging
import sys

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.logging_config import (
    _VALID_INCOMING_REQUEST_ID,
    REQUEST_ID_HEADER,
    JsonFormatter,
    request_id_var,
)


def make_record(message: str, **extra_fields: object) -> logging.LogRecord:
    """Build a log record as ``logger.info(message, extra=extra_fields)`` would."""
    record = logging.makeLogRecord({"name": "test", "levelname": "INFO", "msg": message})
    for key, value in extra_fields.items():
        setattr(record, key, value)
    return record


def test_formatter_writes_one_json_object_with_the_standard_fields() -> None:
    line = JsonFormatter().format(make_record("hello"))

    log_entry = json.loads(line)
    assert log_entry["message"] == "hello"
    assert log_entry["level"] == "INFO"
    assert log_entry["logger"] == "test"
    assert log_entry["request_id"] is None
    assert "timestamp" in log_entry
    assert "\n" not in line


def test_formatter_adds_extra_fields_and_current_request_id() -> None:
    token = request_id_var.set("abc123")
    try:
        line = JsonFormatter().format(make_record("done", page_count=3, duration_ms=12.5))
    finally:
        request_id_var.reset(token)

    log_entry = json.loads(line)
    assert log_entry["request_id"] == "abc123"
    assert log_entry["page_count"] == 3
    assert log_entry["duration_ms"] == 12.5


def test_formatter_includes_the_traceback_of_an_exception() -> None:
    try:
        raise ValueError("boom")
    except ValueError:
        record = make_record("failed")
        record.exc_info = sys.exc_info()

    log_entry = json.loads(JsonFormatter().format(record))

    assert "ValueError: boom" in log_entry["exception"]


def test_every_response_has_a_generated_request_id(client: TestClient) -> None:
    first_response = client.get("/health")
    second_response = client.get("/health")

    first_id = first_response.headers[REQUEST_ID_HEADER]
    second_id = second_response.headers[REQUEST_ID_HEADER]
    assert len(first_id) == 32
    assert first_id != second_id


def test_well_formed_incoming_request_id_is_reused(client: TestClient) -> None:
    response = client.get("/health", headers={REQUEST_ID_HEADER: "gateway-42"})

    assert response.headers[REQUEST_ID_HEADER] == "gateway-42"


@pytest.mark.parametrize("candidate", ["gateway-42\n", "", "x" * 65, "a b"])
def test_request_id_pattern_must_match_the_whole_value(candidate: str) -> None:
    # fullmatch: with "^...$" and .match, a trailing newline would pass.
    assert _VALID_INCOMING_REQUEST_ID.fullmatch(candidate) is None


def test_malformed_incoming_request_id_is_replaced(client: TestClient) -> None:
    response = client.get("/health", headers={REQUEST_ID_HEADER: "bad id\twith spaces"})

    assert response.headers[REQUEST_ID_HEADER] != "bad id\twith spaces"


def test_request_id_is_visible_inside_a_sync_route(app: FastAPI) -> None:
    # ``def`` routes run in a worker thread; the id must follow the request there.
    @app.get("/request-id")
    def read_request_id() -> dict[str, str | None]:
        return {"request_id": request_id_var.get()}

    with TestClient(app) as test_client:
        response = test_client.get("/request-id")

    assert response.json()["request_id"] == response.headers[REQUEST_ID_HEADER]


def test_completed_request_is_logged_with_method_path_status_and_duration(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="app.logging_config"):
        client.get("/health")

    completed = [record for record in caplog.records if record.message == "request completed"]
    assert len(completed) == 1
    assert completed[0].method == "GET"
    assert completed[0].path == "/health"
    assert completed[0].status_code == 200
    assert completed[0].duration_ms >= 0
