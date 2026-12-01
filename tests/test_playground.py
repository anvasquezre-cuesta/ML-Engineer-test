"""Tests for the test playground's server (``tools/playground/server.py``).

A small fake service runs on a free port, so forwarding is tested over real
HTTP without the real service or its models.
"""

import http.client
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from app.config import Settings
from tools.playground import server as playground_server
from tools.playground.server import (
    PlaygroundServer,
    answer_baselines,
    create_server,
    is_valid_target_url,
    playground_data,
    send_body,
    synthetic_data,
)

LABELLED_OCCURRENCES = 55
BENCHMARK_QUESTIONS = 24


class FakeServiceHandler(BaseHTTPRequestHandler):
    """Answers like the service would: health, a busy extract, an early 413."""

    received_bodies: list[bytes] = []

    def log_message(self, format: str, *args: object) -> None:
        pass  # Keep test output clean; nothing to record.

    def do_GET(self) -> None:
        self.answer(
            200, b'{"status": "ok"}', {"X-Request-ID": self.headers.get("X-Request-ID", "new-id")}
        )

    def do_POST(self) -> None:
        if self.path == "/api/too-large":
            # Like the service's size limit: answer from the headers, body unread.
            self.answer(413, b'{"detail": "too large"}', {"Connection": "close"})
            return
        body = self.rfile.read(int(self.headers["Content-Length"]))
        FakeServiceHandler.received_bodies.append(body)
        self.answer(503, b'{"detail": "busy"}', {"Retry-After": "10"})

    def answer(self, status: int, body: bytes, headers: dict[str, str]) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        for name, value in headers.items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


# serve_forever checks for shutdown every 0.5 s by default; a short interval
# keeps each test's teardown fast.
SHUTDOWN_POLL_SECONDS = 0.01


def serve_in_background(server: ThreadingHTTPServer) -> threading.Thread:
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": SHUTDOWN_POLL_SECONDS}, daemon=True
    )
    thread.start()
    return thread


@pytest.fixture
def fake_service_url() -> Iterator[str]:
    service = ThreadingHTTPServer(("127.0.0.1", 0), FakeServiceHandler)
    serve_in_background(service)
    FakeServiceHandler.received_bodies = []
    yield f"http://127.0.0.1:{service.server_address[1]}"
    service.shutdown()
    service.server_close()


@pytest.fixture
def playground(fake_service_url: str) -> Iterator[PlaygroundServer]:
    server = create_server("127.0.0.1", 0, fake_service_url)
    serve_in_background(server)
    yield server
    server.shutdown()
    server.server_close()


def request(
    server: PlaygroundServer,
    method: str,
    path: str,
    body: bytes = b"",
    headers: dict[str, str] | None = None,
) -> http.client.HTTPResponse:
    connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
    connection.request(method, path, body=body, headers=headers or {})
    return connection.getresponse()


# --- Data and static files ---


def test_data_comes_from_the_repo_sources() -> None:
    data = playground_data()

    occurrences = sum(sum(label["names"].values()) for label in data["labels"])
    assert occurrences == LABELLED_OCCURRENCES
    assert len(data["questions"]) == BENCHMARK_QUESTIONS
    assert all(
        {"file", "first_name", "last_name", "why"} <= case.keys() for case in data["fuzzy_cases"]
    )


def test_expectations_cover_every_sample_file() -> None:
    data = playground_data()
    sample_files = {label["file"] for label in data["labels"]}

    assert set(data["expectations"]["expected_chunks_by_file"]) == sample_files
    assert set(data["expectations"]["preset_names_by_file"]) <= sample_files


def test_limits_come_from_the_service_defaults() -> None:
    limits = playground_data()["service_limits"]
    defaults = Settings(_env_file=None)

    assert limits["upload_bytes"] == defaults.max_upload_size_bytes
    assert limits["requested_names"] == defaults.max_requested_names
    assert limits["question_chars"] == 2000  # RAGRequest.question in the fixed contract


def test_answer_baseline_is_the_lower_of_each_models_two_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run(model: str, answerable_correct: int) -> dict[str, object]:
        return {
            "model": model,
            "answerable_correct": answerable_correct,
            "answerable_count": 18,
            "unanswerable_correct": 6,
            "unanswerable_count": 6,
        }

    results_path = tmp_path / "answers.json"
    runs = [run("small", 17), run("small", 18), run("large", 18), run("large", 18)]
    results_path.write_text(json.dumps({"results": {"models": runs}}))
    monkeypatch.setattr(playground_server, "ANSWER_RESULTS_PATH", results_path)

    assert answer_baselines() == [
        {"model": "small", "correct": 23, "total": 24},
        {"model": "large", "correct": 24, "total": 24},
    ]


def test_page_and_sample_pdfs_are_served(playground: PlaygroundServer) -> None:
    page = request(playground, "GET", "/")
    sample = request(playground, "GET", "/samples/company_memo.pdf")

    assert page.status == 200
    assert b"Test Playground" in page.read()
    assert sample.status == 200
    assert sample.read().startswith(b"%PDF-")


@pytest.mark.parametrize(
    "path", ["/samples/../pyproject.toml", "/samples/missing.pdf", "/samples/%2e%2e/uv.lock"]
)
def test_only_the_sample_pdfs_can_be_downloaded(playground: PlaygroundServer, path: str) -> None:
    assert request(playground, "GET", path).status == 404


@pytest.fixture
def synthetic_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the server's synthetic paths at an empty temporary folder."""
    monkeypatch.setattr(playground_server, "SYNTHETIC_DIR", tmp_path)
    monkeypatch.setattr(playground_server, "SYNTHETIC_LABELS_PATH", tmp_path / "labels.json")
    monkeypatch.setattr(playground_server, "SYNTHETIC_RESULTS_PATH", tmp_path / "results.json")
    return tmp_path


def test_synthetic_data_is_none_until_generated(synthetic_folder: Path) -> None:
    assert synthetic_data() == {"labels": None, "results": None}


def test_synthetic_labels_results_and_pdfs_are_served(
    playground: PlaygroundServer, synthetic_folder: Path
) -> None:
    (synthetic_folder / "labels.json").write_text('{"documents": []}', encoding="utf-8")
    (synthetic_folder / "results.json").write_text('{"results": {}}', encoding="utf-8")
    (synthetic_folder / "synthetic_000_memo_clean.pdf").write_bytes(b"%PDF-1.7 test")

    data = json.loads(request(playground, "GET", "/synthetic").read())
    pdf = request(playground, "GET", "/synthetic/synthetic_000_memo_clean.pdf")

    assert data == {"labels": {"documents": []}, "results": {"results": {}}}
    assert pdf.status == 200
    assert pdf.read() == b"%PDF-1.7 test"


@pytest.mark.parametrize(
    "path", ["/synthetic/labels.json", "/synthetic/../../uv.lock", "/synthetic/missing.pdf"]
)
def test_only_generated_synthetic_pdfs_can_be_downloaded(
    playground: PlaygroundServer, synthetic_folder: Path, path: str
) -> None:
    (synthetic_folder / "labels.json").write_text("{}", encoding="utf-8")

    assert request(playground, "GET", path).status == 404


# --- Forwarding ---


def test_status_body_and_headers_are_forwarded(playground: PlaygroundServer) -> None:
    response = request(playground, "POST", "/api/extract", body=b"pdf bytes")

    assert response.status == 503
    assert response.getheader("Retry-After") == "10"
    assert json.loads(response.read()) == {"detail": "busy"}
    assert FakeServiceHandler.received_bodies == [b"pdf bytes"]


def test_request_id_reaches_the_service_and_comes_back(playground: PlaygroundServer) -> None:
    response = request(playground, "GET", "/health", headers={"X-Request-ID": "check-1"})

    assert response.status == 200
    assert response.getheader("X-Request-ID") == "check-1"


def test_answer_sent_before_the_body_is_read_is_forwarded(playground: PlaygroundServer) -> None:
    response = request(playground, "POST", "/api/too-large", body=b"x" * 3_000_000)

    assert response.status == 413


def test_unreachable_service_is_a_502_naming_it() -> None:
    server = create_server("127.0.0.1", 0, "http://127.0.0.1:1")
    serve_in_background(server)
    try:
        response = request(server, "GET", "/health")
        assert response.status == 502
        assert "http://127.0.0.1:1" in json.loads(response.read())["detail"]
    finally:
        server.shutdown()
        server.server_close()


def test_send_body_reports_an_early_close() -> None:
    class ClosedConnection:
        def send(self, data: bytes) -> None:
            raise BrokenPipeError

    assert send_body(ClosedConnection(), b"body") is False  # type: ignore[arg-type]


# --- Target setting ---


def test_target_can_be_changed(playground: PlaygroundServer) -> None:
    body = json.dumps({"target": "http://localhost:8001"}).encode()
    response = request(playground, "POST", "/config", body=body)

    assert response.status == 200
    assert playground.target_url == "http://localhost:8001"


@pytest.mark.parametrize(
    "url", ["https://localhost:8000", "localhost:8000", "http://", "http://host/api", "ftp://x"]
)
def test_invalid_targets_are_rejected(url: str) -> None:
    assert not is_valid_target_url(url)
    with pytest.raises(ValueError, match="http://host:port"):
        create_server("127.0.0.1", 0, url)
