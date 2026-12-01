"""Local test playground: serves one page and forwards its calls to the service.

The page (``static/index.html``) runs every endpoint against validated
expectations: the 55 hand-labelled names, measured fuzzy cases, the 24
benchmark questions and the error contract. This server

- serves the page, the sample PDFs and the expected data, read from their
  sources in the repo (``tests/sample_name_labels.py``,
  ``eval/data/questions.json``, ``eval/results/answers.json``, the
  ``Settings`` defaults), so there is one copy of each; the few values with
  no other source are in ``expectations.json`` next to this file;
- serves the synthetic benchmark: its saved results
  (``eval/results/synthetic.json``), labels and generated PDFs
  (``eval/synthetic/out/``), when they exist;
- forwards ``/api/*`` and ``/health`` to the service under test (local
  uvicorn or Docker), so the page calls its own origin and the service needs
  no CORS setting or extra route.

It is a developer tool: it is not imported by the service and not copied
into the Docker image. Only the standard library is used.
"""

import argparse
import http.client
import json
import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from app.config import Settings
from app.models.schemas import RAGRequest
from tests.sample_name_labels import SAMPLE_NAME_LABELS

logger = logging.getLogger(__name__)

PLAYGROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = PLAYGROUND_DIR.parents[1]
PAGE_PATH = PLAYGROUND_DIR / "static" / "index.html"
FUZZY_CASES_PATH = PLAYGROUND_DIR / "fuzzy_cases.json"
EXPECTATIONS_PATH = PLAYGROUND_DIR / "expectations.json"
QUESTIONS_PATH = REPO_ROOT / "eval" / "data" / "questions.json"
ANSWER_RESULTS_PATH = REPO_ROOT / "eval" / "results" / "answers.json"
SAMPLE_PDF_DIR = REPO_ROOT / "sample_pdfs"
SYNTHETIC_DIR = REPO_ROOT / "eval" / "synthetic" / "out"
SYNTHETIC_LABELS_PATH = SYNTHETIC_DIR / "labels.json"
SYNTHETIC_RESULTS_PATH = REPO_ROOT / "eval" / "results" / "synthetic.json"
SYNTHETIC_PDF_PATTERN = "synthetic_*.pdf"

DEFAULT_TARGET_URL = "http://localhost:8000"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
# Long enough for /api/ask on a cold local LLM: the service itself may wait
# up to its LLM timeout times (1 + retries) before answering.
FORWARD_TIMEOUT_SECONDS = 240.0
UPLOAD_CHUNK_BYTES = 1024 * 1024

FORWARDED_PATH_PREFIX = "/api/"
FORWARDED_EXACT_PATHS = frozenset({"/health"})
FORWARDED_REQUEST_HEADERS = ("Content-Type", "X-Request-ID")
# What the page shows or checks: the body type, back-pressure and the request id.
FORWARDED_RESPONSE_HEADERS = ("Content-Type", "Retry-After", "X-Request-ID")


@dataclass(frozen=True)
class ServiceResponse:
    """What the service answered, copied back to the page."""

    status: int
    headers: dict[str, str]
    body: bytes


def answer_baselines() -> list[dict[str, object]]:
    """Each benchmarked model's correct answers, from the saved benchmark run.

    A model is run with and without the enforced reply schema; its baseline
    is the lower of the two, so the page never expects more than was measured.

    Returns:
        One entry per model (``model``, ``correct``, ``total``), in the order
        of ``eval/results/answers.json``.
    """
    results = json.loads(ANSWER_RESULTS_PATH.read_text(encoding="utf-8"))["results"]
    baselines: dict[str, dict[str, object]] = {}
    for run in results["models"]:
        correct = run["answerable_correct"] + run["unanswerable_correct"]
        total = run["answerable_count"] + run["unanswerable_count"]
        previous = baselines.get(run["model"])
        if previous is None or correct < previous["correct"]:
            baselines[run["model"]] = {"model": run["model"], "correct": correct, "total": total}
    return list(baselines.values())


def playground_data() -> dict[str, object]:
    """The expected results the page checks against, read from their sources.

    Returns:
        ``labels``: one entry per labelled page (file, page, name counts);
        ``questions``: the benchmark questions; ``fuzzy_cases``: requested
        names with the match and score measured on the service;
        ``answer_baselines``: each benchmarked model's correct answers;
        ``service_limits``: the input limits the error checks probe;
        ``expectations``: the remaining checked values
        (``tools/playground/expectations.json``).
    """
    labels = [
        {"file": file_name, "page": page_number, "names": name_counts}
        for (file_name, page_number), name_counts in SAMPLE_NAME_LABELS.items()
    ]
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))["questions"]
    fuzzy_cases = json.loads(FUZZY_CASES_PATH.read_text(encoding="utf-8"))
    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    return {
        "labels": labels,
        "questions": questions,
        "fuzzy_cases": fuzzy_cases,
        "answer_baselines": answer_baselines(),
        "service_limits": service_limits(),
        "expectations": expectations,
    }


def service_limits() -> dict[str, int]:
    """The input limits the error checks probe, from their sources in ``app/``.

    These are the defaults: a service started with other ``DOCINT_*`` limits
    fails the matching check, and the check's result shows the real answer.
    """
    defaults = Settings(_env_file=None)
    question_schema = RAGRequest.model_json_schema()["properties"]["question"]
    return {
        "upload_bytes": defaults.max_upload_size_bytes,
        "requested_names": defaults.max_requested_names,
        "question_chars": question_schema["maxLength"],
    }


def read_json_if_present(path: Path) -> object | None:
    """The parsed JSON file at ``path``, or ``None`` if it does not exist yet."""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def synthetic_data() -> dict[str, object | None]:
    """The synthetic benchmark for the page: ``labels`` and saved ``results``.

    Either is ``None`` until ``eval.synthetic.generate`` / ``eval.run_synthetic``
    have been run; the page then shows the commands instead.
    """
    return {
        "labels": read_json_if_present(SYNTHETIC_LABELS_PATH),
        "results": read_json_if_present(SYNTHETIC_RESULTS_PATH),
    }


def synthetic_pdf_path(file_name: str) -> Path | None:
    """The generated synthetic PDF called ``file_name``, or ``None``.

    Same rule as ``sample_pdf_path``: exact names from a folder listing only.
    """
    available = {path.name: path for path in SYNTHETIC_DIR.glob(SYNTHETIC_PDF_PATTERN)}
    return available.get(file_name)


def sample_pdf_path(file_name: str) -> Path | None:
    """The sample PDF called ``file_name``, or ``None`` if there is none.

    Only the PDFs directly inside ``sample_pdfs/`` are served, matched by
    exact name, so a path such as ``../pyproject.toml`` never resolves.
    """
    available = {path.name: path for path in SAMPLE_PDF_DIR.glob("*.pdf")}
    return available.get(file_name)


def is_valid_target_url(url: str) -> bool:
    """Whether ``url`` is an ``http://host[:port]`` base URL the server can forward to."""
    parts = urlsplit(url)
    return parts.scheme == "http" and bool(parts.hostname) and parts.path in ("", "/")


def send_body(connection: http.client.HTTPConnection, body: bytes) -> bool:
    """Send a request body in chunks.

    Returns:
        ``True`` if the whole body was sent; ``False`` if the service closed
        the connection first. The service rejects an oversized upload (413)
        from its ``Content-Length`` header, before reading the body, so an
        early close is expected there and its answer can still be read.
    """
    try:
        for start in range(0, len(body), UPLOAD_CHUNK_BYTES):
            connection.send(body[start : start + UPLOAD_CHUNK_BYTES])
    except (BrokenPipeError, ConnectionResetError):
        logger.debug("service closed the connection before the whole body was sent")
        return False
    return True


def forward_request(
    target_url: str, method: str, path: str, headers: dict[str, str], body: bytes
) -> ServiceResponse:
    """Send one request to the service and return its answer.

    Args:
        target_url: the service's base URL, for example ``http://localhost:8000``.
        method: the HTTP method.
        path: the path and query string, sent unchanged.
        headers: request headers to pass on.
        body: the request body (may be empty).

    Returns:
        The service's status, the headers in ``FORWARDED_RESPONSE_HEADERS``
        that it sent, and its body.

    Raises:
        OSError: if the service cannot be reached or does not answer in time.
    """
    target = urlsplit(target_url)
    connection = http.client.HTTPConnection(
        target.hostname, target.port, timeout=FORWARD_TIMEOUT_SECONDS
    )
    try:
        connection.putrequest(method, path)
        for name, value in {**headers, "Content-Length": str(len(body))}.items():
            connection.putheader(name, value)
        connection.endheaders()
        send_body(connection, body)
        response = connection.getresponse()
        response_body = response.read()
    finally:
        connection.close()

    response_headers: dict[str, str] = {}
    for name in FORWARDED_RESPONSE_HEADERS:
        value = response.getheader(name)
        if value is not None:
            response_headers[name] = value
    return ServiceResponse(status=response.status, headers=response_headers, body=response_body)


class PlaygroundServer(ThreadingHTTPServer):
    """An HTTP server that remembers which service it forwards to.

    Threaded, so a burst of requests from the page reaches the service at
    the same time, as the back-pressure check needs.
    """

    daemon_threads = True

    def __init__(self, address: tuple[str, int], target_url: str) -> None:
        super().__init__(address, PlaygroundRequestHandler)
        self._target_lock = threading.Lock()
        self._target_url = target_url.rstrip("/")

    @property
    def target_url(self) -> str:
        """The service under test."""
        with self._target_lock:
            return self._target_url

    def set_target_url(self, url: str) -> None:
        """Forward later requests to ``url``."""
        with self._target_lock:
            self._target_url = url.rstrip("/")


class PlaygroundRequestHandler(BaseHTTPRequestHandler):
    """Routes: the page, its data, sample PDFs, the target setting, and forwarding."""

    server: PlaygroundServer

    # The parameter name ``format`` is the standard library's; it must match to override.
    def log_message(self, format: str, *args: object) -> None:
        """Send the access log to ``logging`` at debug level instead of stderr."""
        logger.debug(format, *args)

    def do_GET(self) -> None:
        """Serve the page, the data and the samples, or forward to the service.

        ``do_GET`` / ``do_POST`` are the names ``BaseHTTPRequestHandler`` calls.
        """
        path = urlsplit(self.path).path
        if path == "/":
            self.send_bytes(HTTPStatus.OK, PAGE_PATH.read_bytes(), "text/html; charset=utf-8")
        elif path == "/data":
            self.send_json(HTTPStatus.OK, playground_data())
        elif path.startswith("/samples/"):
            self.send_sample(path.removeprefix("/samples/"))
        elif path == "/synthetic":
            self.send_json(HTTPStatus.OK, synthetic_data())
        elif path.startswith("/synthetic/"):
            self.send_pdf(synthetic_pdf_path(path.removeprefix("/synthetic/")), path)
        elif path == "/config":
            self.send_json(HTTPStatus.OK, {"target": self.server.target_url})
        elif self.is_forwarded(path):
            self.forward()
        else:
            self.send_json(HTTPStatus.NOT_FOUND, {"detail": f"Not found: {path}"})

    def do_POST(self) -> None:
        """Change the target service, or forward to the service."""
        path = urlsplit(self.path).path
        if path == "/config":
            self.change_target()
        elif self.is_forwarded(path):
            self.forward()
        else:
            self.send_json(HTTPStatus.NOT_FOUND, {"detail": f"Not found: {path}"})

    @staticmethod
    def is_forwarded(path: str) -> bool:
        """Whether ``path`` belongs to the service rather than to the playground."""
        return path.startswith(FORWARDED_PATH_PREFIX) or path in FORWARDED_EXACT_PATHS

    def read_body(self) -> bytes:
        """The request body, as declared by ``Content-Length``."""
        length = int(self.headers.get("Content-Length", 0))
        return self.rfile.read(length) if length > 0 else b""

    def send_sample(self, file_name: str) -> None:
        """Serve one of the sample PDFs, or 404."""
        sample_path = sample_pdf_path(file_name)
        if sample_path is None:
            self.send_json(HTTPStatus.NOT_FOUND, {"detail": f"No sample PDF named {file_name!r}"})
            return
        self.send_bytes(HTTPStatus.OK, sample_path.read_bytes(), "application/pdf")

    def send_pdf(self, pdf_path: Path | None, requested: str) -> None:
        """Serve a PDF found by one of the ``*_pdf_path`` functions, or 404."""
        if pdf_path is None:
            self.send_json(HTTPStatus.NOT_FOUND, {"detail": f"No PDF at {requested!r}"})
            return
        self.send_bytes(HTTPStatus.OK, pdf_path.read_bytes(), "application/pdf")

    def change_target(self) -> None:
        """Point the playground at another service (body: ``{"target": "http://..."}``)."""
        try:
            new_target = json.loads(self.read_body())["target"]
        except (ValueError, KeyError, TypeError):
            self.send_json(
                HTTPStatus.BAD_REQUEST, {"detail": 'Send {"target": "http://host:port"}'}
            )
            return
        if not isinstance(new_target, str) or not is_valid_target_url(new_target):
            self.send_json(
                HTTPStatus.UNPROCESSABLE_ENTITY,
                {"detail": "The target must look like http://host:port"},
            )
            return
        self.server.set_target_url(new_target)
        self.send_json(HTTPStatus.OK, {"target": self.server.target_url})

    def forward(self) -> None:
        """Pass the request to the service and copy its answer back.

        An unreachable service becomes a 502 whose message names the target,
        so the page can tell "service down" apart from the service's own errors.
        """
        headers: dict[str, str] = {}
        for name in FORWARDED_REQUEST_HEADERS:
            value = self.headers.get(name)
            if value is not None:
                headers[name] = value
        body = self.read_body()
        target_url = self.server.target_url
        try:
            response = forward_request(target_url, self.command, self.path, headers, body)
        except OSError as error:
            self.send_json(
                HTTPStatus.BAD_GATEWAY,
                {"detail": f"The service at {target_url} is not reachable: {error}"},
            )
            return
        self.send_response(response.status)
        for name, value in response.headers.items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(response.body)))
        self.end_headers()
        self.wfile.write(response.body)

    def send_json(self, status: HTTPStatus, payload: object) -> None:
        """Answer with ``payload`` as JSON."""
        self.send_bytes(status, json.dumps(payload).encode("utf-8"), "application/json")

    def send_bytes(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
        """Answer with ``body``; never cached, so an edited page shows at once."""
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def create_server(host: str, port: int, target_url: str) -> PlaygroundServer:
    """Build the playground server (port 0 picks a free port, as the tests do).

    Raises:
        ValueError: if ``target_url`` is not an ``http://host[:port]`` URL.
        OSError: if the port is already in use.
    """
    if not is_valid_target_url(target_url):
        raise ValueError(f"The target must look like http://host:port, got {target_url!r}")
    return PlaygroundServer((host, port), target_url)


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the command line and serve until interrupted."""
    parser = argparse.ArgumentParser(description="Test playground for the service.")
    parser.add_argument("--target", default=DEFAULT_TARGET_URL, help="the service's base URL")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="the playground's port")
    arguments = parser.parse_args(argv)

    server = create_server(DEFAULT_HOST, arguments.port, arguments.target)
    print(f"Playground: http://localhost:{arguments.port}  (service: {server.target_url})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        server.server_close()
