"""API tests for ``POST /api/extract``.

Most tests replace the extraction service with a stub through
``app.dependency_overrides``, so they check only the HTTP layer: request
parsing, validation, the response contract and error codes. The rest use the
fast test container (fake OCR) to check upload validation.
"""

import io
import json
from collections.abc import Iterator, Sequence

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from app.api.dependencies import get_document_work_limiter, get_extraction_service
from app.config import Settings
from app.domain.errors import OcrFailedError
from app.domain.models import Box, CharSpan, ExtractionResult, LocatedName, NameMatch
from app.main import create_app
from app.services.work_limiter import DocumentWorkLimiter
from tests.fakes import build_fake_container
from tests.pdf_builders import make_pdf

EXTRACT_URL = "/api/extract"


class StubExtractionService:
    """Returns a fixed result (or raises) and records what it was called with."""

    def __init__(
        self, result: ExtractionResult | None = None, error: Exception | None = None
    ) -> None:
        self.calls: list[tuple[bytes, list[str]]] = []
        self._result = result or ExtractionResult(located_names=(), matches=())
        self._error = error

    def extract(self, pdf_bytes: bytes, requested_names: Sequence[str]) -> ExtractionResult:
        self.calls.append((pdf_bytes, list(requested_names)))
        if self._error is not None:
            raise self._error
        return self._result


def use_stub(app: FastAPI, stub: StubExtractionService) -> None:
    app.dependency_overrides[get_extraction_service] = lambda: stub


def post_extract(client: TestClient, pdf_bytes: bytes, names: str | None = None):
    files = {"pdf_file": ("document.pdf", pdf_bytes, "application/pdf")}
    data = {"names": names} if names is not None else {}
    return client.post(EXTRACT_URL, files=files, data=data)


def jpeg_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (10, 10), color="white").save(buffer, format="JPEG")
    return buffer.getvalue()


# --- Response contract ---


def test_result_is_returned_in_the_contract_shape(app: FastAPI, client: TestClient) -> None:
    located = LocatedName(
        name="Margaret Thompson",
        page_number=0,
        box_pt=Box(x=72.4, y=110.5, width=61.0, height=9.8),
        span=CharSpan(5, 22),
    )
    match = NameMatch("Margaret Thompson", "Margaret Thomson", 0.97)
    use_stub(app, StubExtractionService(ExtractionResult((located,), (match,))))

    response = post_extract(client, b"%PDF-stub", names="[]")

    assert response.status_code == 200
    assert response.json() == {
        "extracted_names": [
            {
                "name": "Margaret Thompson",
                "bounding_box": {
                    "page_number": 0,
                    "x": 72.4,
                    "y": 110.5,
                    "width": 61.0,
                    "height": 9.8,
                },
            }
        ],
        "fuzzy_matches": [
            {
                "extracted_name": "Margaret Thompson",
                "matched_name": "Margaret Thomson",
                "score": 0.97,
            }
        ],
    }


def test_requested_names_are_sent_as_first_and_last_name(app: FastAPI, client: TestClient) -> None:
    stub = StubExtractionService()
    use_stub(app, stub)
    names = [
        {"first_name": " María ", "last_name": "González"},
        {"first_name": "Robert", "last_name": "Chen"},
    ]

    post_extract(client, b"%PDF-stub", names=json.dumps(names))

    [(pdf_bytes, requested_names)] = stub.calls
    assert pdf_bytes == b"%PDF-stub"
    assert requested_names == ["María González", "Robert Chen"]


@pytest.mark.parametrize("names", [None, "", "   ", "[]"])
def test_names_are_optional(app: FastAPI, client: TestClient, names: str | None) -> None:
    stub = StubExtractionService()
    use_stub(app, stub)

    response = post_extract(client, b"%PDF-stub", names=names)

    assert response.status_code == 200
    assert response.json()["fuzzy_matches"] == []
    assert stub.calls[0][1] == []


# --- Request validation (422) ---


@pytest.mark.parametrize(
    "names",
    [
        "not json",
        '{"first_name": "Robert", "last_name": "Chen"}',
        '[{"first_name": "Robert"}]',
        '[{"first_name": "", "last_name": "Chen"}]',
        '[{"first_name": "Robert", "last_name": "   "}]',
    ],
    ids=["invalid-json", "not-a-list", "missing-last-name", "empty-first-name", "blank-last-name"],
)
def test_malformed_names_are_rejected_with_422(
    app: FastAPI, client: TestClient, names: str
) -> None:
    stub = StubExtractionService()
    use_stub(app, stub)

    response = post_extract(client, b"%PDF-stub", names=names)

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][:2] == ["body", "names"]
    assert stub.calls == []  # Rejected before any expensive work.


@pytest.mark.parametrize(
    ("names", "message"),
    [
        (
            '[{"first_name": "A", "last_name": "B"}, {"first_name": "C", "last_name": "D"}]',
            "at most 1",
        ),
        ('[{"first_name": "Robert", "last_name": "Chenchenchen"}]', "longer than 10"),
    ],
    ids=["too-many-names", "name-too-long"],
)
def test_names_over_the_limits_are_rejected_with_422(names: str, message: str) -> None:
    settings = Settings(_env_file=None, max_requested_names=1, max_requested_name_chars=10)
    app = create_app(settings, container_builder=build_fake_container)
    stub = StubExtractionService()
    use_stub(app, stub)

    with TestClient(app) as limited_client:
        response = post_extract(limited_client, b"%PDF-stub", names=names)

    assert response.status_code == 422
    assert message in response.json()["detail"][0]["msg"]
    assert stub.calls == []


def test_missing_pdf_file_is_rejected_with_422(client: TestClient) -> None:
    response = client.post(EXTRACT_URL, data={"names": "[]"})

    assert response.status_code == 422


# --- Upload validation, with the fast test container (fake OCR) ---


@pytest.mark.parametrize(
    ("upload", "expected_message"),
    [(b"", "empty"), (jpeg_bytes(), "not a PDF"), (b"%PDF-1.7 garbage", "not a readable PDF")],
    ids=["empty", "jpeg", "corrupt"],
)
def test_unusable_upload_is_rejected_with_400(
    client: TestClient, upload: bytes, expected_message: str
) -> None:
    response = post_extract(client, upload)

    assert response.status_code == 400
    assert expected_message in response.json()["detail"]


def test_valid_pdf_is_processed_by_the_service(client: TestClient) -> None:
    response = post_extract(client, make_pdf(["first page", "second page"]))

    assert response.status_code == 200
    assert response.json() == {"extracted_names": [], "fuzzy_matches": []}


@pytest.fixture
def small_limit_client() -> Iterator[TestClient]:
    """A client whose upload limit is 1 MB."""
    settings = Settings(_env_file=None, max_upload_size_mb=1)
    app = create_app(settings, container_builder=build_fake_container)
    with TestClient(app) as test_client:
        yield test_client


def test_file_over_the_upload_limit_is_rejected_with_413(small_limit_client: TestClient) -> None:
    one_megabyte = 1024 * 1024
    oversized_pdf = b"%PDF-" + b"0" * one_megabyte

    response = post_extract(small_limit_client, oversized_pdf)

    assert response.status_code == 413
    assert "byte limit" in response.json()["detail"]


def test_request_body_far_over_the_limit_is_rejected_before_it_is_read(
    small_limit_client: TestClient,
) -> None:
    # Over the file limit plus the multipart allowance: the middleware answers
    # from the Content-Length header alone.
    huge_pdf = b"%PDF-" + b"0" * (3 * 1024 * 1024)

    response = post_extract(small_limit_client, huge_pdf)

    assert response.status_code == 413
    assert "request body" in response.json()["detail"]
    assert "x-request-id" in response.headers


def test_body_without_content_length_is_rejected_with_411(client: TestClient) -> None:
    # A generator body makes the client use chunked transfer encoding.
    response = client.post(EXTRACT_URL, content=iter([b"%PDF-", b"chunk"]))

    assert response.status_code == 411


# --- Errors from the service ---


def test_ocr_failure_returns_500_naming_the_page(app: FastAPI) -> None:
    use_stub(app, StubExtractionService(error=OcrFailedError("OCR failed on page 2")))

    with TestClient(app) as client:
        response = post_extract(client, b"%PDF-stub")

    assert response.status_code == 500
    assert response.json() == {"detail": "OCR failed on page 2"}


# --- Back-pressure ---


def test_busy_service_refuses_with_503_and_retry_after(app: FastAPI, client: TestClient) -> None:
    stub = StubExtractionService()
    use_stub(app, stub)
    limiter = DocumentWorkLimiter(max_concurrent_documents=1, retry_after_seconds=10)
    app.dependency_overrides[get_document_work_limiter] = lambda: limiter

    with limiter.slot():  # Another document is being processed.
        busy_response = post_extract(client, b"%PDF-stub")
    free_response = post_extract(client, b"%PDF-stub")

    assert busy_response.status_code == 503
    assert busy_response.headers["Retry-After"] == "10"
    assert free_response.status_code == 200
    assert len(stub.calls) == 1  # The refused request did no work.
