"""``POST /api/extract`` over HTTP with the real Tesseract and NER model."""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.sample_name_labels import SAMPLE_NAME_LABELS

pytestmark = pytest.mark.e2e

SAMPLE_PDFS_DIR = Path(__file__).parent.parent / "sample_pdfs"


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    """A client for the application built as in production.

    Only the vector store moves to a temporary folder, so the test never
    depends on, or writes to, the working directory's data.
    """
    settings = Settings(_env_file=None, vector_store_path=tmp_path_factory.mktemp("chroma"))
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def test_extract_returns_located_names_and_matches(client: TestClient) -> None:
    names = [
        {"first_name": "Margaret", "last_name": "Thomson"},  # one letter missing
        {"first_name": "ROBERT", "last_name": "CHEN"},
        {"first_name": "Someone", "last_name": "Else"},
    ]
    pdf_bytes = (SAMPLE_PDFS_DIR / "company_memo.pdf").read_bytes()

    response = client.post(
        "/api/extract",
        files={"pdf_file": ("company_memo.pdf", pdf_bytes, "application/pdf")},
        data={"names": json.dumps(names)},
    )

    assert response.status_code == 200
    body = response.json()

    found_names = sorted(entry["name"] for entry in body["extracted_names"])
    expected_names = sorted(
        name
        for name, count in SAMPLE_NAME_LABELS[("company_memo.pdf", 0)].items()
        for _ in range(count)
    )
    assert found_names == expected_names
    for entry in body["extracted_names"]:
        box = entry["bounding_box"]
        assert box["page_number"] == 0
        assert 0 <= box["x"] and box["x"] + box["width"] <= 612
        assert 0 <= box["y"] and box["y"] + box["height"] <= 792

    matches = {(m["extracted_name"], m["matched_name"]): m["score"] for m in body["fuzzy_matches"]}
    assert set(matches) == {
        ("Margaret Thompson", "Margaret Thomson"),
        ("Robert Chen", "ROBERT CHEN"),
    }
    assert matches[("Robert Chen", "ROBERT CHEN")] == 1.0
    assert 0.9 <= matches[("Margaret Thompson", "Margaret Thomson")] < 1.0
