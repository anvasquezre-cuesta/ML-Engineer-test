"""``POST /api/ingest`` over HTTP with the real OCR, embedding model and Chroma."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

pytestmark = pytest.mark.e2e

SAMPLE_PDFS_DIR = Path(__file__).parent.parent / "sample_pdfs"
SAMPLE_FILES = ["company_memo.pdf", "meeting_minutes.pdf", "research_report.pdf"]


@pytest.fixture(scope="module")
def app(tmp_path_factory: pytest.TempPathFactory) -> FastAPI:
    """The production application, with its vector store in a temporary directory."""
    vector_store_path = tmp_path_factory.mktemp("chroma")
    return create_app(Settings(_env_file=None, vector_store_path=vector_store_path))


@pytest.fixture(scope="module")
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def chunks_stored_by_file(client: TestClient) -> dict[str, int]:
    """Ingest every sample PDF once; return how many chunks each produced."""
    stored = {}
    for file_name in SAMPLE_FILES:
        pdf_bytes = (SAMPLE_PDFS_DIR / file_name).read_bytes()
        response = client.post(
            "/api/ingest", files={"pdf_file": (file_name, pdf_bytes, "application/pdf")}
        )
        assert response.status_code == 200
        assert response.json()["status"] == "ok"
        stored[file_name] = response.json()["chunks_stored"]
    return stored


# Larger than the number of chunks in the three samples, so a search returns all.
MORE_THAN_ALL_CHUNKS = 1000


def search(app: FastAPI, question: str, top_k: int = 3) -> list[str]:
    """The texts of the ``top_k`` chunks closest to ``question``."""
    container = app.state.container
    query = container.embedder.embed_query(question)
    return [result.chunk.text for result in container.vector_store.search(query, top_k)]


def test_every_sample_is_chunked(chunks_stored_by_file: dict[str, int]) -> None:
    assert all(count > 0 for count in chunks_stored_by_file.values())


@pytest.mark.parametrize(
    ("question", "expected_text"),
    [
        ("Who was promoted to Vice President of Engineering?", "Robert Chen has been promoted"),
        ("Who was absent from the board meeting?", "Carlos Mendoza"),
        ("Who received the Young Investigator Award?", "Young Investigator"),
    ],
)
def test_question_retrieves_the_chunk_with_the_answer(
    app: FastAPI, chunks_stored_by_file: dict[str, int], question: str, expected_text: str
) -> None:
    top_chunks = search(app, question)

    assert any(expected_text in chunk.replace("\n", " ") for chunk in top_chunks)


def test_reingesting_a_document_does_not_duplicate_it(
    app: FastAPI, client: TestClient, chunks_stored_by_file: dict[str, int]
) -> None:
    pdf_bytes = (SAMPLE_PDFS_DIR / "company_memo.pdf").read_bytes()
    total_before = len(search(app, "anything", top_k=MORE_THAN_ALL_CHUNKS))

    response = client.post(
        "/api/ingest", files={"pdf_file": ("company_memo.pdf", pdf_bytes, "application/pdf")}
    )

    assert response.json()["chunks_stored"] == chunks_stored_by_file["company_memo.pdf"]
    total_after = len(search(app, "anything", top_k=MORE_THAN_ALL_CHUNKS))
    assert total_after == total_before == sum(chunks_stored_by_file.values())
