"""Tests for the Chroma adapter against a real, temporary Chroma database."""

from pathlib import Path

import pytest

from app.adapters.chroma_store import ChromaVectorStore
from app.domain.errors import VectorStoreError
from app.domain.models import DocumentChunk


def make_chunk(document_id: str, page_number: int, chunk_index: int, text: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=f"{document_id}:{page_number}:{chunk_index}",
        document_id=document_id,
        file_name=f"{document_id}.pdf",
        page_number=page_number,
        chunk_index=chunk_index,
        text=text,
    )


@pytest.fixture
def store(tmp_path: Path) -> ChromaVectorStore:
    return ChromaVectorStore(path=tmp_path / "chroma", collection_name="test-chunks")


def test_search_returns_the_closest_chunks_with_their_metadata(store: ChromaVectorStore) -> None:
    chunks = [make_chunk("doc-a", 0, 0, "about cats"), make_chunk("doc-a", 1, 0, "about tax")]
    store.replace_document("doc-a", chunks, embeddings=[[1.0, 0.0], [0.0, 1.0]])

    results = store.search([0.9, 0.1], top_k=2)

    assert [result.chunk for result in results] == chunks
    assert results[0].similarity > results[1].similarity
    assert results[0].similarity == pytest.approx(0.994, abs=0.001)


def test_documents_do_not_overwrite_each_other(store: ChromaVectorStore) -> None:
    store.replace_document("doc-a", [make_chunk("doc-a", 0, 0, "a")], [[1.0, 0.0]])
    store.replace_document("doc-b", [make_chunk("doc-b", 0, 0, "b")], [[0.0, 1.0]])

    found = {result.chunk.document_id for result in store.search([1.0, 1.0], top_k=10)}

    assert found == {"doc-a", "doc-b"}


def test_replacing_a_document_removes_its_old_chunks_only(store: ChromaVectorStore) -> None:
    old_chunks = [make_chunk("doc-a", 0, index, f"old {index}") for index in range(3)]
    store.replace_document("doc-a", old_chunks, [[1.0, 0.0]] * 3)
    store.replace_document("doc-b", [make_chunk("doc-b", 0, 0, "b")], [[0.0, 1.0]])

    store.replace_document("doc-a", [make_chunk("doc-a", 0, 0, "new")], [[1.0, 0.0]])

    texts = sorted(result.chunk.text for result in store.search([1.0, 1.0], top_k=10))
    assert texts == ["b", "new"]


def test_search_on_an_empty_store_returns_nothing(store: ChromaVectorStore) -> None:
    assert store.search([1.0, 0.0], top_k=5) == []


def test_data_persists_across_instances(tmp_path: Path) -> None:
    path = tmp_path / "chroma"
    ChromaVectorStore(path, "test-chunks").replace_document(
        "doc-a", [make_chunk("doc-a", 0, 0, "kept")], [[1.0, 0.0]]
    )

    reopened = ChromaVectorStore(path, "test-chunks")

    assert [result.chunk.text for result in reopened.search([1.0, 0.0], top_k=1)] == ["kept"]


def test_store_failure_becomes_vector_store_error(store: ChromaVectorStore) -> None:
    store.replace_document("doc-a", [make_chunk("doc-a", 0, 0, "a")], [[1.0, 0.0]])

    # A query vector with the wrong number of dimensions makes Chroma fail.
    with pytest.raises(VectorStoreError, match="could not be searched"):
        store.search([1.0, 0.0, 0.0], top_k=1)


def test_unusable_path_becomes_vector_store_error(tmp_path: Path) -> None:
    a_file = tmp_path / "not-a-directory"
    a_file.write_text("occupied")

    with pytest.raises(VectorStoreError, match="could not be opened"):
        ChromaVectorStore(path=a_file, collection_name="test-chunks")
