"""Tests for the Chroma adapter against a real, temporary Chroma database."""

from pathlib import Path

import chromadb
import pytest
from chromadb.config import Settings as ChromaSettings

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


def open_store(
    path: Path, max_retries: int = 2, embedding_model: str = "test-embedder"
) -> ChromaVectorStore:
    """A store with no pause between retries, so tests stay fast."""
    return ChromaVectorStore(
        path=path,
        collection_name="test-chunks",
        embedding_model=embedding_model,
        max_retries=max_retries,
        retry_backoff_seconds=0.0,
    )


class FlakyCollection:
    """Wraps a Chroma collection; the named operation fails a set number of times."""

    def __init__(self, collection: object, failing_operation: str, failures: int) -> None:
        self._collection = collection
        self._failing_operation = failing_operation
        self.failures_left = failures
        self.calls = 0

    def __getattr__(self, name: str):  # noqa: ANN204
        operation = getattr(self._collection, name)
        if name != self._failing_operation:
            return operation

        def maybe_fail(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
            self.calls += 1
            if self.failures_left > 0:
                self.failures_left -= 1
                raise RuntimeError("database is locked")
            return operation(*args, **kwargs)

        return maybe_fail


@pytest.fixture
def store(tmp_path: Path) -> ChromaVectorStore:
    return open_store(tmp_path / "chroma")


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
    open_store(path).replace_document("doc-a", [make_chunk("doc-a", 0, 0, "kept")], [[1.0, 0.0]])

    reopened = open_store(path)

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
        open_store(a_file)


def test_a_document_larger_than_one_chroma_call_is_written_in_batches(
    store: ChromaVectorStore,
) -> None:
    store._max_batch_size = 2  # Chroma's real limit is in the thousands.
    chunks = [make_chunk("doc-a", 0, index, f"text {index}") for index in range(5)]

    store.replace_document("doc-a", chunks, [[1.0, float(index)] for index in range(5)])

    assert len(store.search([1.0, 0.0], top_k=10)) == 5


def test_a_failed_write_keeps_the_previous_version_of_the_document(
    store: ChromaVectorStore,
) -> None:
    store.replace_document("doc-a", [make_chunk("doc-a", 0, 0, "old")], [[1.0, 0.0]])
    store._collection = FlakyCollection(store._collection, "upsert", failures=99)

    with pytest.raises(VectorStoreError, match="could not save the document"):
        store.replace_document("doc-a", [make_chunk("doc-a", 0, 0, "new")], [[1.0, 0.0]])

    assert [result.chunk.text for result in store.search([1.0, 0.0], top_k=5)] == ["old"]


def test_a_failure_that_clears_is_retried(store: ChromaVectorStore) -> None:
    store.replace_document("doc-a", [make_chunk("doc-a", 0, 0, "a")], [[1.0, 0.0]])
    flaky = FlakyCollection(store._collection, "query", failures=2)
    store._collection = flaky

    results = store.search([1.0, 0.0], top_k=1)

    assert [result.chunk.text for result in results] == ["a"]
    assert flaky.calls == 3  # Two failures, then success (max_retries=2).


def test_retries_stop_after_the_configured_number(tmp_path: Path) -> None:
    store = open_store(tmp_path / "chroma", max_retries=1)
    flaky = FlakyCollection(store._collection, "query", failures=99)
    store._collection = flaky

    with pytest.raises(VectorStoreError, match="could not be searched"):
        store.search([1.0, 0.0], top_k=1)
    assert flaky.calls == 2


def test_a_collection_refuses_a_different_embedding_model(tmp_path: Path) -> None:
    path = tmp_path / "chroma"
    open_store(path, embedding_model="model-a").replace_document(
        "doc-a", [make_chunk("doc-a", 0, 0, "a")], [[1.0, 0.0]]
    )

    with pytest.raises(VectorStoreError, match="holds vectors from model-a"):
        open_store(path, embedding_model="model-b")

    # The same model reopens it normally.
    assert len(open_store(path, embedding_model="model-a").search([1.0, 0.0], top_k=1)) == 1


def test_a_collection_without_a_recorded_model_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "chroma"
    # Same client settings as the adapter: Chroma allows one per path.
    client = chromadb.PersistentClient(
        path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
    )
    client.get_or_create_collection("test-chunks", metadata={"hnsw:space": "cosine"})

    with pytest.raises(VectorStoreError, match="holds vectors from an unrecorded model"):
        open_store(path, embedding_model="model-a")
