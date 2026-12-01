"""Tests for ``QuestionAnsweringService`` with fake adapters."""

from collections.abc import Sequence

import pytest

from app.domain.errors import LlmUnavailableError
from app.domain.models import DocumentChunk, RetrievedChunk
from app.services.prompting import NOT_IN_DOCUMENTS_ANSWER, REPLY_SCHEMA
from app.services.question_answering import QuestionAnsweringService
from tests.fakes import NOT_FOUND_REPLY, FakeEmbedder, FakeLlmClient

MIN_SIMILARITY = 0.10


class StubVectorStore:
    """Returns fixed search results and records the requested ``top_k``."""

    def __init__(self, results: list[RetrievedChunk]) -> None:
        self.top_k_requested: list[int] = []
        self._results = results

    def replace_document(self, document_id, chunks, embeddings) -> None:  # noqa: ANN001
        raise AssertionError("not used by question answering")

    def search(self, query_embedding: Sequence[float], top_k: int) -> list[RetrievedChunk]:
        self.top_k_requested.append(top_k)
        return self._results[:top_k]


def result(file_name: str, page_number: int, text: str, similarity: float) -> RetrievedChunk:
    chunk = DocumentChunk(f"d:{page_number}:0", "d", file_name, page_number, 0, text)
    return RetrievedChunk(chunk=chunk, similarity=similarity)


def make_service(results: list[RetrievedChunk], llm: FakeLlmClient) -> QuestionAnsweringService:
    return QuestionAnsweringService(
        embedder=FakeEmbedder(),
        vector_store=StubVectorStore(results),
        llm_client=llm,
        top_k=5,
        min_similarity=MIN_SIMILARITY,
    )


def test_answer_comes_from_the_llm_with_sources_from_the_retrieved_chunks() -> None:
    llm = FakeLlmClient(reply='{"found": true, "answer": "  Robert Chen.  "}')
    results = [
        result("memo.pdf", 0, "Robert Chen has been promoted.", 0.62),
        result("minutes.pdf", 1, "Thomas Muller provided an update.", 0.31),
    ]

    answer = make_service(results, llm).answer("Who was promoted?")

    assert answer.text == "Robert Chen."
    assert answer.sources == ("memo.pdf (page 0)", "minutes.pdf (page 1)")
    [(_, user_prompt)] = llm.prompts
    assert "Robert Chen has been promoted." in user_prompt
    assert user_prompt.endswith("Question: Who was promoted?")
    # The reply structure is sent along, for providers that enforce it.
    assert llm.response_schemas == [REPLY_SCHEMA]


def test_nothing_retrieved_answers_without_calling_the_llm() -> None:
    llm = FakeLlmClient()

    answer = make_service([], llm).answer("Who was promoted?")

    assert answer.text == NOT_IN_DOCUMENTS_ANSWER
    assert answer.sources == ()
    assert llm.prompts == []


def test_chunks_below_the_similarity_floor_are_not_used() -> None:
    llm = FakeLlmClient()
    results = [result("memo.pdf", 0, "relevant", 0.40), result("junk.pdf", 3, "junk", 0.05)]

    answer = make_service(results, llm).answer("q")

    assert answer.sources == ("memo.pdf (page 0)",)
    assert "junk" not in llm.prompts[0][1]


def test_only_junk_retrieved_answers_without_calling_the_llm() -> None:
    llm = FakeLlmClient()

    answer = make_service([result("junk.pdf", 0, "junk", 0.02)], llm).answer("q")

    assert answer.text == NOT_IN_DOCUMENTS_ANSWER
    assert llm.prompts == []


def test_not_found_reply_gives_the_fixed_answer_with_no_sources() -> None:
    llm = FakeLlmClient(reply=NOT_FOUND_REPLY)

    answer = make_service([result("memo.pdf", 0, "unrelated", 0.30)], llm).answer("q")

    assert answer.text == NOT_IN_DOCUMENTS_ANSWER
    assert answer.sources == ()


def test_not_found_reply_wins_over_any_text_the_model_wrote() -> None:
    # A refusal in the model's own words: the flag decides, not the wording.
    llm = FakeLlmClient(reply='{"found": false, "answer": "The excerpts do not say."}')

    answer = make_service([result("memo.pdf", 0, "unrelated", 0.30)], llm).answer("q")

    assert answer.text == NOT_IN_DOCUMENTS_ANSWER
    assert answer.sources == ()


def test_llm_failure_propagates_as_llm_unavailable() -> None:
    llm = FakeLlmClient(error=LlmUnavailableError("The language model did not answer"))

    with pytest.raises(LlmUnavailableError):
        make_service([result("memo.pdf", 0, "text", 0.5)], llm).answer("q")


def test_reply_that_is_not_json_is_treated_as_unavailable() -> None:
    llm = FakeLlmClient(reply="Robert Chen.")

    with pytest.raises(LlmUnavailableError, match="no JSON object"):
        make_service([result("memo.pdf", 0, "text", 0.5)], llm).answer("q")


def test_token_usage_is_logged_without_the_question_or_answer(
    caplog: pytest.LogCaptureFixture,
) -> None:
    llm = FakeLlmClient()

    with caplog.at_level("INFO"):
        make_service([result("memo.pdf", 0, "Robert Chen.", 0.5)], llm).answer("Who?")

    [record] = [r for r in caplog.records if r.getMessage() == "question answered"]
    assert (record.input_tokens, record.output_tokens) == (100, 10)
    assert (record.retrieved_chunk_count, record.excerpt_count) == (1, 1)
    assert "Who?" not in str(record.__dict__)
    assert "Robert Chen" not in str(record.__dict__)


def test_sources_are_only_the_excerpts_the_model_cites() -> None:
    llm = FakeLlmClient(reply='{"found": true, "answer": "Robert Chen.", "excerpts": [2]}')
    results = [
        result("minutes.pdf", 1, "Thomas Muller provided an update.", 0.40),
        result("memo.pdf", 0, "Robert Chen has been promoted.", 0.35),
    ]

    answer = make_service(results, llm).answer("Who was promoted?")

    assert answer.sources == ("memo.pdf (page 0)",)


@pytest.mark.parametrize("excerpts", ["[]", "[7]"], ids=["none-cited", "out-of-range"])
def test_no_usable_citation_falls_back_to_every_excerpt(excerpts: str) -> None:
    llm = FakeLlmClient(
        reply=f'{{"found": true, "answer": "Robert Chen.", "excerpts": {excerpts}}}'
    )
    results = [result("memo.pdf", 0, "a", 0.40), result("minutes.pdf", 1, "b", 0.35)]

    answer = make_service(results, llm).answer("q")

    assert answer.sources == ("memo.pdf (page 0)", "minutes.pdf (page 1)")
