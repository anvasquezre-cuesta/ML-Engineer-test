"""API tests for ``POST /api/ask``."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.dependencies import get_question_answering_service
from app.domain.errors import LlmUnavailableError, VectorStoreError
from app.domain.models import Answer
from tests.pdf_builders import make_pdf

ASK_URL = "/api/ask"


class StubQuestionAnswering:
    def __init__(self, answer: Answer | None = None, error: Exception | None = None) -> None:
        self.questions: list[str] = []
        self._answer = answer or Answer(text="Robert Chen.", sources=("memo.pdf (page 0)",))
        self._error = error

    def answer(self, question: str) -> Answer:
        self.questions.append(question)
        if self._error is not None:
            raise self._error
        return self._answer


def use_stub(app: FastAPI, stub: StubQuestionAnswering) -> None:
    app.dependency_overrides[get_question_answering_service] = lambda: stub


def test_ask_returns_the_contract(app: FastAPI, client: TestClient) -> None:
    stub = StubQuestionAnswering()
    use_stub(app, stub)

    response = client.post(ASK_URL, json={"question": "  Who was promoted?  "})

    assert response.status_code == 200
    assert response.json() == {"answer": "Robert Chen.", "sources": ["memo.pdf (page 0)"]}
    assert stub.questions == ["Who was promoted?"]


@pytest.mark.parametrize(
    "body",
    [{"question": ""}, {"question": "   "}, {"question": "x" * 2001}, {}, {"text": "hi"}],
    ids=["empty", "blank", "too-long", "missing", "wrong-field"],
)
def test_invalid_question_is_rejected_with_422(
    app: FastAPI, client: TestClient, body: dict
) -> None:
    stub = StubQuestionAnswering()
    use_stub(app, stub)

    response = client.post(ASK_URL, json=body)

    assert response.status_code == 422
    assert stub.questions == []


@pytest.mark.parametrize(
    "error",
    [
        LlmUnavailableError("The language model did not answer (APITimeoutError)"),
        VectorStoreError("The vector store could not be searched"),
    ],
)
def test_unavailable_dependency_returns_503(
    app: FastAPI, client: TestClient, error: Exception
) -> None:
    use_stub(app, StubQuestionAnswering(error=error))

    response = client.post(ASK_URL, json={"question": "Who?"})

    assert response.status_code == 503
    assert response.json() == {"detail": str(error)}


def test_ingest_then_ask_with_the_fast_container(client: TestClient) -> None:

    client.post(
        "/api/ingest", files={"pdf_file": ("memo.pdf", make_pdf(["hello"]), "application/pdf")}
    )

    response = client.post(ASK_URL, json={"question": "Who?"})

    assert response.status_code == 200
    assert response.json()["sources"] == ["memo.pdf (page 0)"]
