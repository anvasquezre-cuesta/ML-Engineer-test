"""Benchmark answering: local LLMs through Ollama, on the sample PDFs.

Indexes the sample PDFs once with the service's default settings, then asks
every question in ``eval/data/questions.json`` through the service's own
``QuestionAnsweringService``, once per model. An answer is correct when:

- answerable question: it mentions every key fact and its sources include
  the right file;
- unanswerable question: it has no sources, i.e. the service recognised that
  the documents do not contain the answer. An answer that says so in its
  own words but still cites sources is wrong: a client would take those
  sources as evidence.

Reports accuracy on each kind of question, answer time (cold start, p50,
p95) and the prompt and answer sizes in estimated tokens, from which the cost
of an API model can be computed (see ``eval/README.md``).

Needs a running Ollama server with the models pulled
(``ollama pull qwen2.5:3b``, ``ollama pull qwen2.5:7b``).

Usage::

    uv run python -m eval.run_answers
"""

import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config import Settings
from app.container import build_llm_client
from app.domain.models import Answer
from app.domain.ports import Embedder, LlmClient, VectorStore
from app.services.question_answering import QuestionAnsweringService
from eval.measurement import write_results
from eval.metrics import percentile
from eval.rag_fixtures import EvalQuestion, build_indexed_store, load_questions

MODELS = ["qwen2.5:3b", "qwen2.5:7b"]

# Rough size of an English token in characters, used only to estimate token
# counts (the LLM port returns text, not the provider's token usage).
CHARACTERS_PER_TOKEN = 4


@dataclass
class RecordingLlmClient:
    """Wraps an ``LlmClient`` and records the size of every prompt and reply.

    Implements the same port, so the question answering service uses it
    without knowing it is being measured.
    """

    inner: LlmClient
    prompt_characters: list[int] = field(default_factory=list)
    reply_characters: list[int] = field(default_factory=list)

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Call the wrapped client and record the sizes."""
        reply = self.inner.complete(system_prompt, user_prompt)
        self.prompt_characters.append(len(system_prompt) + len(user_prompt))
        self.reply_characters.append(len(reply))
        return reply


def is_correct(answer: Answer, question: EvalQuestion) -> bool:
    """Whether ``answer`` is right for ``question`` (rules in the module docstring)."""
    if not question.answerable:
        # No sources means the service recognised the "not in the documents" case.
        return not answer.sources
    answer_text = answer.text.casefold()
    mentions_every_fact = all(fact.casefold() in answer_text for fact in question.key_facts)
    cites_right_file = any(source.startswith(f"{question.file} ") for source in answer.sources)
    return mentions_every_fact and cites_right_file


def estimated_tokens(characters: list[int]) -> int:
    """Average size in estimated tokens."""
    return round(sum(characters) / len(characters) / CHARACTERS_PER_TOKEN)


def evaluate_model(
    model: str, embedder: Embedder, vector_store: VectorStore, questions: list[EvalQuestion]
) -> dict[str, Any]:
    """Ask every question with one model and score the answers."""
    settings = Settings(_env_file=None, llm_model=model)
    llm_client = RecordingLlmClient(build_llm_client(settings))
    question_answering = QuestionAnsweringService(
        embedder=embedder,
        vector_store=vector_store,
        llm_client=llm_client,
        top_k=settings.retrieval_top_k,
        min_similarity=settings.retrieval_min_similarity,
    )

    # The first call also loads the model into the server: timed apart.
    cold_started_at = time.perf_counter()
    question_answering.answer(questions[0].question)
    cold_start_ms = (time.perf_counter() - cold_started_at) * 1000

    answer_ms: list[float] = []
    answers: list[dict[str, Any]] = []
    for question in questions:
        started_at = time.perf_counter()
        answer = question_answering.answer(question.question)
        answer_ms.append((time.perf_counter() - started_at) * 1000)
        answers.append(
            {
                "question": question.question,
                "answerable": question.answerable,
                "answer": answer.text,
                "sources": list(answer.sources),
                "correct": is_correct(answer, question),
            }
        )

    answerable = [entry for entry in answers if entry["answerable"]]
    unanswerable = [entry for entry in answers if not entry["answerable"]]
    return {
        "model": model,
        "answerable_correct": sum(entry["correct"] for entry in answerable),
        "answerable_count": len(answerable),
        "unanswerable_correct": sum(entry["correct"] for entry in unanswerable),
        "unanswerable_count": len(unanswerable),
        "cold_start_ms": round(cold_start_ms),
        "answer_ms_p50": round(percentile(answer_ms, 50)),
        "answer_ms_p95": round(percentile(answer_ms, 95)),
        "prompt_tokens_estimated": estimated_tokens(llm_client.prompt_characters),
        "answer_tokens_estimated": estimated_tokens(llm_client.reply_characters),
        "answers": answers,
    }


def main() -> None:
    """Index the samples once, evaluate every model and save the results."""
    settings = Settings(_env_file=None)
    questions = load_questions()
    with tempfile.TemporaryDirectory() as store_directory:
        embedder, vector_store, _ = build_indexed_store(settings, Path(store_directory))
        results = [evaluate_model(model, embedder, vector_store, questions) for model in MODELS]
    write_results(
        "answers",
        {
            "embedding_model": settings.embedding_model,
            "chunk_size_chars": settings.chunk_size_chars,
            "retrieval_top_k": settings.retrieval_top_k,
            "models": results,
        },
    )


if __name__ == "__main__":
    main()
