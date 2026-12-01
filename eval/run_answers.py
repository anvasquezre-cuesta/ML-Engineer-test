"""Benchmark answering: local LLMs through Ollama and two API models, on the sample PDFs.

Indexes the sample PDFs once with the service's default settings, then asks
every question in ``eval/data/questions.json`` through the service's own
``QuestionAnsweringService``, once per model and per structured-output
mode (the provider enforcing the reply's JSON schema, or the prompt alone).
An answer is correct when:

- answerable question: it mentions every key fact and its sources include
  the right file;
- unanswerable question: it has no sources, i.e. the service recognised that
  the documents do not contain the answer. An answer that says so in its
  own words but still cites sources is wrong: a client would take those
  sources as evidence.

A reply the service cannot read (not the expected JSON) counts as wrong and
is reported separately.

Source precision: for the answerable questions answered with sources, the
share of cited sources that are the page holding the answer (1.0 = only
that page is cited). Every question's answer is on a single page.

Reports accuracy on each kind of question, unreadable replies, answer time
(cold start, p50, p95) and the mean prompt and answer sizes in tokens as the
server counts them, from which the cost of an API model can be computed (see
``eval/README.md``).

Needs a running Ollama server with the models pulled
(``ollama pull qwen2.5:3b``, ``ollama pull qwen2.5:7b``). Each API model runs
only when its key is set (environment or the repository's ``.env``) and is
skipped otherwise: the OpenAI model reads ``DOCINT_LLM_API_KEY`` and is called
through the same OpenAI-compatible adapter as Ollama, with OpenAI's base URL;
the Anthropic model reads ``ANTHROPIC_API_KEY`` and is called through the
Anthropic adapter.

Usage::

    uv run python -m eval.run_answers
"""

import os
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

from app.config import LlmProvider, Settings
from app.container import build_llm_client
from app.domain.errors import LlmUnavailableError
from app.domain.models import Answer, LlmReply, ResponseSchema
from app.domain.ports import Embedder, LlmClient, VectorStore
from app.services.question_answering import QuestionAnsweringService
from eval.measurement import EVAL_DIR, write_results
from eval.metrics import percentile
from eval.rag_fixtures import EvalQuestion, build_indexed_store, load_questions

# True: the provider enforces the reply's JSON schema; False: the prompt alone.
STRUCTURED_OUTPUT_MODES = [False, True]

# The repository's .env, where an API key can be kept out of the code and of git.
ENV_FILE = EVAL_DIR.parent / ".env"


@dataclass(frozen=True)
class LlmConfig:
    """A model and how to reach it with the service's own LLM adapters."""

    model: str
    provider: LlmProvider = "openai_compatible"
    base_url: str | None = None  # None: the service default (local Ollama)
    output_limit_field: str = "max_tokens"
    max_output_tokens: int | None = None  # None: the service default
    # Environment variable holding the API key; None for a local server.
    api_key_variable: str | None = None


LLM_CONFIGS = [
    LlmConfig("qwen2.5:3b"),
    LlmConfig("qwen2.5:7b"),
    # OpenAI's recent models reject "max_tokens" and read "max_completion_tokens".
    LlmConfig(
        "gpt-5.4-mini",
        base_url="https://api.openai.com/v1",
        output_limit_field="max_completion_tokens",
        api_key_variable="DOCINT_LLM_API_KEY",
    ),
    # The model thinks before answering and those tokens count towards the
    # output limit, so it needs more room than the service default.
    LlmConfig(
        "claude-haiku-5-5",
        provider="anthropic",
        max_output_tokens=4096,
        api_key_variable="ANTHROPIC_API_KEY",
    ),
]


def api_key_from_environment(variable: str) -> str | None:
    """The value of ``variable`` from the environment or the repository's ``.env``.

    Two API models need two different keys, so each one is read by name
    instead of through ``DOCINT_LLM_API_KEY``. ``python-dotenv`` is what
    ``pydantic-settings`` itself uses to read ``.env`` files.
    """
    if variable in os.environ:
        return os.environ[variable]
    return dotenv_values(ENV_FILE).get(variable) if ENV_FILE.exists() else None


def settings_for(config: LlmConfig, structured_output: bool) -> Settings:
    """Service settings for one model and mode; the ``.env`` file only supplies the key."""
    overrides: dict[str, Any] = {
        "llm_provider": config.provider,
        "llm_model": config.model,
        "llm_output_limit_field": config.output_limit_field,
        "llm_structured_output": structured_output,
    }
    if config.base_url is not None:
        overrides["llm_base_url"] = config.base_url
    if config.max_output_tokens is not None:
        overrides["llm_max_output_tokens"] = config.max_output_tokens
    if config.api_key_variable is not None:
        overrides["llm_api_key"] = api_key_from_environment(config.api_key_variable)
    return Settings(_env_file=None, **overrides)


@dataclass
class RecordingLlmClient:
    """Wraps an ``LlmClient`` and records the token counts of every reply.

    Implements the same port, so the question answering service uses it
    without knowing it is being measured.
    """

    inner: LlmClient
    input_tokens: list[int] = field(default_factory=list)
    output_tokens: list[int] = field(default_factory=list)

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: ResponseSchema | None = None,
    ) -> LlmReply:
        """Call the wrapped client and record the token counts it reports."""
        reply = self.inner.complete(system_prompt, user_prompt, response_schema)
        if reply.input_tokens is not None:
            self.input_tokens.append(reply.input_tokens)
        if reply.output_tokens is not None:
            self.output_tokens.append(reply.output_tokens)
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


def source_precision(sources: list[str], question: EvalQuestion) -> float | None:
    """Share of ``sources`` that are the page holding the answer; None if none cited."""
    if not sources:
        return None
    expected_source = f"{question.file} (page {question.page})"
    return sum(source == expected_source for source in sources) / len(sources)


def mean_of(values: list[float]) -> float | None:
    """Mean rounded to 2 decimals, or None for an empty list."""
    return round(sum(values) / len(values), 2) if values else None


def mean_or_none(values: list[int]) -> int | None:
    """Rounded mean, or None when the server reported no counts."""
    return round(sum(values) / len(values)) if values else None


def evaluate_model(
    config: LlmConfig,
    structured_output: bool,
    embedder: Embedder,
    vector_store: VectorStore,
    questions: list[EvalQuestion],
) -> dict[str, Any]:
    """Ask every question with one model and mode, and score the answers."""
    settings = settings_for(config, structured_output)
    model = config.model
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
        try:
            answer = question_answering.answer(question.question)
        except LlmUnavailableError as error:
            # The model answered, but not in the expected JSON (or was cut off).
            answer = None
            failure = str(error)
        answer_ms.append((time.perf_counter() - started_at) * 1000)
        answers.append(
            {
                "question": question.question,
                "answerable": question.answerable,
                "answer": answer.text if answer else f"[unreadable: {failure}]",
                "sources": list(answer.sources) if answer else [],
                "correct": answer is not None and is_correct(answer, question),
                "unreadable": answer is None,
                "source_precision": (
                    source_precision(list(answer.sources), question)
                    if answer and question.answerable
                    else None
                ),
            }
        )

    answerable = [entry for entry in answers if entry["answerable"]]
    unanswerable = [entry for entry in answers if not entry["answerable"]]
    return {
        "model": model,
        "structured_output": structured_output,
        "unreadable_count": sum(entry["unreadable"] for entry in answers),
        "answerable_correct": sum(entry["correct"] for entry in answerable),
        "answerable_count": len(answerable),
        "unanswerable_correct": sum(entry["correct"] for entry in unanswerable),
        "unanswerable_count": len(unanswerable),
        "cold_start_ms": round(cold_start_ms),
        "answer_ms_p50": round(percentile(answer_ms, 50)),
        "answer_ms_p95": round(percentile(answer_ms, 95)),
        "prompt_tokens_mean": mean_or_none(llm_client.input_tokens),
        "answer_tokens_mean": mean_or_none(llm_client.output_tokens),
        "sources_per_answer_mean": mean_of(
            [len(entry["sources"]) for entry in answerable if entry["sources"]]
        ),
        "source_precision_mean": mean_of(
            [
                entry["source_precision"]
                for entry in answerable
                if entry["source_precision"] is not None
            ]
        ),
        "answers": answers,
    }


def main() -> None:
    """Index the samples once, evaluate every model and save the results."""
    settings = Settings(_env_file=None)
    questions = load_questions()
    with tempfile.TemporaryDirectory() as store_directory:
        embedder, vector_store, _ = build_indexed_store(settings, Path(store_directory))
        results = []
        for config in LLM_CONFIGS:
            key_missing = settings_for(config, True).llm_api_key is None
            if config.api_key_variable is not None and key_missing:
                print(
                    f"skipping {config.model}: {config.api_key_variable} is not set",
                    file=sys.stderr,
                )
                continue
            for structured_output in STRUCTURED_OUTPUT_MODES:
                results.append(
                    evaluate_model(config, structured_output, embedder, vector_store, questions)
                )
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
