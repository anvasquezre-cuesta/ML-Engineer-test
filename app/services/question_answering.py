"""Question answering over the ingested documents (retrieval-augmented generation).

1. Embed the question and retrieve the ``top_k`` closest chunks.
2. Drop chunks below a low similarity floor (clear junk only: *measured*,
   answerable and unanswerable questions score almost the same, so the
   floor cannot decide "I don't know"; the model does, following the rules).
3. Nothing left → answer that the documents do not contain it, with no
   sources and no LLM call.
4. Otherwise ask the LLM with the rules and the numbered excerpts.
5. Sources come from the excerpts' metadata, never from the model's text;
   when the model says the answer is not there, there are no sources.
"""

import logging
import time

from app.domain.errors import LlmUnavailableError
from app.domain.models import Answer
from app.domain.ports import Embedder, LlmClient, VectorStore
from app.services.prompting import (
    NOT_IN_DOCUMENTS_ANSWER,
    SYSTEM_PROMPT,
    build_user_prompt,
    is_not_in_documents_answer,
    sources_of,
)
from app.timing import elapsed_ms

logger = logging.getLogger(__name__)


class QuestionAnsweringService:
    """Answers questions grounded in the stored document chunks."""

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        llm_client: LlmClient,
        top_k: int,
        min_similarity: float,
    ) -> None:
        """Store the collaborators and retrieval parameters.

        Args:
            embedder: turns the question into a vector.
            vector_store: holds the ingested chunks.
            llm_client: writes the answer.
            top_k: how many chunks to retrieve.
            min_similarity: chunks below this cosine similarity are dropped.
        """
        self._embedder = embedder
        self._vector_store = vector_store
        self._llm_client = llm_client
        self._top_k = top_k
        self._min_similarity = min_similarity

    def answer(self, question: str) -> Answer:
        """Answer ``question`` from the ingested documents.

        Raises:
            VectorStoreError: if the store cannot be searched.
            LlmUnavailableError: if the LLM is not configured, fails, or
                returns an empty reply.
        """
        started_at = time.perf_counter()

        query_embedding = self._embedder.embed_query(question)
        retrieved = self._vector_store.search(query_embedding, self._top_k)
        relevant = [chunk for chunk in retrieved if chunk.similarity >= self._min_similarity]

        if not relevant:
            self._log_answer(started_at, retrieved_count=len(retrieved), used_llm=False)
            return Answer(text=NOT_IN_DOCUMENTS_ANSWER, sources=())

        reply = self._llm_client.complete(SYSTEM_PROMPT, build_user_prompt(question, relevant))
        answer_text = reply.strip()
        if not answer_text:
            raise LlmUnavailableError("The language model returned an empty answer")

        if is_not_in_documents_answer(answer_text):
            sources: tuple[str, ...] = ()
        else:
            sources = tuple(sources_of(relevant))

        self._log_answer(started_at, retrieved_count=len(relevant), used_llm=True)
        return Answer(text=answer_text, sources=sources)

    def _log_answer(self, started_at: float, retrieved_count: int, used_llm: bool) -> None:
        """Log counts and timing; never the question or the answer (personal data)."""
        logger.info(
            "question answered",
            extra={
                "retrieved_chunk_count": retrieved_count,
                "used_llm": used_llm,
                "duration_ms": elapsed_ms(started_at),
            },
        )
