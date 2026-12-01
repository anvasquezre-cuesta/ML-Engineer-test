"""Question answering over the ingested documents (retrieval-augmented generation).

1. Embed the question and retrieve the ``top_k`` closest chunks.
2. Drop chunks below a low similarity floor (clear junk only: *measured*,
   answerable and unanswerable questions score almost the same, so the
   floor cannot decide "I don't know"; the model does, following the rules).
3. Nothing left → answer that the documents do not contain it, with no
   sources and no LLM call.
4. Otherwise ask the LLM with the rules and the numbered excerpts; it
   replies with a JSON object saying whether it found the answer.
5. Sources come from the excerpts' metadata, never from the model's text:
   only the excerpts the model says it used, checked against the ones it
   was given; if it names none of them, every excerpt it was given. When the
   model says the answer is not there, the service gives its fixed "not in
   the documents" answer with no sources.
"""

import logging
import time

from app.domain.models import Answer, LlmReply
from app.domain.ports import Embedder, LlmClient, VectorStore
from app.services.prompting import (
    NOT_IN_DOCUMENTS_ANSWER,
    REPLY_SCHEMA,
    SYSTEM_PROMPT,
    build_user_prompt,
    cited_chunks,
    parse_model_reply,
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
                returns a reply that is empty or not the expected JSON.
        """
        started_at = time.perf_counter()

        query_embedding = self._embedder.embed_query(question)
        retrieved = self._vector_store.search(query_embedding, self._top_k)
        relevant = [chunk for chunk in retrieved if chunk.similarity >= self._min_similarity]

        if not relevant:
            self._log_answer(
                started_at,
                retrieved_count=len(retrieved),
                excerpt_count=0,
                answer_found=False,
                llm_reply=None,
            )
            return Answer(text=NOT_IN_DOCUMENTS_ANSWER, sources=())

        llm_reply = self._llm_client.complete(
            SYSTEM_PROMPT, build_user_prompt(question, relevant), REPLY_SCHEMA
        )
        model_reply = parse_model_reply(llm_reply.text)

        if not model_reply.found:
            self._log_answer(
                started_at,
                retrieved_count=len(retrieved),
                excerpt_count=len(relevant),
                answer_found=False,
                llm_reply=llm_reply,
            )
            # Excerpts that did not answer the question are not cited.
            return Answer(text=NOT_IN_DOCUMENTS_ANSWER, sources=())

        cited = cited_chunks(relevant, model_reply.excerpts)
        # No usable citation (none given, or all out of range): cite every
        # excerpt the model saw, so the answer still points at its evidence.
        citation_fallback = not cited
        if citation_fallback:
            cited = relevant
        self._log_answer(
            started_at,
            retrieved_count=len(retrieved),
            excerpt_count=len(relevant),
            answer_found=True,
            llm_reply=llm_reply,
            cited_count=len(cited),
            citation_fallback=citation_fallback,
        )
        return Answer(text=model_reply.answer, sources=tuple(sources_of(cited)))

    def _log_answer(
        self,
        started_at: float,
        retrieved_count: int,
        excerpt_count: int,
        answer_found: bool,
        llm_reply: LlmReply | None,
        cited_count: int = 0,
        citation_fallback: bool = False,
    ) -> None:
        """Log counts, token usage and timing; never the question or the answer.

        Args:
            started_at: ``time.perf_counter()`` when the question arrived.
            retrieved_count: chunks returned by the vector store.
            excerpt_count: chunks above the similarity floor, sent to the model.
            answer_found: whether the answer was in the documents.
            llm_reply: the model's reply, or None when the model was not called.
            cited_count: excerpts cited in the sources.
            citation_fallback: True when the model cited no usable excerpt
                and every excerpt was cited instead.
        """
        logger.info(
            "question answered",
            extra={
                "retrieved_chunk_count": retrieved_count,
                "excerpt_count": excerpt_count,
                "used_llm": llm_reply is not None,
                "answer_found": answer_found,
                "cited_count": cited_count,
                "citation_fallback": citation_fallback,
                "input_tokens": llm_reply.input_tokens if llm_reply else None,
                "output_tokens": llm_reply.output_tokens if llm_reply else None,
                "duration_ms": elapsed_ms(started_at),
            },
        )
