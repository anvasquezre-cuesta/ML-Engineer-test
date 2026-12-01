"""Ports: the interfaces services depend on instead of concrete libraries.

Each port is a ``typing.Protocol``. An adapter implements a port simply by
having the same methods (structural typing), without inheriting from it.
Services receive adapters through their constructor, so tests pass fakes and
a library can be replaced by writing a new adapter.
"""

from collections.abc import Sequence
from typing import Protocol

from PIL import Image

from app.domain.models import (
    CharSpan,
    DocumentChunk,
    LlmReply,
    OcrWord,
    ResponseSchema,
    RetrievedChunk,
)


class OcrEngine(Protocol):
    """Recognises the words in an image."""

    def read_words(self, image: Image.Image) -> list[OcrWord]:
        """Return every word found in ``image``, in reading order.

        Args:
            image: a page image.

        Returns:
            The words with their boxes in image pixels.

        Raises:
            OcrFailedError: if the OCR engine fails or times out.
        """
        ...


class PersonNameRecognizer(Protocol):
    """Finds the person names mentioned in a text."""

    def find_person_spans(self, text: str) -> list[CharSpan]:
        """Return the character range of every person name in ``text``.

        The ranges are returned as the model produced them; cleaning (titles,
        possessives) is done by the caller.

        Args:
            text: the text of one page.

        Returns:
            One span per name occurrence, in text order.
        """
        ...


class Embedder(Protocol):
    """Turns text into vectors whose distance reflects meaning."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one normalised vector per text, in the same order."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Return the normalised vector of a search query."""
        ...


class VectorStore(Protocol):
    """Stores chunk vectors and finds the ones closest to a query."""

    def replace_document(
        self,
        document_id: str,
        chunks: Sequence[DocumentChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        """Store a document's chunks, removing any chunks it had before.

        Raises:
            VectorStoreError: if the store cannot be written.
        """
        ...

    def search(self, query_embedding: Sequence[float], top_k: int) -> list[RetrievedChunk]:
        """Return up to ``top_k`` stored chunks, most similar first.

        Raises:
            VectorStoreError: if the store cannot be read.
        """
        ...


class LlmClient(Protocol):
    """Generates text with a large language model."""

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: ResponseSchema | None = None,
    ) -> LlmReply:
        """Return the model's reply and its token counts.

        Args:
            system_prompt: fixed rules for the model.
            user_prompt: the request (here: excerpts and question).
            response_schema: when given, the reply must be JSON with this
                structure. Adapters ask the provider to enforce it
                (structured output) when that is enabled; the caller still
                validates the reply, since not every server enforces it.

        Raises:
            LlmUnavailableError: if the model is not configured, does not
                answer after the retries, or stops before finishing.
        """
        ...
