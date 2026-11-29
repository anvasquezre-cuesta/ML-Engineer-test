"""Embedder adapter for ``sentence-transformers`` (default model: all-MiniLM-L6-v2).

Implements the ``Embedder`` port. An embedding is a fixed-length list of
numbers (384 for MiniLM) that represents the meaning of a text: texts about
the same thing get vectors that point in similar directions.

Vectors are normalised to length 1, so cosine similarity equals the dot
product and every vector is on the same scale.
"""

import logging
import threading
import time
from collections.abc import Sequence

from sentence_transformers import SentenceTransformer
from transformers.utils import logging as transformers_logging

from app.timing import elapsed_ms

logger = logging.getLogger(__name__)

# CPU only: the deployment assumption (DESIGN.md §1). It also keeps results
# identical between machines with and without a GPU.
DEVICE = "cpu"


class SentenceTransformerEmbedder:
    """Embeds texts with one model loaded once per process.

    Calls are serialised with a lock: the Hugging Face tokenizer used by the
    model can fail ("Already borrowed") when two threads use it at once, and
    FastAPI runs routes in a thread pool.
    """

    def __init__(self, model_name: str, batch_size: int) -> None:
        """Load the model.

        Args:
            model_name: a Sentence Transformers model name or local path.
                Downloaded from the Hugging Face Hub on first use if it is
                not in the local cache.
            batch_size: how many texts are encoded together.
        """
        started_at = time.perf_counter()
        # The weight-loading progress bar is plain text on stderr; it would
        # break the one-JSON-object-per-line log format.
        transformers_logging.disable_progress_bar()
        self._model = SentenceTransformer(model_name, device=DEVICE)
        self._batch_size = batch_size
        self._lock = threading.Lock()
        logger.info(
            "embedding model loaded",
            extra={"model": model_name, "duration_ms": elapsed_ms(started_at)},
        )

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one normalised vector per text, in the same order."""
        if not texts:
            return []
        with self._lock:
            vectors = self._model.encode(
                list(texts),
                batch_size=self._batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        """Return the normalised vector of a search query."""
        [vector] = self.embed_documents([text])
        return vector
