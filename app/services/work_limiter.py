"""Caps how many documents the service processes at the same time.

OCR, NER and embeddings are CPU-bound. FastAPI runs each request in its
thread pool (40 threads by default), so without a cap 40 uploads would start
40 Tesseract processes at once: every one of them slows down, and all of
them may hit their timeouts together. With the cap, at most
``max_concurrent_documents`` documents are processed at once.

A request that finds no free slot is refused at once with
``ServiceBusyError`` (503 with ``Retry-After``). It does not wait in a queue:
a waiting request would hold a thread-pool thread doing nothing, and the
client, which knows whether the work is still wanted, decides when to retry.
"""

import threading
from collections.abc import Iterator
from contextlib import contextmanager

from app.domain.errors import ServiceBusyError


class DocumentWorkLimiter:
    """Hands out a fixed number of document-processing slots.

    One instance is shared by every request in the process (it is built in
    the container), so the cap applies to the whole service.
    """

    def __init__(self, max_concurrent_documents: int, retry_after_seconds: int) -> None:
        """Create the slots.

        Args:
            max_concurrent_documents: how many documents may be processed at once.
            retry_after_seconds: what refused clients are told to wait before
                trying again.
        """
        # Bounded: releasing a slot that was never taken raises ValueError
        # instead of silently raising the cap.
        self._slots = threading.BoundedSemaphore(max_concurrent_documents)
        self._retry_after_seconds = retry_after_seconds

    @contextmanager
    def slot(self) -> Iterator[None]:
        """Hold one slot while the ``with`` block runs.

        The slot is released when the block ends, also when it raises.

        Raises:
            ServiceBusyError: if every slot is in use.
        """
        if not self._slots.acquire(blocking=False):
            raise ServiceBusyError(
                "The service is busy processing other documents; try again later",
                retry_after_seconds=self._retry_after_seconds,
            )
        try:
            yield
        finally:
            self._slots.release()
