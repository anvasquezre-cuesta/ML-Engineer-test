"""Tests for ``DocumentWorkLimiter``, the cap on documents processed at once."""

from contextlib import ExitStack

import pytest

from app.domain.errors import ServiceBusyError
from app.services.work_limiter import DocumentWorkLimiter


def test_slots_up_to_the_cap_are_granted() -> None:
    limiter = DocumentWorkLimiter(max_concurrent_documents=2, retry_after_seconds=10)

    with limiter.slot(), limiter.slot():
        pass  # Two documents at once are allowed.


def test_request_over_the_cap_is_refused_with_the_retry_delay() -> None:
    limiter = DocumentWorkLimiter(max_concurrent_documents=2, retry_after_seconds=7)

    with ExitStack() as held_slots:
        held_slots.enter_context(limiter.slot())
        held_slots.enter_context(limiter.slot())

        with pytest.raises(ServiceBusyError) as refusal:
            held_slots.enter_context(limiter.slot())

    assert refusal.value.retry_after_seconds == 7


def test_slot_is_released_when_the_work_ends() -> None:
    limiter = DocumentWorkLimiter(max_concurrent_documents=1, retry_after_seconds=10)

    with limiter.slot():
        pass

    with limiter.slot():
        pass  # The first slot was given back.


def test_slot_is_released_when_the_work_fails() -> None:
    limiter = DocumentWorkLimiter(max_concurrent_documents=1, retry_after_seconds=10)

    with pytest.raises(RuntimeError), limiter.slot():
        raise RuntimeError("OCR crashed")

    with limiter.slot():
        pass  # The failed request did not keep its slot.
