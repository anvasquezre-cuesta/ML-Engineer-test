"""Small helper for measuring durations in log lines."""

import time


def elapsed_ms(started_at: float) -> float:
    """Return the milliseconds elapsed since ``started_at``, rounded to 0.1 ms.

    Args:
        started_at: a value previously returned by ``time.perf_counter()``,
            which is monotonic (never jumps when the system clock changes).
    """
    return round((time.perf_counter() - started_at) * 1000, 1)
