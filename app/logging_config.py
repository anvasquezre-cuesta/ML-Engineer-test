"""Structured logging and per-request ids.

Every log line is one JSON object written to standard output, so a log
collector can parse and filter it. A middleware gives each HTTP request an id,
returns it in the ``X-Request-ID`` response header and attaches it to every log
line written while that request is handled.

The request id is stored in a ``ContextVar``: each request runs in its own
context, so concurrent requests never see each other's id, and the value
follows the request into the thread pool where FastAPI runs ``def`` routes.

Log lines must never contain document text or extracted names: they are
personal data. Log counts, ids and timings instead.
"""

import json
import logging
import re
import sys
import time
import uuid
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from datetime import UTC, datetime

from fastapi import Request, Response

REQUEST_ID_HEADER = "X-Request-ID"

# An id sent by the caller (for example a gateway) is reused only if it looks
# like an id; anything else could inject arbitrary text into the logs.
_VALID_INCOMING_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

# Attributes every LogRecord has. Anything else on a record was passed by the
# caller through ``extra={...}`` and is written as an additional JSON field.
_STANDARD_RECORD_ATTRIBUTES = set(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}

# Uvicorn adds a copy of some messages with terminal colour codes; it is noise
# in a JSON log.
_IGNORED_EXTRA_ATTRIBUTES = {"color_message"}

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)

logger = logging.getLogger(__name__)


class JsonFormatter(logging.Formatter):
    """Formats a log record as a single-line JSON object.

    The object always has ``timestamp`` (UTC, ISO 8601), ``level``, ``logger``,
    ``message`` and ``request_id`` (``null`` outside a request). Fields passed
    with ``extra={...}`` are added as they are, and an exception, if any, is
    added as ``exception`` with its traceback.
    """

    def format(self, record: logging.LogRecord) -> str:
        """Return the JSON line for ``record``."""
        log_entry: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": request_id_var.get(),
        }

        extra_fields = {
            key: value
            for key, value in record.__dict__.items()
            if key not in _STANDARD_RECORD_ATTRIBUTES and key not in _IGNORED_EXTRA_ATTRIBUTES
        }
        log_entry.update(extra_fields)

        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)

        # default=str keeps logging from failing on values json cannot encode
        # (a Path, for example).
        return json.dumps(log_entry, default=str)


def configure_logging(level: str) -> None:
    """Send all log output to standard output as JSON lines.

    Safe to call more than once: the JSON handler is installed only once.
    Handlers that others added to the root logger (pytest's, for example) are
    left in place.

    Args:
        level: minimum level to log, for example ``"INFO"``.
    """
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    already_configured = any(
        isinstance(handler.formatter, JsonFormatter) for handler in root_logger.handlers
    )
    if not already_configured:
        json_handler = logging.StreamHandler(sys.stdout)
        json_handler.setFormatter(JsonFormatter())
        root_logger.addHandler(json_handler)

    # Uvicorn installs its own plain-text handlers. Removing them makes its
    # messages flow to the root logger and come out as JSON too.
    for uvicorn_logger_name in ("uvicorn", "uvicorn.error"):
        uvicorn_logger = logging.getLogger(uvicorn_logger_name)
        uvicorn_logger.handlers.clear()
        uvicorn_logger.propagate = True

    # The middleware below already logs one line per request, with the request
    # id and the duration, so uvicorn's access log would only duplicate it.
    logging.getLogger("uvicorn.access").disabled = True


def _choose_request_id(request: Request) -> str:
    """Reuse a well-formed incoming ``X-Request-ID``, or create a new one."""
    incoming_request_id = request.headers.get(REQUEST_ID_HEADER)
    if incoming_request_id and _VALID_INCOMING_REQUEST_ID.match(incoming_request_id):
        return incoming_request_id
    return uuid.uuid4().hex


async def request_context_middleware(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Assign a request id, log the request outcome and return the id header.

    The id is also stored in ``request.state.request_id`` so the handler for
    unexpected errors, which runs outside this middleware, can still read it.

    Raises:
        Exception: any unexpected error from the route is logged here with
            its traceback and then re-raised, so the unexpected-error handler
            turns it into a 500 response.
    """
    request_id = _choose_request_id(request)
    request.state.request_id = request_id
    context_token = request_id_var.set(request_id)
    started_at = time.perf_counter()

    # Both log calls stay inside the try so they run before ``finally`` clears
    # the request id; otherwise their lines would have no id.
    try:
        response = await call_next(request)
        logger.info(
            "request completed",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": _elapsed_ms(started_at),
            },
        )
    except Exception:
        logger.exception(
            "request failed",
            extra={
                "method": request.method,
                "path": request.url.path,
                "duration_ms": _elapsed_ms(started_at),
            },
        )
        raise
    finally:
        request_id_var.reset(context_token)

    response.headers[REQUEST_ID_HEADER] = request_id
    return response


def _elapsed_ms(started_at: float) -> float:
    """Milliseconds elapsed since ``started_at`` (a ``time.perf_counter`` value)."""
    return round((time.perf_counter() - started_at) * 1000, 1)
