"""Unit tests for ``RequestSizeLimitMiddleware``, called directly as ASGI."""

import json

import pytest

from app.api.request_size_limit import RequestSizeLimitMiddleware

MAX_BODY_BYTES = 100


async def downstream_app(scope, receive, send) -> None:
    """Stands for the real application: always answers 200."""
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"reached the app"})


async def call_middleware(headers: list[tuple[bytes, bytes]]) -> tuple[int, bytes]:
    """Send a POST with ``headers`` through the middleware; return status and body."""
    scope = {"type": "http", "method": "POST", "path": "/api/extract", "headers": headers}
    sent: list[dict] = []

    async def receive() -> dict:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict) -> None:
        sent.append(message)

    middleware = RequestSizeLimitMiddleware(downstream_app, max_body_bytes=MAX_BODY_BYTES)
    await middleware(scope, receive, send)

    status_code = sent[0]["status"]
    body = b"".join(message.get("body", b"") for message in sent[1:])
    return status_code, body


@pytest.mark.parametrize(
    ("headers", "expected_status"),
    [
        ([(b"content-length", b"100")], 200),
        ([(b"content-length", b"101")], 413),
        ([(b"content-length", b"abc")], 400),
        ([(b"transfer-encoding", b"chunked")], 411),
        ([], 200),
    ],
    ids=["at-limit", "over-limit", "malformed", "chunked", "no-body"],
)
@pytest.mark.asyncio
async def test_decision_is_taken_from_the_headers(
    headers: list[tuple[bytes, bytes]], expected_status: int
) -> None:
    status_code, body = await call_middleware(headers)

    assert status_code == expected_status
    if expected_status != 200:
        assert "detail" in json.loads(body)
