"""Rejects oversized request bodies before they are received.

Starlette reads the whole multipart body before the route runs, spooling
large uploads to a temporary file on disk. Checking the file size inside the
route therefore protects memory, but a 5 GB upload would still be fully
received and written to disk first.

This middleware decides from the headers, before any of the body is read:

- ``Content-Length`` over the limit → 413. The server reads at most the
  declared number of bytes, so the declared length is a real upper bound.
- A body without ``Content-Length`` (``Transfer-Encoding: chunked``) has no
  upper bound → 411 Length Required. Browsers, curl and HTTP libraries send
  ``Content-Length`` for uploads.
- A malformed ``Content-Length`` → 400.

It is a plain ASGI middleware (a class wrapping the app) rather than a
``@app.middleware("http")`` function, because it must answer before the body
is touched.
"""

from fastapi import status
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send


class RequestSizeLimitMiddleware:
    """Answers 413, 411 or 400 for requests whose body could exceed the limit."""

    def __init__(self, app: ASGIApp, max_body_bytes: int) -> None:
        """Wrap ``app``.

        Args:
            app: the next ASGI application in the chain.
            max_body_bytes: the largest request body accepted, in bytes.
        """
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Check the headers of an HTTP request, then pass it on or reject it."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        rejection = self._rejection_for(scope)
        if rejection is not None:
            await rejection(scope, receive, send)
            return

        await self.app(scope, receive, send)

    def _rejection_for(self, scope: Scope) -> JSONResponse | None:
        """Return the error response for this request, or ``None`` to accept it."""
        headers = dict(scope["headers"])
        content_length = headers.get(b"content-length")
        transfer_encoding = headers.get(b"transfer-encoding", b"").lower()

        if content_length is None:
            if b"chunked" in transfer_encoding:
                return _error(
                    status.HTTP_411_LENGTH_REQUIRED,
                    "Requests with a body must send a Content-Length header",
                )
            return None  # No body.

        try:
            declared_bytes = int(content_length)
        except ValueError:
            return _error(status.HTTP_400_BAD_REQUEST, "Invalid Content-Length header")

        if declared_bytes > self.max_body_bytes:
            return _error(
                status.HTTP_413_CONTENT_TOO_LARGE,
                f"The request body is larger than the {self.max_body_bytes} byte limit",
            )
        return None


def _error(status_code: int, message: str) -> JSONResponse:
    """An error response with FastAPI's error shape."""
    return JSONResponse(status_code=status_code, content={"detail": message})
