"""FastAPI application entry point.

``create_app`` assembles the service: logging, the request middleware, error
handlers, routers and the ``lifespan`` that builds the container. The
module-level ``app`` is what ``uvicorn app.main:app`` serves. Creating it reads
and validates the settings, so an invalid configuration stops the service at
startup.
"""

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.error_handlers import register_exception_handlers
from app.api.extract import router as extract_router
from app.api.health import router as health_router
from app.api.rag import router as rag_router
from app.api.request_size_limit import RequestSizeLimitMiddleware
from app.api.viewer import router as viewer_router
from app.config import Settings
from app.container import Container, build_container
from app.logging_config import configure_logging, request_context_middleware

logger = logging.getLogger(__name__)

SERVICE_TITLE = "Document Intelligence Service"

# Room in a request body beyond the uploaded file: multipart boundaries, part
# headers and the ``names`` field. The file's own limit is enforced exactly
# when it is read.
MULTIPART_OVERHEAD_BYTES = 1024 * 1024


def create_app(
    settings: Settings | None = None,
    container_builder: Callable[[Settings], Container] = build_container,
) -> FastAPI:
    """Build and configure the FastAPI application.

    Args:
        settings: configuration to use. When omitted, it is read from the
            ``DOCINT_*`` environment variables (and ``.env``). Tests pass their
            own settings.
        container_builder: builds the shared objects at startup. Production
            uses the real one; fast tests pass a builder with fake adapters so
            they do not load the OCR engine or the NER model.

    Returns:
        The configured application. The container is built when the
        application starts (``lifespan``), not here.

    Raises:
        pydantic.ValidationError: if the settings read from the environment
            are invalid.
    """
    app_settings = settings if settings is not None else Settings()
    configure_logging(app_settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Build shared objects once at startup; runs before the first request."""
        app.state.container = container_builder(app_settings)
        logger.info("service started")
        yield
        logger.info("service stopped")

    app = FastAPI(title=SERVICE_TITLE, lifespan=lifespan)
    # The middleware added last runs first, so the request id and request log
    # also cover the requests the size limit rejects.
    app.add_middleware(
        RequestSizeLimitMiddleware,
        max_body_bytes=app_settings.max_upload_size_bytes + MULTIPART_OVERHEAD_BYTES,
    )
    app.middleware("http")(request_context_middleware)
    register_exception_handlers(app)

    app.include_router(health_router, tags=["health"])
    app.include_router(viewer_router)
    app.include_router(extract_router, prefix="/api", tags=["extraction"])
    app.include_router(rag_router, prefix="/api", tags=["rag"])
    return app


app = create_app()
