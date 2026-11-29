"""``GET /health``: liveness check used by Docker and load balancers."""

from fastapi import APIRouter

from app.models.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Report that the process is up and able to answer HTTP requests.

    ``async`` on purpose: it runs on the event loop, not in the thread pool
    that document work uses, so it still answers when every pool thread is
    busy and a load balancer does not restart a service that is only loaded.
    """
    return HealthResponse(status="ok")
