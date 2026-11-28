"""``GET /health``: liveness check used by Docker and load balancers."""

from fastapi import APIRouter

from app.models.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Report that the process is up and able to answer HTTP requests."""
    return HealthResponse(status="ok")
