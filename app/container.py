"""Composition root: the one place where the service's objects are built.

``build_container`` runs once per process, from the application's
``lifespan``. Heavy objects (OCR engine, NER and embedding models, vector
store, LLM client) will be created here and shared by every request, instead
of being loaded per request or kept in module-level globals. Routers receive
them through FastAPI dependencies, and tests can replace them with
``app.dependency_overrides``.
"""

from dataclasses import dataclass

from app.config import Settings


@dataclass(frozen=True)
class Container:
    """Everything the routers need, built once at startup.

    Attributes:
        settings: the validated service configuration.
    """

    settings: Settings


def build_container(settings: Settings) -> Container:
    """Build the container from validated settings.

    Args:
        settings: the configuration every component is built from.

    Returns:
        A container ready to be stored in ``app.state``.
    """
    return Container(settings=settings)
