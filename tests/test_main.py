"""Tests for the application factory, its lifespan and ``GET /health``."""

from fastapi.testclient import TestClient

from app.config import Settings
from app.container import Container
from app.main import create_app


def test_health_returns_ok(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_lifespan_builds_the_container_from_the_given_settings() -> None:
    settings = Settings(_env_file=None, fuzzy_match_threshold=0.8)
    app = create_app(settings)

    with TestClient(app):
        container = app.state.container

    assert isinstance(container, Container)
    assert container.settings is settings


def test_unknown_route_returns_404(client: TestClient) -> None:
    assert client.get("/does-not-exist").status_code == 404
