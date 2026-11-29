"""Tests for the application factory, its lifespan and ``GET /health``."""

from fastapi.testclient import TestClient

from app.config import Settings
from app.container import Container
from app.main import create_app
from tests.fakes import build_fake_container


def test_health_returns_ok(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_lifespan_builds_the_container_once_from_the_given_settings() -> None:
    settings = Settings(_env_file=None, fuzzy_match_threshold=0.8)
    settings_received: list[Settings] = []

    def recording_builder(builder_settings: Settings) -> Container:
        settings_received.append(builder_settings)
        return build_fake_container(builder_settings)

    app = create_app(settings, container_builder=recording_builder)
    assert settings_received == []  # Nothing is built until the app starts.

    with TestClient(app) as client:
        client.get("/health")
        client.get("/health")

    assert settings_received == [settings]
    assert app.state.container.settings is settings


def test_unknown_route_returns_404(client: TestClient) -> None:
    assert client.get("/does-not-exist").status_code == 404
