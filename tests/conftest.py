"""Shared test fixtures."""

from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.fakes import build_fake_container


@pytest.fixture
def settings() -> Settings:
    """Default settings that ignore any local ``.env`` file."""
    return Settings(_env_file=None)


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    """A fresh application built from the test settings, with fake adapters.

    The real OCR engine and NER model are only used by tests marked ``e2e``.
    """
    return create_app(settings, container_builder=build_fake_container)


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    """HTTP client for ``app``.

    Used as a context manager so the ``lifespan`` runs and the container is
    built, exactly as when the real server starts. Server errors become 500
    responses instead of being re-raised in the test, as a real client sees
    them.
    """
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client
