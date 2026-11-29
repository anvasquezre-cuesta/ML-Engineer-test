"""Tests for the audit viewer page."""

from fastapi.testclient import TestClient


def test_viewer_page_is_served_as_html(client: TestClient) -> None:
    response = client.get("/viewer")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    page = response.text
    assert "/api/extract" in page
    assert "pdfjs-dist@" in page  # pdf.js is loaded at a pinned version.


def test_viewer_is_not_part_of_the_api_schema(client: TestClient) -> None:
    assert "/viewer" not in client.get("/openapi.json").json()["paths"]
