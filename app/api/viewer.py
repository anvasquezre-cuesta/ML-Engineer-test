"""``GET /viewer``: the audit viewer page.

A single self-contained HTML page (vanilla JavaScript and pdf.js) that sends
a PDF to ``POST /api/extract`` and draws the returned boxes over the rendered
pages, so a reviewer can confirm each name is where the API says it is.
"""

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

router = APIRouter()

VIEWER_PAGE_PATH = Path(__file__).resolve().parent.parent / "static" / "viewer.html"


@router.get("/viewer", include_in_schema=False)
def viewer() -> FileResponse:
    """Serve the audit viewer page."""
    return FileResponse(VIEWER_PAGE_PATH, media_type="text/html")
