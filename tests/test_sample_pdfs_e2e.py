"""End-to-end OCR of the sample PDFs with the real Tesseract."""

from collections.abc import Callable
from pathlib import Path

import pytest

from app.config import Settings
from app.container import build_document_ocr
from app.domain.models import OcrPage

pytestmark = pytest.mark.e2e

SAMPLE_PDFS_DIR = Path(__file__).parent.parent / "sample_pdfs"

# (file, page count, a word expected on each page)
SAMPLES = [
    ("company_memo.pdf", 1, ["Thompson"]),
    ("meeting_minutes.pdf", 2, ["Hernandez", "Tanaka"]),
    ("research_report.pdf", 2, ["Chambers", "Kowalski"]),
]


SampleReader = Callable[[str], list[OcrPage]]


@pytest.fixture(scope="module")
def read_sample() -> SampleReader:
    """OCR a sample PDF by file name, with the service built as in production."""
    # Only the OCR service: building the whole container would also open the
    # vector store in the working directory.
    document_ocr = build_document_ocr(Settings(_env_file=None))

    def read(file_name: str) -> list[OcrPage]:
        return document_ocr.read((SAMPLE_PDFS_DIR / file_name).read_bytes())

    return read


@pytest.mark.parametrize(("file_name", "page_count", "expected_words"), SAMPLES)
def test_every_page_is_read_with_expected_words(
    read_sample: SampleReader, file_name: str, page_count: int, expected_words: list[str]
) -> None:
    pages = read_sample(file_name)

    assert [page.page_number for page in pages] == list(range(page_count))
    for page, expected_word in zip(pages, expected_words, strict=True):
        page_words = {word.text.strip(",.") for word in page.words}
        assert expected_word in page_words


@pytest.mark.parametrize(("file_name", "page_count", "expected_words"), SAMPLES)
def test_every_box_lies_inside_its_page(
    read_sample: SampleReader, file_name: str, page_count: int, expected_words: list[str]
) -> None:
    for page in read_sample(file_name):
        assert page.words
        for word in page.words:
            box = word.box_pt
            assert 0 <= box.x and box.x + box.width <= page.width_pt
            assert 0 <= box.y and box.y + box.height <= page.height_pt
