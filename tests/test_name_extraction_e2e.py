"""End-to-end name extraction with the real Tesseract and spaCy model.

Slow: loads the NER model (~3 GB of memory with ``en_core_web_trf``).
"""

from collections import Counter
from pathlib import Path

import pytest

from app.config import Settings
from app.container import Container, build_container
from app.domain.models import LocatedName
from app.services.name_matching import match_names
from tests.pdf_builders import make_scanned_pdf
from tests.sample_name_labels import SAMPLE_NAME_LABELS

pytestmark = pytest.mark.e2e

SAMPLE_PDFS_DIR = Path(__file__).parent.parent / "sample_pdfs"
SAMPLE_FILES = sorted({file_name for file_name, _ in SAMPLE_NAME_LABELS})


@pytest.fixture(scope="module")
def container(tmp_path_factory: pytest.TempPathFactory) -> Container:
    """The production container, built once for this module.

    Its vector store lives in a temporary folder, so the test never depends
    on, or writes to, the working directory's data.
    """
    vector_store_path = tmp_path_factory.mktemp("chroma")
    return build_container(Settings(_env_file=None, vector_store_path=vector_store_path))


@pytest.fixture(scope="module")
def names_by_file(container: Container) -> dict[str, list[LocatedName]]:
    """Every sample PDF run through OCR and name extraction."""
    names = {}
    for file_name in SAMPLE_FILES:
        pages = container.document_ocr.read((SAMPLE_PDFS_DIR / file_name).read_bytes())
        names[file_name] = container.name_extractor.extract(pages)
    return names


def count_occurrences(located_names: list[LocatedName], page_number: int) -> Counter[str]:
    """Count name occurrences on a page; the segments of a wrapped name count once."""
    occurrences = {
        (name.name, name.span) for name in located_names if name.page_number == page_number
    }
    return Counter(name for name, _ in occurrences)


@pytest.mark.parametrize(("file_name", "page_number"), sorted(SAMPLE_NAME_LABELS))
def test_every_labelled_name_is_found_on_its_page(
    names_by_file: dict[str, list[LocatedName]], file_name: str, page_number: int
) -> None:
    found = count_occurrences(names_by_file[file_name], page_number)

    assert found == Counter(SAMPLE_NAME_LABELS[(file_name, page_number)])


def test_all_55_labelled_occurrences_are_found(
    names_by_file: dict[str, list[LocatedName]],
) -> None:
    total_found = sum(
        count_occurrences(names_by_file[file_name], page_number).total()
        for file_name, page_number in SAMPLE_NAME_LABELS
    )

    assert total_found == 55


def test_every_name_box_lies_inside_the_page(
    names_by_file: dict[str, list[LocatedName]],
) -> None:
    letter_width_pt, letter_height_pt = 612, 792
    for located_names in names_by_file.values():
        for name in located_names:
            box = name.box_pt
            assert 0 <= box.x and box.x + box.width <= letter_width_pt
            assert 0 <= box.y and box.y + box.height <= letter_height_pt
            # A name on one line is a few words wide and one line tall.
            assert 0 < box.height < 30


# Each sentence wraps a person name across two lines (the "\n").
WRAPPED_NAME_PARAGRAPHS = {
    "Margaret Thompson": "The quarterly budget was presented to the board by Margaret\n"
    "Thompson and approved unanimously.",
    "Yuki Tanaka": "The machine learning team, led by Dr. Yuki\n"
    "Tanaka, reached the milestone this quarter.",
    "Elizabeth Park": "After a long discussion about the audit findings, Elizabeth\n"
    "Park proposed a new review process.",
    "Robert Chen": "The new platform will be led by Robert\n"
    "Chen, who joins from the infrastructure team.",
    "Fatima Al-Rashidi": "Our keynote speaker at the annual conference is Dr. Fatima\n"
    "Al-Rashidi from the research division.",
}


def test_names_wrapped_across_lines_are_found_with_one_box_per_line(
    container: Container,
) -> None:
    scanned_pdf = make_scanned_pdf(list(WRAPPED_NAME_PARAGRAPHS.values()))

    pages = container.document_ocr.read(scanned_pdf)
    located_names = container.name_extractor.extract(pages)

    segments_per_name = Counter(name.name for name in located_names)
    assert segments_per_name == {name: 2 for name in WRAPPED_NAME_PARAGRAPHS}
    for name in WRAPPED_NAME_PARAGRAPHS:
        first_line, second_line = [found.box_pt for found in located_names if found.name == name]
        # The second part starts the next line: lower on the page, at the left margin.
        assert second_line.y > first_line.y
        assert second_line.x < first_line.x


def test_extracted_names_match_requested_variants(
    names_by_file: dict[str, list[LocatedName]],
) -> None:
    extracted = [name.name for name in names_by_file["meeting_minutes.pdf"]]
    requested = [
        "Thomas Müller",  # accent the OCR text does not have
        "KEVIN OBRIEN",  # case and missing apostrophe
        "Elisabeth Park",  # one letter different (0.93)
        "Jennifer Li",  # a different person that still scores 0.96 (known limitation)
        "Catherine Smith",  # shares only a first name
    ]

    matches = match_names(extracted, requested, threshold=0.90)

    matched_pairs = {(m.extracted_name, m.requested_name) for m in matches}
    assert matched_pairs == {
        ("Thomas Muller", "Thomas Müller"),
        ("Kevin O'Brien", "KEVIN OBRIEN"),
        ("Elizabeth Park", "Elisabeth Park"),
        ("Jennifer Liu", "Jennifer Li"),
    }
    # Names repeated in the document are reported once.
    assert len(matches) == len(matched_pairs)
