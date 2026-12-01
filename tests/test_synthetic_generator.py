"""Tests for the synthetic scanned-PDF generator in ``eval/synthetic/``.

Names come from a fixed list instead of Faker, so these run without the
``eval`` dependency group.
"""

import itertools
import json
import random
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from PIL import Image

from app.domain.models import Box
from eval.synthetic.content import (
    BODY_FONT_SIZE_PT,
    ContentBuilder,
    DocumentSpec,
    Occurrence,
    Paragraph,
    Section,
    Word,
)
from eval.synthetic.generate import document_plan, generate_dataset
from eval.synthetic.layout import (
    FORCED_WRAP_FROM,
    MARGIN_PT,
    PAGE_WIDTH_PT,
    DocumentWriter,
    FontStyle,
    break_into_lines,
    ink_box,
    label_occurrences,
)
from eval.synthetic.names import NamePool, PersonName, is_drawable, name_tags
from eval.synthetic.scan import DEGRADATIONS, degrade, scan_document

INK_DPI = 300


class ListNameSource:
    """A name source that cycles through fixed lists."""

    def __init__(self, first_names: list[str], last_names: list[str]) -> None:
        self._first_names = itertools.cycle(first_names)
        self._last_names = itertools.cycle(last_names)

    def first_name(self) -> str:
        return next(self._first_names)

    def last_name(self) -> str:
        return next(self._last_names)


class AlwaysYes(random.Random):
    """A random generator whose ``random()`` is always 0: every chance happens."""

    def random(self) -> float:
        return 0.0


def make_pool(seed: int = 1) -> NamePool:
    source = ListNameSource(["Ana", "Jonas", "Chloé"], ["Ruiz", "Becker", "Martin"])
    return NamePool([source], random.Random(seed))


def write_document(paragraphs: list[Paragraph], occurrences: list[str]) -> DocumentSpec:
    """A one-section Helvetica document whose occurrences have no tags."""
    return DocumentSpec(
        template="test",
        font_name="helv",
        sections=(Section(1, tuple(paragraphs)),),
        occurrences=tuple(Occurrence(name, frozenset()) for name in occurrences),
    )


# --- names --------------------------------------------------------------------


def test_name_tags_detect_each_hard_case() -> None:
    assert name_tags("José", "Ruiz") == {"accent"}
    assert name_tags("Ana", "Gil-Pérez") == {"accent", "hyphenated"}
    assert name_tags("Liam", "O'Brien") == {"apostrophe"}
    assert name_tags("Grace", "Park") == {"common_word_surname"}
    assert name_tags("Sven", "van der Berg") == {"multi_word_surname"}
    assert name_tags("Mary", "Smith") == frozenset()


def test_only_latin1_names_are_drawable() -> None:
    assert is_drawable("Søren Müller")
    assert not is_drawable("Łukasz Wójcik")


def test_pool_skips_names_the_fonts_cannot_draw() -> None:
    source = ListNameSource(["Łukasz", "Ana"], ["Ruiz"])
    pool = NamePool([source], random.Random(1))

    assert pool.draw().text.startswith("Ana ")


def test_pool_gives_the_same_names_for_the_same_seed() -> None:
    first_pool = make_pool(seed=5)
    second_pool = make_pool(seed=5)

    first_names = [first_pool.draw() for _ in range(10)]
    second_names = [second_pool.draw() for _ in range(10)]

    assert first_names == second_names


# --- content ------------------------------------------------------------------


def test_name_slots_keep_glued_punctuation_and_record_the_label() -> None:
    content = ContentBuilder(make_pool(), random.Random(1))
    people = [PersonName("Ana Ruiz", frozenset()), PersonName("Jonas Becker", frozenset())]

    words = content.words("(@0) met @1's team.", people=people, allow_title=False)

    assert [word.text for word in words] == ["(Ana", "Ruiz)", "met", "Jonas", "Becker's", "team."]
    assert [word.occurrence for word in words] == [0, 0, None, 1, 1, None]
    assert [occurrence.name for occurrence in content.occurrences] == ["Ana Ruiz", "Jonas Becker"]
    assert content.occurrences[1].tags == {"possessive"}


def test_a_title_is_its_own_word_outside_the_name() -> None:
    content = ContentBuilder(make_pool(), AlwaysYes(1))

    words = content.words("Ask @0.", people=[PersonName("Ana Ruiz", frozenset())])

    assert words[1].occurrence is None  # the title
    assert [word.occurrence for word in words[2:]] == [0, 0]
    assert content.occurrences[0].name == "Ana Ruiz"
    assert "title" in content.occurrences[0].tags


# --- layout -------------------------------------------------------------------


def letters(text: str) -> float:
    """Measure a word as one point per character."""
    return float(len(text))


def test_lines_wrap_when_the_next_word_does_not_fit() -> None:
    words = [Word("aaaa"), Word("bbbb"), Word("cccc")]

    lines = break_into_lines(words, 10, letters, space_pt=1, forced_wrap_from=None)

    assert [[word.text for word in line] for line in lines] == [["aaaa", "bbbb"], ["cccc"]]


def test_a_name_starting_late_in_the_line_is_pushed_onto_two_lines() -> None:
    words = [Word("xxxxxxx"), Word("Ana", 0), Word("Ruiz", 0)]

    lines = break_into_lines(words, 20, letters, space_pt=1, forced_wrap_from=0.5)

    assert [[word.text for word in line] for line in lines] == [["xxxxxxx", "Ana"], ["Ruiz"]]


def test_no_forced_wrap_when_it_is_off() -> None:
    words = [Word("xxxxxxx"), Word("Ana", 0), Word("Ruiz", 0)]

    lines = break_into_lines(words, 20, letters, space_pt=1, forced_wrap_from=None)

    assert len(lines) == 1


def test_label_boxes_hold_exactly_the_name_words() -> None:
    # "Ruiz," belongs to the name: whole words are boxed, comma included.
    paragraph = Paragraph(
        (Word("Ask"), Word("Dr."), Word("Ana", 0), Word("Ruiz,", 0), Word("please."))
    )
    spec = write_document([paragraph], ["Ana Ruiz"])

    pdf, placed_words = DocumentWriter(spec).write()
    [label] = label_occurrences(spec, pdf, placed_words, INK_DPI)

    [box] = label.boxes_pt
    words_inside = [
        word[4]
        for word in pdf[0].get_text("words")
        if box.x <= (word[0] + word[2]) / 2 <= box.x + box.width
        and box.y <= (word[1] + word[3]) / 2 <= box.y + box.height
    ]
    assert words_inside == ["Ana", "Ruiz,"]
    assert label.name == "Ana Ruiz"
    assert label.page_number == 0


def test_ink_box_is_tighter_than_the_font_box() -> None:
    spec = write_document([Paragraph((Word("Ana", 0), Word("Ruiz", 0)))], ["Ana Ruiz"])
    pdf, placed_words = DocumentWriter(spec).write()

    [label] = label_occurrences(spec, pdf, placed_words, INK_DPI)

    [ink] = label.boxes_pt
    font_top = min(word.font_box_pt.y for word in placed_words)
    font_bottom = max(word.font_box_pt.y + word.font_box_pt.height for word in placed_words)
    assert font_top < ink.y
    assert ink.y + ink.height < font_bottom


def test_a_wrapped_name_gets_one_box_per_line_and_the_wrapped_tag() -> None:
    # Fill the line until "Ana" ends past the forced-wrap point but "Ana Ruiz" still fits.
    style = FontStyle("helv", BODY_FONT_SIZE_PT)
    line_width_pt = PAGE_WIDTH_PT - 2 * MARGIN_PT
    filler: list[Word] = []
    while (
        style.measure_pt(" ".join([word.text for word in filler] + ["Ana"]))
        < FORCED_WRAP_FROM * line_width_pt
    ):
        filler.append(Word("word"))
    paragraph = Paragraph(tuple(filler) + (Word("Ana", 0), Word("Ruiz", 0)))
    spec = write_document([paragraph], ["Ana Ruiz"])
    pdf, placed_words = DocumentWriter(spec).write()

    [label] = label_occurrences(spec, pdf, placed_words, INK_DPI)

    assert len(label.boxes_pt) == 2
    first_line, second_line = label.boxes_pt
    assert second_line.y > first_line.y + first_line.height
    assert "wrapped" in label.tags


def test_ink_box_is_none_where_there_is_no_ink() -> None:
    white_page = np.full((100, 100), 255, dtype=np.uint8)

    assert ink_box(white_page, Box(10, 10, 20, 20), pixels_per_pt=1.0) is None


# --- scan ---------------------------------------------------------------------


def test_clean_level_leaves_the_page_unchanged() -> None:
    page = Image.fromarray(np.tile(np.arange(256, dtype=np.uint8), (4, 1)), mode="L")

    cleaned = degrade(page, DEGRADATIONS["clean"], np.random.default_rng(0))

    assert np.array_equal(np.asarray(cleaned), np.asarray(page))


def test_strong_level_changes_the_page_the_same_way_for_a_seed() -> None:
    page = Image.new("L", (50, 50), color=255)

    first = degrade(page, DEGRADATIONS["strong"], np.random.default_rng(3))
    second = degrade(page, DEGRADATIONS["strong"], np.random.default_rng(3))

    assert np.array_equal(np.asarray(first), np.asarray(second))
    assert not np.array_equal(np.asarray(first), np.asarray(page))


def test_scanned_pdf_keeps_page_sizes_and_has_no_text_layer() -> None:
    spec = write_document([Paragraph((Word("Ana", 0), Word("Ruiz", 0)))], ["Ana Ruiz"])
    vector_pdf, _ = DocumentWriter(spec).write()

    scanned_bytes = scan_document(vector_pdf, 72, DEGRADATIONS["strong"], np.random.default_rng(0))

    with pymupdf.open(stream=scanned_bytes, filetype="pdf") as scanned:
        assert [page.rect for page in scanned] == [page.rect for page in vector_pdf]
        assert scanned[0].get_text().strip() == ""


# --- generate -----------------------------------------------------------------


def test_documents_cycle_through_every_template_and_level() -> None:
    plans = [document_plan(index) for index in range(12)]

    assert len(set(plans)) == 12


def test_dataset_is_the_same_for_the_same_seed(tmp_path: Path) -> None:
    def generate(folder: Path) -> dict:
        source = ListNameSource(["Ana", "Jonas", "Chloé"], ["Ruiz", "Becker", "Martin"])
        labels_path = generate_dataset(
            seed=7, document_count=4, output_dir=folder, name_sources=[source]
        )
        return json.loads(labels_path.read_text(encoding="utf-8"))

    first = generate(tmp_path / "first")
    second = generate(tmp_path / "second")

    assert first == second
    assert [document["template"] for document in first["documents"]] == [
        "memo",
        "minutes",
        "form",
        "report",
    ]
    for document in first["documents"]:
        assert (tmp_path / "first" / document["file"]).exists()
        assert document["occurrences"]


@pytest.mark.parametrize("level", list(DEGRADATIONS))
def test_every_level_is_valid(level: str) -> None:
    degradation = DEGRADATIONS[level]

    assert 0 <= degradation.darkest < degradation.lightest <= 255
