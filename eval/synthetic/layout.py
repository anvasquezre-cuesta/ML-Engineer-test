"""Draws a ``DocumentSpec`` as a vector PDF and computes each name's label boxes.

Every word is placed by this module, so its position is known exactly; that
is what makes the labels exact. The label box of a name follows the service's
rule (``app/services/name_locator.py``): the whole words the name touches,
one box per text line, in PDF points with the origin at the top-left corner.

The box is measured on the ink, not taken from the font: a font box spans
the font's full height (accents above, descenders below), while Tesseract
reports the box of the dark pixels. Comparing the service's ink-tight boxes
with font boxes would lower the IoU even when the service is right.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache

import numpy as np
import pymupdf

from app.domain.models import Box
from app.services.name_locator import merge_boxes
from eval.synthetic.content import (
    BODY_FONT_SIZE_PT,
    DocumentSpec,
    PageBreak,
    Paragraph,
    Section,
    Table,
    Word,
)

PAGE_WIDTH_PT = 612.0  # US Letter
PAGE_HEIGHT_PT = 792.0
MARGIN_PT = 72.0
COLUMN_GAP_PT = 24.0
# Line height as a multiple of the font size. Above the ascender-to-descender
# height of every standard font (Courier-Bold: 1.40), so the font boxes of
# two lines never overlap and each ink box only sees its own line.
LINE_SPACING = 1.45
PARAGRAPH_GAP_LINES = 0.6
CELL_PADDING_PT = 4.0
TABLE_RULE_WIDTH_PT = 0.6
# A multi-word name whose first word ends past this share of the line width
# is pushed onto two lines, so wrapped names are common enough to measure.
# Only near the end of the line, as in natural text: a line that ends early
# looks like a paragraph end to Tesseract, which then starts a new paragraph
# (measured: wrapped-name recall 0.62 when wrapping from 0.70, 0.80 from 0.85).
FORCED_WRAP_FROM = 0.85
BOLD_FONT_NAMES = {"helv": "hebo", "tiro": "tibo", "cour": "cobo"}

# Grey level (0 black, 255 white) below which a pixel counts as ink.
INK_THRESHOLD = 128
POINTS_PER_INCH = 72


@dataclass(frozen=True)
class PlacedWord:
    """A word drawn on a page.

    Attributes:
        text: the word as drawn.
        occurrence: the name occurrence it belongs to, or ``None``.
        page_number: 0-based page index.
        line_number: number of the text line in the whole document; two words
            are on the same line exactly when these are equal.
        font_box_pt: the box from the font metrics (full font height).
    """

    text: str
    occurrence: int | None
    page_number: int
    line_number: int
    font_box_pt: Box


@dataclass(frozen=True)
class OccurrenceLabel:
    """The expected result for one name occurrence.

    Attributes:
        name: the name the service should return.
        page_number: 0-based page index.
        boxes_pt: one ink box per text line the name is on, in reading order.
        tags: hard-case tags, sorted; ``wrapped`` when there are two boxes.
    """

    name: str
    page_number: int
    boxes_pt: tuple[Box, ...]
    tags: tuple[str, ...]


def starts_multi_word_name(previous: Word | None, word: Word, following: Word | None) -> bool:
    """Whether ``word`` is the first word of a name that continues after it."""
    if word.occurrence is None:
        return False
    is_first = previous is None or previous.occurrence != word.occurrence
    continues = following is not None and following.occurrence == word.occurrence
    return is_first and continues


def break_into_lines(
    words: Sequence[Word],
    width_pt: float,
    measure_pt: Callable[[str], float],
    space_pt: float,
    forced_wrap_from: float | None,
) -> list[list[Word]]:
    """Split words into lines that fit ``width_pt`` (greedy, ragged right).

    Args:
        words: the words in reading order.
        width_pt: the available line width.
        measure_pt: width of a word in points.
        space_pt: width of the space between words.
        forced_wrap_from: if set, a multi-word name whose first word ends past
            this share of the width continues on the next line.

    Returns:
        The lines; a word wider than the line gets a line of its own.
    """
    lines: list[list[Word]] = []
    line: list[Word] = []
    line_width_pt = 0.0
    for index, word in enumerate(words):
        word_width_pt = measure_pt(word.text)
        width_with_word_pt = line_width_pt + space_pt + word_width_pt if line else word_width_pt
        if line and width_with_word_pt > width_pt:
            lines.append(line)
            line = []
            width_with_word_pt = word_width_pt
        line.append(word)
        line_width_pt = width_with_word_pt

        previous = words[index - 1] if index > 0 else None
        following = words[index + 1] if index + 1 < len(words) else None
        should_force_wrap = (
            forced_wrap_from is not None
            and starts_multi_word_name(previous, word, following)
            and line_width_pt >= forced_wrap_from * width_pt
        )
        if should_force_wrap:
            lines.append(line)
            line = []
            line_width_pt = 0.0
    if line:
        lines.append(line)
    return lines


def name_continues_on_next_line(line: Sequence[Word], next_line: Sequence[Word] | None) -> bool:
    """Whether the last word of ``line`` and the first of ``next_line`` are one name."""
    if next_line is None:
        return False
    last_occurrence = line[-1].occurrence
    return last_occurrence is not None and next_line[0].occurrence == last_occurrence


@cache
def standard_font(font_name: str) -> pymupdf.Font:
    """Load a standard PDF font once (layout measures thousands of words)."""
    return pymupdf.Font(font_name)


@dataclass(frozen=True)
class FontStyle:
    """A standard PDF font at one size, with the measurements layout needs."""

    font_name: str
    size_pt: float

    @property
    def ascender_pt(self) -> float:
        """Height above the baseline reserved by the font."""
        return standard_font(self.font_name).ascender * self.size_pt

    @property
    def descender_pt(self) -> float:
        """Depth below the baseline reserved by the font (a positive number)."""
        return -standard_font(self.font_name).descender * self.size_pt

    @property
    def line_height_pt(self) -> float:
        """Distance between the tops of two consecutive lines."""
        return LINE_SPACING * self.size_pt

    def measure_pt(self, text: str) -> float:
        """Width of ``text`` in points.

        Uses ``Font.text_length``: the module-level ``pymupdf.get_text_length``
        counts non-ASCII letters ("á", "ü") as zero width with these fonts, so
        accented words would overlap the next word.
        """
        return standard_font(self.font_name).text_length(text, fontsize=self.size_pt)


class DocumentWriter:
    """Lays out and draws one document, recording where every word went."""

    def __init__(self, spec: DocumentSpec) -> None:
        """Prepare an empty PDF for ``spec``; call ``write`` to draw it."""
        self._spec = spec
        self._pdf = pymupdf.open()
        self._words: list[PlacedWord] = []
        self._line_count = 0
        self._page: pymupdf.Page | None = None
        self._top_pt = MARGIN_PT  # where the next line starts
        self._text_width_pt = PAGE_WIDTH_PT - 2 * MARGIN_PT
        self._bottom_limit_pt = PAGE_HEIGHT_PT - MARGIN_PT

    def write(self) -> tuple[pymupdf.Document, list[PlacedWord]]:
        """Draw every section and return the vector PDF and the placed words."""
        self._start_page()
        for section in self._spec.sections:
            self._write_section(section)
        return self._pdf, self._words

    @property
    def _page_number(self) -> int:
        return len(self._pdf) - 1

    def _start_page(self) -> None:
        self._page = self._pdf.new_page(width=PAGE_WIDTH_PT, height=PAGE_HEIGHT_PT)
        self._top_pt = MARGIN_PT

    def _style(self, paragraph_size_pt: float, bold: bool) -> FontStyle:
        font_name = BOLD_FONT_NAMES[self._spec.font_name] if bold else self._spec.font_name
        return FontStyle(font_name, paragraph_size_pt)

    def _write_section(self, section: Section) -> None:
        """Flow the blocks of one section down its columns, then across pages."""
        column_width_pt = (
            self._text_width_pt - COLUMN_GAP_PT * (section.column_count - 1)
        ) / section.column_count
        column_lefts_pt = [
            MARGIN_PT + index * (column_width_pt + COLUMN_GAP_PT)
            for index in range(section.column_count)
        ]
        column_index = 0
        section_top_pt = self._top_pt
        lowest_top_pt = self._top_pt  # the section ends below its longest column

        for block in section.blocks:
            if isinstance(block, PageBreak):
                self._start_page()
                column_index, section_top_pt, lowest_top_pt = 0, self._top_pt, self._top_pt
                continue
            if isinstance(block, Table):
                if section.column_count != 1:
                    raise ValueError("tables are only supported in one-column sections")
                self._write_table(block)
                lowest_top_pt = self._top_pt
                continue

            style = self._style(block.font_size_pt, block.bold)
            lines = self._break_paragraph(block, column_width_pt, style)
            for line_index, line in enumerate(lines):
                next_line = lines[line_index + 1] if line_index + 1 < len(lines) else None
                # A wrapped name keeps its two lines in the same column.
                lines_needed = 2 if name_continues_on_next_line(line, next_line) else 1
                if self._top_pt + lines_needed * style.line_height_pt > self._bottom_limit_pt:
                    if column_index + 1 < section.column_count:
                        column_index += 1
                        self._top_pt = section_top_pt
                    else:
                        self._start_page()
                        column_index, section_top_pt, lowest_top_pt = 0, self._top_pt, self._top_pt
                self._draw_line(line, column_lefts_pt[column_index], self._top_pt, style)
                self._top_pt += style.line_height_pt
                lowest_top_pt = max(lowest_top_pt, self._top_pt)
            self._top_pt += PARAGRAPH_GAP_LINES * style.line_height_pt
            lowest_top_pt = max(lowest_top_pt, self._top_pt)

        self._top_pt = lowest_top_pt

    def _break_paragraph(
        self, paragraph: Paragraph, width_pt: float, style: FontStyle
    ) -> list[list[Word]]:
        forced_wrap_from = FORCED_WRAP_FROM if paragraph.allow_forced_wrap else None
        return break_into_lines(
            paragraph.words, width_pt, style.measure_pt, style.measure_pt(" "), forced_wrap_from
        )

    def _write_table(self, table: Table) -> None:
        """Draw a ruled table; a row that does not fit starts a new page."""
        column_widths_pt = [fraction * self._text_width_pt for fraction in table.column_fractions]
        for row_index, row in enumerate(table.rows):
            style = self._style(BODY_FONT_SIZE_PT, bold=row_index == 0)
            cell_lines = [
                break_into_lines(
                    cell,
                    width_pt - 2 * CELL_PADDING_PT,
                    style.measure_pt,
                    style.measure_pt(" "),
                    forced_wrap_from=None,
                )
                for cell, width_pt in zip(row, column_widths_pt, strict=True)
            ]
            line_count = max(len(lines) for lines in cell_lines)
            row_height_pt = line_count * style.line_height_pt + 2 * CELL_PADDING_PT
            if self._top_pt + row_height_pt > self._bottom_limit_pt:
                self._start_page()

            cell_left_pt = MARGIN_PT
            for lines, width_pt in zip(cell_lines, column_widths_pt, strict=True):
                cell_rect = pymupdf.Rect(
                    cell_left_pt,
                    self._top_pt,
                    cell_left_pt + width_pt,
                    self._top_pt + row_height_pt,
                )
                self._current_page().draw_rect(cell_rect, width=TABLE_RULE_WIDTH_PT)
                for line_index, line in enumerate(lines):
                    line_top_pt = self._top_pt + CELL_PADDING_PT + line_index * style.line_height_pt
                    self._draw_line(line, cell_left_pt + CELL_PADDING_PT, line_top_pt, style)
                cell_left_pt += width_pt
            self._top_pt += row_height_pt
        body_style = self._style(BODY_FONT_SIZE_PT, bold=False)
        self._top_pt += PARAGRAPH_GAP_LINES * body_style.line_height_pt

    def _current_page(self) -> pymupdf.Page:
        if self._page is None:
            raise RuntimeError("no page started")
        return self._page

    def _draw_line(
        self, line: Sequence[Word], left_pt: float, top_pt: float, style: FontStyle
    ) -> None:
        """Draw one line of words and record each word's font box."""
        baseline_pt = top_pt + style.ascender_pt
        space_pt = style.measure_pt(" ")
        x_pt = left_pt
        for word in line:
            self._current_page().insert_text(
                (x_pt, baseline_pt), word.text, fontname=style.font_name, fontsize=style.size_pt
            )
            word_width_pt = style.measure_pt(word.text)
            font_box = Box(
                x=x_pt,
                y=baseline_pt - style.ascender_pt,
                width=word_width_pt,
                height=style.ascender_pt + style.descender_pt,
            )
            self._words.append(
                PlacedWord(
                    word.text, word.occurrence, self._page_number, self._line_count, font_box
                )
            )
            x_pt += word_width_pt + space_pt
        self._line_count += 1


def render_grayscale(page: pymupdf.Page, dpi: int) -> np.ndarray:
    """Render a page to a 2-D array of grey levels (0 black, 255 white)."""
    pixmap = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
    rows = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.stride)
    return rows[:, : pixmap.width]


def ink_box(gray_pixels: np.ndarray, box_pt: Box, pixels_per_pt: float) -> Box | None:
    """Return the box of the dark pixels inside ``box_pt``, in points.

    Args:
        gray_pixels: the page rendered with ``render_grayscale``.
        box_pt: where to look, in points.
        pixels_per_pt: render resolution divided by 72.

    Returns:
        The tight box around the ink, or ``None`` if the area has no ink.
    """
    left_px = max(int(np.floor(box_pt.x * pixels_per_pt)), 0)
    top_px = max(int(np.floor(box_pt.y * pixels_per_pt)), 0)
    right_px = int(np.ceil((box_pt.x + box_pt.width) * pixels_per_pt))
    bottom_px = int(np.ceil((box_pt.y + box_pt.height) * pixels_per_pt))
    is_ink = gray_pixels[top_px:bottom_px, left_px:right_px] < INK_THRESHOLD

    ink_rows = np.flatnonzero(is_ink.any(axis=1))
    ink_columns = np.flatnonzero(is_ink.any(axis=0))
    if ink_rows.size == 0:
        return None
    return Box(
        x=(left_px + ink_columns[0]) / pixels_per_pt,
        y=(top_px + ink_rows[0]) / pixels_per_pt,
        width=(ink_columns[-1] + 1 - ink_columns[0]) / pixels_per_pt,
        height=(ink_rows[-1] + 1 - ink_rows[0]) / pixels_per_pt,
    )


def label_occurrences(
    spec: DocumentSpec, pdf: pymupdf.Document, words: Sequence[PlacedWord], ink_dpi: int
) -> list[OccurrenceLabel]:
    """Build the label of every name occurrence from the drawn vector PDF.

    Args:
        spec: the document that was drawn (for names and tags).
        pdf: the vector PDF written by ``DocumentWriter``.
        words: the placed words returned with it.
        ink_dpi: resolution used to measure the ink; higher is more precise.

    Returns:
        One label per occurrence, in the order of ``spec.occurrences``.

    Raises:
        ValueError: if a name has no ink or is split across pages (a layout bug).
    """
    pixels_per_pt = ink_dpi / POINTS_PER_INCH
    pages = [render_grayscale(page, ink_dpi) for page in pdf]

    words_by_occurrence: dict[int, list[PlacedWord]] = {}
    for word in words:
        if word.occurrence is not None:
            words_by_occurrence.setdefault(word.occurrence, []).append(word)

    labels: list[OccurrenceLabel] = []
    for occurrence_index, occurrence in enumerate(spec.occurrences):
        occurrence_words = words_by_occurrence[occurrence_index]
        page_numbers = {word.page_number for word in occurrence_words}
        if len(page_numbers) != 1:
            raise ValueError(f"{occurrence.name!r} is split across pages {sorted(page_numbers)}")
        page_number = page_numbers.pop()

        # dict keeps insertion order, so the lines come out in reading order.
        ink_boxes_by_line: dict[int, list[Box]] = {}
        for word in occurrence_words:
            word_ink = ink_box(pages[page_number], word.font_box_pt, pixels_per_pt)
            if word_ink is None:
                raise ValueError(f"no ink found for {word.text!r} of {occurrence.name!r}")
            ink_boxes_by_line.setdefault(word.line_number, []).append(word_ink)

        line_boxes = tuple(merge_boxes(boxes) for boxes in ink_boxes_by_line.values())
        tags = set(occurrence.tags)
        if len(line_boxes) > 1:
            tags.add("wrapped")
        labels.append(
            OccurrenceLabel(
                name=occurrence.name,
                page_number=page_number,
                boxes_pt=line_boxes,
                tags=tuple(sorted(tags)),
            )
        )
    return labels
