"""Builds a page's text from its OCR words, remembering where each word is.

The NER model needs plain text; locating a name needs the boxes of the words
it covers. Building the text ourselves from the OCR words gives both: while
joining the words we record the character range of each one, so any range
the NER returns maps back to exact OCR words.

How words are joined matters to the NER:

- Words on the same line, and lines of the same Tesseract paragraph, are
  joined by a space. A line break inside a paragraph only reflects the page
  width; keeping it as a newline split names wrapped at a line end.
  *Measured* with ``en_core_web_trf``: 1 of 5 wrapped names found with a
  newline, 5 of 5 with a space.
- Different paragraphs are joined by a newline. A paragraph break is
  structure (a heading, a list item); joining it with a space lets a model
  merge a name with the first word of the next paragraph
  (``Anna Kowalski Notable``). *Measured* with ``en_core_web_sm``: F1 0.93
  with newlines, 0.85 with everything on one line.
"""

from collections.abc import Sequence

from app.domain.models import CharSpan, LineId, PageText, PageWord

WORD_SEPARATOR = " "
PARAGRAPH_SEPARATOR = "\n"


def same_paragraph(first: LineId, second: LineId) -> bool:
    """Whether two lines belong to the same Tesseract paragraph.

    Paragraph numbers restart in every block, so both numbers are compared.
    """
    return (first.block, first.paragraph) == (second.block, second.paragraph)


def build_page_text(words: Sequence[PageWord]) -> PageText:
    """Join the words of one page into text, recording each word's range.

    Args:
        words: the page's words in reading order, as returned by the OCR.

    Returns:
        The text and, for each word in ``words`` (same order), the range it
        occupies in that text, so ``text[span.start:span.end] == word.text``.
    """
    text_parts: list[str] = []
    word_spans: list[CharSpan] = []
    position = 0
    previous_line_id: LineId | None = None

    for word in words:
        if previous_line_id is not None:
            if same_paragraph(word.line_id, previous_line_id):
                separator = WORD_SEPARATOR
            else:
                separator = PARAGRAPH_SEPARATOR
            text_parts.append(separator)
            position += len(separator)

        word_start = position
        text_parts.append(word.text)
        position += len(word.text)
        word_spans.append(CharSpan(start=word_start, end=position))
        previous_line_id = word.line_id

    return PageText(text="".join(text_parts), word_spans=tuple(word_spans))
