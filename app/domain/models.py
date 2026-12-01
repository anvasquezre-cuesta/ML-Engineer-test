"""Internal data types shared by the services and adapters.

These are plain dataclasses, separate from the HTTP contract in
``app/models/schemas.py``: they can change freely without affecting clients.

Units are part of the field names: ``box_px`` is in image pixels, ``box_pt``
in PDF points (72 per inch). Coordinates have their origin at the top-left
corner of the page, with y growing downwards.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from PIL import Image


@dataclass(frozen=True)
class Box:
    """An axis-aligned rectangle; its unit is given by the field holding it.

    Attributes:
        x: distance from the left edge of the page to the left of the box.
        y: distance from the top edge of the page to the top of the box.
        width: horizontal size of the box.
        height: vertical size of the box.
    """

    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class LineId:
    """Identifies the text line a word belongs to, as numbered by Tesseract.

    Two words are on the same line exactly when their ``LineId`` values are
    equal. Line numbers restart in every paragraph, and paragraph numbers in
    every block, so all three numbers are needed.
    """

    block: int
    paragraph: int
    line: int


@dataclass(frozen=True)
class OcrWord:
    """One word recognised in a page image, with its box in pixels.

    Attributes:
        text: the word, without surrounding whitespace.
        confidence: Tesseract's confidence, from 0 to 100.
        box_px: the word's box in image pixels.
        line_id: the line the word belongs to.
    """

    text: str
    confidence: float
    box_px: Box
    line_id: LineId


@dataclass(frozen=True)
class PageWord:
    """One word of a page, with its box in PDF points.

    Attributes:
        text: the word, without surrounding whitespace.
        confidence: Tesseract's confidence, from 0 to 100.
        box_pt: the word's box in PDF points.
        line_id: the line the word belongs to.
    """

    text: str
    confidence: float
    box_pt: Box
    line_id: LineId


@dataclass(frozen=True)
class RenderedPage:
    """A PDF page rendered to a grayscale image, ready for OCR.

    Attributes:
        page_number: 0-based index of the page in the document.
        image: the rendered page.
        width_pt: page width in PDF points.
        height_pt: page height in PDF points.
    """

    page_number: int
    image: Image.Image
    width_pt: float
    height_pt: float


@dataclass(frozen=True)
class OcrPage:
    """The OCR result for one page, with every box in PDF points.

    Attributes:
        page_number: 0-based index of the page in the document.
        width_pt: page width in PDF points.
        height_pt: page height in PDF points.
        words: the page's words in reading order. A tuple, so the page cannot
            be modified after it is built.
    """

    page_number: int
    width_pt: float
    height_pt: float
    words: tuple[PageWord, ...]


@dataclass(frozen=True)
class CharSpan:
    """A range of characters in a text: ``text[start:end]``.

    Attributes:
        start: index of the first character.
        end: index one past the last character (exclusive, like Python slices).
    """

    start: int
    end: int


@dataclass(frozen=True)
class PageText:
    """A page's text built from its OCR words, with each word's position in it.

    Attributes:
        text: the words joined by spaces within a line and newlines between lines.
        word_spans: ``word_spans[i]`` is where ``page.words[i]`` sits in ``text``.
    """

    text: str
    word_spans: tuple[CharSpan, ...]


@dataclass(frozen=True)
class LocatedName:
    """One line segment of a person name found on a page.

    A name that wraps onto the next line produces one ``LocatedName`` per line,
    all with the same ``name`` and ``span``.

    Attributes:
        name: the cleaned name (no title, no possessive, single spaces).
        page_number: 0-based index of the page.
        box_pt: the box around this line segment, in PDF points.
        span: where the cleaned name sits in the page text; identifies the
            occurrence, so segments of one wrapped name can be grouped.
    """

    name: str
    page_number: int
    box_pt: Box
    span: CharSpan


@dataclass(frozen=True)
class NameMatch:
    """An extracted name that is similar enough to a requested name.

    Attributes:
        extracted_name: the name as found in the document.
        requested_name: the name from the request it matches.
        score: similarity from 0 to 1, at or above the matching threshold.
    """

    extracted_name: str
    requested_name: str
    score: float


@dataclass(frozen=True)
class ExtractionResult:
    """Everything extraction found in one document.

    Attributes:
        located_names: every name line segment with its page and box, in page
            order, then reading order.
        matches: requested names matched by an extracted name, best first.
    """

    located_names: tuple[LocatedName, ...]
    matches: tuple[NameMatch, ...]


@dataclass(frozen=True)
class DocumentChunk:
    """A piece of a document's text, as stored in the vector store.

    Attributes:
        chunk_id: ``<document_id>:<page_number>:<chunk_index>``, unique across
            documents.
        document_id: SHA-256 of the file's bytes; the same file always gets
            the same id, different files never share one.
        file_name: the uploaded file's name, without any directory.
        page_number: 0-based page the text comes from.
        chunk_index: position of the chunk within its page.
        text: the chunk's text.
    """

    chunk_id: str
    document_id: str
    file_name: str
    page_number: int
    chunk_index: int
    text: str


@dataclass(frozen=True)
class RetrievedChunk:
    """A stored chunk returned by a similarity search.

    Attributes:
        chunk: the stored chunk.
        similarity: cosine similarity to the query, from -1 to 1 (higher is
            closer).
    """

    chunk: DocumentChunk
    similarity: float


@dataclass(frozen=True)
class Answer:
    """An answer to a question about the ingested documents.

    Attributes:
        text: the answer.
        sources: citations (``"<file> (page N)"``) of the excerpts that were
            given to the model; empty when the documents do not contain it.
    """

    text: str
    sources: tuple[str, ...]


@dataclass(frozen=True)
class ResponseSchema:
    """The JSON structure a language model must reply with.

    Attributes:
        name: a short identifier; some providers require one.
        json_schema: a JSON Schema object (``"type": "object"``, its
            properties, ``required`` and ``"additionalProperties": false``).
    """

    name: str
    json_schema: Mapping[str, Any]


@dataclass(frozen=True)
class LlmReply:
    """What a language model returned for one request.

    Attributes:
        text: the reply text.
        input_tokens: prompt size as counted by the provider; None if the
            provider did not report it.
        output_tokens: reply size as counted by the provider; None if not
            reported.
    """

    text: str
    input_tokens: int | None
    output_tokens: int | None
