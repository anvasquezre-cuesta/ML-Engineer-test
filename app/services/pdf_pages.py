"""PDF validation and page rendering.

Uploaded bytes are untrusted. Before any expensive work they are checked by
content (never by file name or content type, which the client controls), and
every limit is enforced before the memory is spent: the file size, the page
count, and the pixel size of each page before it is rendered.

PDFs are opened from memory, so no temporary files are created, and always
inside a context manager, so the document is closed even when an error is
raised.
"""

import math
from collections.abc import Iterator
from contextlib import contextmanager

import pymupdf
from PIL import Image

from app.domain.errors import DocumentTooLargeError, InvalidDocumentError
from app.domain.models import RenderedPage

# Every PDF file starts with this signature (ISO 32000, section 7.5.2).
PDF_SIGNATURE = b"%PDF-"

# PDF coordinates are expressed in points; there are 72 points per inch.
POINTS_PER_INCH = 72


def validate_pdf_bytes(pdf_bytes: bytes, max_size_bytes: int) -> None:
    """Check the raw upload before trying to open it.

    Args:
        pdf_bytes: the uploaded file.
        max_size_bytes: largest accepted file size.

    Raises:
        InvalidDocumentError: if the file is empty or does not start with the
            PDF signature.
        DocumentTooLargeError: if the file is larger than ``max_size_bytes``.
    """
    if not pdf_bytes:
        raise InvalidDocumentError("The file is empty")
    if len(pdf_bytes) > max_size_bytes:
        raise DocumentTooLargeError(f"The file is larger than the {max_size_bytes} byte limit")
    if not pdf_bytes.startswith(PDF_SIGNATURE):
        raise InvalidDocumentError("The file is not a PDF")


@contextmanager
def open_pdf(pdf_bytes: bytes, max_size_bytes: int, max_pages: int) -> Iterator[pymupdf.Document]:
    """Validate the upload and open it as a PDF document.

    Use it in a ``with`` statement; the document is closed when the block
    ends, also if it ends with an exception.

    Args:
        pdf_bytes: the uploaded file.
        max_size_bytes: largest accepted file size.
        max_pages: largest accepted number of pages.

    Yields:
        The open document.

    Raises:
        InvalidDocumentError: if the file is empty, not a PDF, corrupt,
            password-protected, or has no pages.
        DocumentTooLargeError: if the file or its page count is over a limit.
    """
    validate_pdf_bytes(pdf_bytes, max_size_bytes)

    try:
        # filetype="pdf" is required: without it PyMuPDF also opens images
        # and other formats.
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except pymupdf.FileDataError as error:
        raise InvalidDocumentError("The file is not a readable PDF") from error

    try:
        if document.needs_pass:
            raise InvalidDocumentError("The PDF is password-protected")
        if document.page_count == 0:
            raise InvalidDocumentError("The PDF has no pages")
        if document.page_count > max_pages:
            raise DocumentTooLargeError(
                f"The PDF has {document.page_count} pages; the limit is {max_pages}"
            )
        yield document
    finally:
        document.close()


def rendered_size_px(page: pymupdf.Page, dpi: int) -> tuple[int, int]:
    """Return the (width, height) in pixels that rendering ``page`` at ``dpi`` gives.

    Computed from the page size alone, so it can be checked before rendering.
    Rounded up, to never underestimate.
    """
    pixels_per_point = dpi / POINTS_PER_INCH
    width_px = math.ceil(page.rect.width * pixels_per_point)
    height_px = math.ceil(page.rect.height * pixels_per_point)
    return width_px, height_px


def ensure_pages_fit_pixel_budget(document: pymupdf.Document, dpi: int, max_pixels: int) -> None:
    """Reject the document if any page would render larger than ``max_pixels``.

    Checked for every page before any page is processed, so an oversized page
    at the end does not waste the OCR work done on the pages before it.

    Raises:
        DocumentTooLargeError: naming the first page over the budget.
    """
    for page in document:
        width_px, height_px = rendered_size_px(page, dpi)
        if width_px * height_px > max_pixels:
            raise DocumentTooLargeError(
                f"Page {page.number} is too large to render at {dpi} DPI "
                f"({width_px}x{height_px} pixels; the limit is {max_pixels} pixels)"
            )


def render_page(page: pymupdf.Page, dpi: int) -> RenderedPage:
    """Render one page to a grayscale image.

    Grayscale gives the same OCR words and boxes as colour on the samples
    while using a third of the memory, and Tesseract converts to grayscale
    internally anyway.

    Args:
        page: an open page; call ``ensure_pages_fit_pixel_budget`` first.
        dpi: rendering resolution in dots per inch.

    Returns:
        The image together with the page's number and size in points.

    Raises:
        InvalidDocumentError: if PyMuPDF cannot render the page.
    """
    try:
        pixmap = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    except RuntimeError as error:
        raise InvalidDocumentError(f"Page {page.number} could not be rendered") from error

    # "L" is Pillow's 8-bit grayscale mode: one byte per pixel, as rendered.
    image = Image.frombytes("L", (pixmap.width, pixmap.height), pixmap.samples)
    return RenderedPage(
        page_number=page.number,
        image=image,
        width_pt=page.rect.width,
        height_pt=page.rect.height,
    )
