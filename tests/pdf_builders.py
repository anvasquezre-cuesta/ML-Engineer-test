"""Builders for small PDFs used as test input.

Generated in memory with PyMuPDF, so tests do not depend on fixture files and
each test states exactly what its document contains.
"""

import pymupdf

LETTER_WIDTH_PT = 612.0
LETTER_HEIGHT_PT = 792.0

# Large enough for Tesseract to read reliably at the default render DPI.
TEXT_FONT_SIZE_PT = 16
TEXT_ORIGIN_PT = (72, 100)

# Resolution of the image kept by ``make_scanned_pdf``; the sample PDFs were
# scanned at the same resolution.
SCAN_DPI = 150


def make_pdf(
    page_texts: list[str],
    width_pt: float = LETTER_WIDTH_PT,
    height_pt: float = LETTER_HEIGHT_PT,
) -> bytes:
    """Return a PDF with one page per entry of ``page_texts``.

    Args:
        page_texts: the text written on each page (may contain newlines).
        width_pt: page width in points.
        height_pt: page height in points.
    """
    with pymupdf.open() as document:
        for text in page_texts:
            page = document.new_page(width=width_pt, height=height_pt)
            page.insert_text(TEXT_ORIGIN_PT, text, fontsize=TEXT_FONT_SIZE_PT)
        return document.tobytes()


def make_blank_pdf(page_sizes_pt: list[tuple[float, float]]) -> bytes:
    """Return a PDF with one empty page per (width, height) in points."""
    with pymupdf.open() as document:
        for width_pt, height_pt in page_sizes_pt:
            document.new_page(width=width_pt, height=height_pt)
        return document.tobytes()


def make_rotated_pdf(rotation_degrees: int) -> bytes:
    """Return a one-page Letter PDF whose page is displayed rotated (``/Rotate``)."""
    with pymupdf.open() as document:
        page = document.new_page(width=LETTER_WIDTH_PT, height=LETTER_HEIGHT_PT)
        page.set_rotation(rotation_degrees)
        return document.tobytes()


def make_encrypted_pdf() -> bytes:
    """Return a one-page PDF that needs a password to open."""
    with pymupdf.open() as document:
        document.new_page()
        return document.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw="user-password",
            owner_pw="owner-password",
        )


def make_scanned_pdf(paragraphs: list[str], gap_pt: float = 70) -> bytes:
    """Return a one-page PDF that holds only an image of the text, like a scan.

    The text is written, rendered to a grayscale image, and the image becomes
    the only content of a new page: there is no text layer, so the service
    must OCR it, as with the sample PDFs.

    Args:
        paragraphs: text blocks written top to bottom; a newline inside one
            starts a new line of the same paragraph.
        gap_pt: vertical distance between the first lines of two paragraphs.
    """
    with pymupdf.open() as text_document:
        page = text_document.new_page(width=LETTER_WIDTH_PT, height=LETTER_HEIGHT_PT)
        x_pt, y_pt = TEXT_ORIGIN_PT
        for paragraph in paragraphs:
            page.insert_text((x_pt, y_pt), paragraph, fontsize=13)
            y_pt += gap_pt
        page_image = page.get_pixmap(dpi=SCAN_DPI, colorspace=pymupdf.csGRAY)

    with pymupdf.open() as scanned_document:
        scanned_page = scanned_document.new_page(width=LETTER_WIDTH_PT, height=LETTER_HEIGHT_PT)
        scanned_page.insert_image(scanned_page.rect, stream=page_image.tobytes("png"))
        return scanned_document.tobytes()
