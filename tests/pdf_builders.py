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


def make_encrypted_pdf() -> bytes:
    """Return a one-page PDF that needs a password to open."""
    with pymupdf.open() as document:
        document.new_page()
        return document.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw="user-password",
            owner_pw="owner-password",
        )
