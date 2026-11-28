"""Internal data types shared by the services and adapters.

These are plain dataclasses, separate from the HTTP contract in
``app/models/schemas.py``: they can change freely without affecting clients.

Units are part of the field names: ``box_px`` is in image pixels, ``box_pt``
in PDF points (72 per inch). Coordinates have their origin at the top-left
corner of the page, with y growing downwards.
"""

from dataclasses import dataclass

from PIL import Image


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
