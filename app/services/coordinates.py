"""Conversion of boxes from image pixels to PDF points.

The scale is computed from the real sizes, ``page_width_pt / image_width_px``,
instead of ``72 / dpi``. Both give the same value when the renderer applies the
DPI exactly, but the real sizes stay correct even if it rounds the image size
or the DPI changes.

Image pixels and PDF points here share the same origin, the top-left corner
of the page with y growing downwards, so the conversion is only a scale; no
flip is needed.
"""

from app.domain.models import Box


def pixel_box_to_points(
    box_px: Box,
    *,
    image_width_px: int,
    image_height_px: int,
    page_width_pt: float,
    page_height_pt: float,
) -> Box:
    """Convert a box from image pixels to PDF points.

    Args:
        box_px: the box in pixels of the rendered page image.
        image_width_px: width of the rendered image.
        image_height_px: height of the rendered image.
        page_width_pt: width of the PDF page.
        page_height_pt: height of the PDF page.

    Returns:
        The same box in PDF points.
    """
    # Horizontal and vertical scales are kept separate: they differ if the
    # image was not rendered with the page's exact aspect ratio.
    points_per_pixel_x = page_width_pt / image_width_px
    points_per_pixel_y = page_height_pt / image_height_px
    return Box(
        x=box_px.x * points_per_pixel_x,
        y=box_px.y * points_per_pixel_y,
        width=box_px.width * points_per_pixel_x,
        height=box_px.height * points_per_pixel_y,
    )
