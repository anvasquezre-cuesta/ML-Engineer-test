"""Cleans a rendered page image before OCR.

A median filter replaces each pixel with the median of its neighbourhood:
isolated specks of scanner noise disappear, while letter strokes, which are
wider than one pixel, survive. On thin text over a noisy grey page Tesseract
can otherwise find no words at all.

The filter keeps every pixel where it is, so word boxes found on the cleaned
image are valid on the original page.
"""

from PIL import Image, ImageFilter

# Pillow's median filter needs an odd window, so the window has a centre pixel.
MIN_MEDIAN_FILTER_PX = 3


def is_valid_median_filter_size(median_filter_px: int) -> bool:
    """Whether ``median_filter_px`` is 0 (no filter) or an odd size of at least 3."""
    if median_filter_px == 0:
        return True
    return median_filter_px >= MIN_MEDIAN_FILTER_PX and median_filter_px % 2 == 1


def remove_speckle_noise(image: Image.Image, median_filter_px: int) -> Image.Image:
    """Apply a median filter of ``median_filter_px`` x ``median_filter_px`` pixels.

    Args:
        image: the rendered page.
        median_filter_px: window size; 0 returns ``image`` unchanged.

    Returns:
        The filtered image, the same size as ``image``.

    Raises:
        ValueError: if the size is neither 0 nor an odd number of at least 3.
    """
    if not is_valid_median_filter_size(median_filter_px):
        raise ValueError(
            f"median filter size must be 0 or an odd number >= {MIN_MEDIAN_FILTER_PX}, "
            f"got {median_filter_px}"
        )
    if median_filter_px == 0:
        return image
    return image.filter(ImageFilter.MedianFilter(median_filter_px))
