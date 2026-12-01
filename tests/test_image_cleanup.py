"""Unit tests for the page-image clean-up applied before OCR."""

import pytest
from PIL import Image

from app.services.image_cleanup import is_valid_median_filter_size, remove_speckle_noise

WHITE = 255
BLACK = 0


def white_page_with(dark_squares: list[tuple[int, int, int]]) -> Image.Image:
    """A 40 x 40 white image with black squares given as (left, top, size)."""
    image = Image.new("L", (40, 40), color=WHITE)
    for left, top, size in dark_squares:
        image.paste(BLACK, (left, top, left + size, top + size))
    return image


def test_size_zero_returns_the_image_unchanged() -> None:
    image = white_page_with([(5, 5, 1)])

    assert remove_speckle_noise(image, 0) is image


def test_an_isolated_speck_is_removed() -> None:
    image = white_page_with([(10, 10, 1)])

    cleaned = remove_speckle_noise(image, 3)

    assert cleaned.getpixel((10, 10)) == WHITE


def test_a_stroke_wider_than_the_window_survives_in_place() -> None:
    image = white_page_with([(10, 10, 6)])

    cleaned = remove_speckle_noise(image, 3)

    # Pixels do not move: the inside of the stroke stays black, the outside white.
    assert cleaned.getpixel((12, 12)) == BLACK
    assert cleaned.getpixel((20, 20)) == WHITE
    assert cleaned.size == image.size


@pytest.mark.parametrize(
    ("size", "is_valid"), [(0, True), (3, True), (5, True), (1, False), (2, False), (4, False)]
)
def test_only_zero_or_odd_sizes_from_three_are_valid(size: int, is_valid: bool) -> None:
    assert is_valid_median_filter_size(size) is is_valid


def test_an_invalid_size_is_an_error() -> None:
    with pytest.raises(ValueError, match="odd number"):
        remove_speckle_noise(white_page_with([]), 4)
