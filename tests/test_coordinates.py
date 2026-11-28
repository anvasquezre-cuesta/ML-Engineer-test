"""Tests for the pixel-to-point conversion."""

import pytest

from app.domain.models import Box
from app.services.coordinates import pixel_box_to_points


def test_box_is_scaled_by_page_size_over_image_size() -> None:
    # A letter page (612 x 792 pt) rendered at 200 DPI is 1700 x 2200 px,
    # so one pixel is 72 / 200 = 0.36 points on both axes.
    box_px = Box(x=200, y=1000, width=500, height=50)

    box_pt = pixel_box_to_points(
        box_px,
        image_width_px=1700,
        image_height_px=2200,
        page_width_pt=612,
        page_height_pt=792,
    )

    assert box_pt.x == pytest.approx(72.0)
    assert box_pt.y == pytest.approx(360.0)
    assert box_pt.width == pytest.approx(180.0)
    assert box_pt.height == pytest.approx(18.0)


def test_horizontal_and_vertical_scales_are_independent() -> None:
    box_px = Box(x=100, y=100, width=100, height=100)

    box_pt = pixel_box_to_points(
        box_px,
        image_width_px=1000,
        image_height_px=500,
        page_width_pt=500,
        page_height_pt=500,
    )

    assert (box_pt.x, box_pt.width) == pytest.approx((50.0, 50.0))
    assert (box_pt.y, box_pt.height) == pytest.approx((100.0, 100.0))


def test_full_image_maps_to_full_page() -> None:
    box_pt = pixel_box_to_points(
        Box(x=0, y=0, width=1700, height=2200),
        image_width_px=1700,
        image_height_px=2200,
        page_width_pt=612,
        page_height_pt=792,
    )

    assert box_pt == Box(x=0, y=0, width=pytest.approx(612), height=pytest.approx(792))
