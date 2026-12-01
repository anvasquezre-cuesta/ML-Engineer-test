"""Tests for the page scoring of the synthetic benchmark (``eval/run_synthetic.py``)."""

from typing import Any

import pytest

from app.domain.models import Box, CharSpan, LocatedName
from app.services.name_matching import normalize_name
from eval.run_synthetic import score_page


def exact(name: str) -> str:
    return name


def label(name: str, *boxes: Box) -> dict[str, Any]:
    """One labelled occurrence on page 0, as written in ``labels.json``."""
    return {
        "name": name,
        "page": 0,
        "boxes_pt": [vars(box) for box in boxes],
        "tags": [],
    }


def located(name: str, box: Box, span_start: int) -> LocatedName:
    return LocatedName(
        name=name, page_number=0, box_pt=box, span=CharSpan(span_start, span_start + 9)
    )


def test_a_wrapped_name_counts_once_and_scores_both_boxes() -> None:
    first_line, second_line = Box(100, 50, 40, 10), Box(72, 64, 30, 10)
    # Both segments share the span, so they are one occurrence.
    returned = [located("Ana Ruiz", first_line, 10), located("Ana Ruiz", second_line, 10)]

    counts, found, invented, ious = score_page(
        [label("Ana Ruiz", first_line, second_line)], returned, exact
    )

    assert (counts.true_positives, counts.false_positives, counts.false_negatives) == (1, 0, 0)
    assert found == [True]
    assert invented == []
    assert ious == [1.0, 1.0]


def test_a_lost_accent_is_wrong_when_strict_and_right_when_normalised() -> None:
    box = Box(100, 50, 40, 10)
    returned = [located("Jose Ruiz", box, 0)]

    strict_counts, strict_found, invented, strict_ious = score_page(
        [label("José Ruiz", box)], returned, exact
    )
    normalised_counts, normalised_found, _, normalised_ious = score_page(
        [label("José Ruiz", box)], returned, normalize_name
    )

    assert (strict_counts.false_negatives, strict_counts.false_positives) == (1, 1)
    assert strict_found == [False]
    assert invented == ["Jose Ruiz"]
    assert strict_ious == [None]
    assert normalised_counts.true_positives == 1
    assert normalised_found == [True]
    assert normalised_ious == [pytest.approx(1.0)]


def test_a_repeated_name_found_once_marks_only_the_first_occurrence() -> None:
    first, second = Box(72, 50, 40, 10), Box(72, 200, 40, 10)

    counts, found, _, ious = score_page(
        [label("Ana Ruiz", first), label("Ana Ruiz", second)],
        [located("Ana Ruiz", second, 40)],
        exact,
    )

    assert counts.false_negatives == 1
    assert found == [True, False]
    # The returned box is matched to the label it overlaps, not to the first one.
    assert ious == [None, 1.0]
