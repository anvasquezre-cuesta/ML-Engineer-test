"""Unit tests for the evaluation metrics in ``eval/metrics.py``."""

from collections import Counter

import pytest

from eval.metrics import (
    DetectionCounts,
    compare_labels,
    compare_occurrences,
    hit_at_k,
    percentile,
    reciprocal_rank,
)


def test_precision_recall_and_f1_from_counts() -> None:
    counts = DetectionCounts(true_positives=8, false_positives=2, false_negatives=8)

    assert counts.precision == 0.8
    assert counts.recall == 0.5
    assert counts.f1 == pytest.approx(2 * 0.8 * 0.5 / 1.3)


def test_no_predictions_and_no_labels_count_as_perfect() -> None:
    counts = DetectionCounts(0, 0, 0)

    assert (counts.precision, counts.recall) == (1.0, 1.0)


def test_f1_is_zero_when_nothing_is_right() -> None:
    assert DetectionCounts(0, 3, 2).f1 == 0.0


def test_counts_add_up() -> None:
    total = DetectionCounts(1, 2, 3) + DetectionCounts(10, 20, 30)

    assert total == DetectionCounts(11, 22, 33)


def test_occurrences_are_compared_per_name_and_count() -> None:
    expected = Counter({"Elizabeth Park": 3, "Thomas Muller": 2})
    found = Counter({"Elizabeth Park": 2, "Thomas Muller": 2, "Atlas": 1})

    counts = compare_occurrences(expected, found)

    # Park: 2 of 3 found; Muller: both; "Atlas" is invented.
    assert counts == DetectionCounts(true_positives=4, false_positives=1, false_negatives=1)


def test_binary_labels_are_compared_position_by_position() -> None:
    labels = [True, True, False, False]
    predictions = [True, False, True, False]

    assert compare_labels(labels, predictions) == DetectionCounts(1, 1, 1)


def test_binary_comparison_rejects_different_lengths() -> None:
    with pytest.raises(ValueError, match="2 labels but 1 predictions"):
        compare_labels([True, False], [True])


@pytest.mark.parametrize(
    ("first_hit_rank", "k", "expected"),
    [(1, 1, True), (3, 3, True), (4, 3, False), (None, 5, False)],
)
def test_hit_at_k(first_hit_rank: int | None, k: int, expected: bool) -> None:
    assert hit_at_k(first_hit_rank, k) is expected


@pytest.mark.parametrize(("first_hit_rank", "expected"), [(1, 1.0), (4, 0.25), (None, 0.0)])
def test_reciprocal_rank(first_hit_rank: int | None, expected: float) -> None:
    assert reciprocal_rank(first_hit_rank) == expected


def test_percentile_returns_a_measured_value() -> None:
    values = [50.0, 10.0, 40.0, 20.0, 30.0]

    assert percentile(values, 50) == 30.0
    assert percentile(values, 95) == 50.0
    assert percentile(values, 100) == 50.0
    assert percentile([7.0], 95) == 7.0


@pytest.mark.parametrize(("values", "percent"), [([], 50), ([1.0], 0), ([1.0], 101)])
def test_percentile_rejects_bad_input(values: list[float], percent: float) -> None:
    with pytest.raises(ValueError):
        percentile(values, percent)
