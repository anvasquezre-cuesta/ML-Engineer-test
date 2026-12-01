"""Unit tests for the evaluation metrics in ``eval/metrics.py``."""

from collections import Counter

import pytest

from app.domain.models import Box
from eval.metrics import (
    DetectionCounts,
    Interval,
    bootstrap_f1_interval,
    box_iou,
    compare_labels,
    compare_occurrences,
    hit_at_k,
    match_boxes,
    percentile,
    reciprocal_rank,
    share_at_least,
    wilson_interval,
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


def test_wilson_interval_matches_a_known_value() -> None:
    # 8 of 10: the published Wilson 95 % interval is about [0.490, 0.943].
    interval = wilson_interval(8, 10)

    assert interval.low == pytest.approx(0.4902, abs=1e-3)
    assert interval.high == pytest.approx(0.9433, abs=1e-3)


def test_wilson_interval_of_a_perfect_score_still_has_a_lower_bound() -> None:
    # Recall 55/55 on the sample PDFs: the true recall could be as low as ~0.935.
    interval = wilson_interval(55, 55)

    assert interval.low == pytest.approx(55 / (55 + 1.959963984540054**2))
    assert interval.high == 1.0


def test_wilson_interval_without_trials_is_uninformative() -> None:
    assert wilson_interval(0, 0) == Interval(0.0, 1.0)


def test_wilson_interval_rejects_more_successes_than_trials() -> None:
    with pytest.raises(ValueError):
        wilson_interval(3, 2)


def test_bootstrap_interval_contains_the_f1_and_is_reproducible() -> None:
    documents = [DetectionCounts(9, 1, 0), DetectionCounts(5, 0, 5), DetectionCounts(10, 0, 0)]
    overall_f1 = sum(documents, DetectionCounts(0, 0, 0)).f1

    first = bootstrap_f1_interval(documents, resamples=500, seed=1)
    second = bootstrap_f1_interval(documents, resamples=500, seed=1)

    assert first == second
    assert first.low <= overall_f1 <= first.high
    assert first.low < first.high


def test_bootstrap_interval_is_a_point_when_every_document_is_the_same() -> None:
    documents = [DetectionCounts(4, 1, 1)] * 5

    interval = bootstrap_f1_interval(documents, resamples=100, seed=1)

    assert interval.low == interval.high == pytest.approx(documents[0].f1)


def test_bootstrap_interval_needs_documents() -> None:
    with pytest.raises(ValueError):
        bootstrap_f1_interval([], resamples=10, seed=1)


def test_iou_of_equal_disjoint_and_half_overlapping_boxes() -> None:
    box = Box(0, 0, 10, 10)

    assert box_iou(box, box) == 1.0
    assert box_iou(box, Box(20, 20, 5, 5)) == 0.0
    # Overlap 5 x 10 = 50; union 100 + 100 - 50 = 150.
    assert box_iou(box, Box(5, 0, 10, 10)) == pytest.approx(50 / 150)


def test_boxes_that_only_touch_do_not_overlap() -> None:
    assert box_iou(Box(0, 0, 10, 10), Box(10, 0, 10, 10)) == 0.0


def test_match_boxes_pairs_each_label_with_its_closest_prediction() -> None:
    first_label, second_label = Box(0, 0, 10, 10), Box(0, 100, 10, 10)
    predictions = [Box(0, 101, 10, 10), Box(1, 0, 10, 10)]  # in the other order

    ious = match_boxes([first_label, second_label], predictions)

    assert ious == [
        pytest.approx(box_iou(first_label, predictions[1])),
        pytest.approx(box_iou(second_label, predictions[0])),
    ]


def test_match_boxes_uses_each_prediction_once() -> None:
    labels = [Box(0, 0, 10, 10), Box(0, 0, 10, 10)]

    ious = match_boxes(labels, [Box(0, 0, 10, 10)])

    assert ious == [1.0, None]


def test_match_boxes_leaves_a_label_unmatched_without_overlap() -> None:
    assert match_boxes([Box(0, 0, 10, 10)], [Box(50, 50, 10, 10)]) == [None]


def test_share_at_least_counts_values_on_the_threshold() -> None:
    assert share_at_least([0.4, 0.5, 0.9, 1.0], 0.5) == 0.75
