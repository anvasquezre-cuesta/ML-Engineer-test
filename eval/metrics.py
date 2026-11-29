"""Quality and latency metrics used by the evaluation scripts.

Pure functions with no I/O, so they are unit tested like the service code
(``tests/test_eval_metrics.py``).
"""

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class DetectionCounts:
    """How a set of predictions compares with the labels.

    Attributes:
        true_positives: predictions that are in the labels.
        false_positives: predictions that are not in the labels.
        false_negatives: labels nobody predicted.
    """

    true_positives: int
    false_positives: int
    false_negatives: int

    @property
    def precision(self) -> float:
        """Share of predictions that are correct; 1.0 when nothing was predicted."""
        predicted = self.true_positives + self.false_positives
        return self.true_positives / predicted if predicted else 1.0

    @property
    def recall(self) -> float:
        """Share of labels that were predicted; 1.0 when there are no labels."""
        labelled = self.true_positives + self.false_negatives
        return self.true_positives / labelled if labelled else 1.0

    @property
    def f1(self) -> float:
        """Harmonic mean of precision and recall; 0.0 when both are 0."""
        total = self.precision + self.recall
        return 2 * self.precision * self.recall / total if total else 0.0

    def __add__(self, other: "DetectionCounts") -> "DetectionCounts":
        """Sum two results, e.g. to go from per-page to per-dataset counts."""
        return DetectionCounts(
            true_positives=self.true_positives + other.true_positives,
            false_positives=self.false_positives + other.false_positives,
            false_negatives=self.false_negatives + other.false_negatives,
        )


def compare_occurrences(expected: Counter[str], found: Counter[str]) -> DetectionCounts:
    """Compare name occurrence counts on one page.

    Counts are compared per name: if a name is labelled 3 times and found
    twice, that is 2 true positives and 1 false negative.

    Args:
        expected: labelled occurrences per name.
        found: predicted occurrences per name.

    Returns:
        The true positive, false positive and false negative counts.
    """
    # Counter "&" keeps the smaller count of each name: the occurrences both agree on.
    true_positives = (expected & found).total()
    return DetectionCounts(
        true_positives=true_positives,
        false_positives=found.total() - true_positives,
        false_negatives=expected.total() - true_positives,
    )


def compare_labels(expected: Sequence[bool], predicted: Sequence[bool]) -> DetectionCounts:
    """Compare binary predictions with binary labels, position by position.

    Args:
        expected: the label of each example (True = positive).
        predicted: the prediction for the same examples, in the same order.

    Returns:
        The true positive, false positive and false negative counts.

    Raises:
        ValueError: if the two sequences have different lengths.
    """
    if len(expected) != len(predicted):
        raise ValueError(f"{len(expected)} labels but {len(predicted)} predictions")
    pairs = list(zip(expected, predicted, strict=True))
    return DetectionCounts(
        true_positives=sum(1 for label, guess in pairs if label and guess),
        false_positives=sum(1 for label, guess in pairs if not label and guess),
        false_negatives=sum(1 for label, guess in pairs if label and not guess),
    )


def hit_at_k(first_hit_rank: int | None, k: int) -> bool:
    """Whether the first relevant result is within the top ``k``.

    Args:
        first_hit_rank: 1-based rank of the first relevant result, or None
            if no result was relevant.
        k: how many results count.
    """
    return first_hit_rank is not None and first_hit_rank <= k


def reciprocal_rank(first_hit_rank: int | None) -> float:
    """1 / rank of the first relevant result; 0.0 if none was relevant.

    Averaged over questions this is the mean reciprocal rank (MRR): 1.0 means
    the right chunk always came first, 0.5 means it was second on average.
    """
    return 1.0 / first_hit_rank if first_hit_rank is not None else 0.0


def percentile(values: Sequence[float], percent: float) -> float:
    """Nearest-rank percentile: the smallest value with ``percent`` % of values at or below it.

    Chosen over interpolation because it always returns a measured value,
    which is easier to read with a few dozen samples.

    Args:
        values: the measurements (any order).
        percent: from 0 (exclusive) to 100 (inclusive), e.g. 50 or 95.

    Raises:
        ValueError: if ``values`` is empty or ``percent`` is out of range.
    """
    if not values:
        raise ValueError("percentile of an empty sequence")
    if not 0 < percent <= 100:
        raise ValueError(f"percent must be in (0, 100], got {percent}")
    ordered = sorted(values)
    rank = math.ceil(percent / 100 * len(ordered))
    return ordered[rank - 1]
