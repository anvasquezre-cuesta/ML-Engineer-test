"""Quality and latency metrics used by the evaluation scripts.

Pure functions with no I/O, so they are unit tested like the service code
(``tests/test_eval_metrics.py``).
"""

import math
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from app.domain.models import Box

# Two-sided 95 % quantile of the standard normal distribution.
Z_95 = 1.959963984540054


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


@dataclass(frozen=True)
class Interval:
    """A confidence interval for a share between 0 and 1."""

    low: float
    high: float


def wilson_interval(successes: int, trials: int, z: float = Z_95) -> Interval:
    """Wilson score interval for a proportion (95 % by default).

    Preferred over the textbook ``p ± z·sqrt(p(1-p)/n)`` because that one
    collapses to a zero-width interval when ``p`` is 0 or 1 (recall 55/55
    would read as "exactly 1.0"), while Wilson still says how low it may be.

    It assumes independent trials. Names on one page are not fully
    independent, so ``bootstrap_f1_interval`` resamples whole documents.

    Args:
        successes: e.g. true positives.
        trials: e.g. true positives + false negatives for recall.
        z: the normal quantile for the confidence level.

    Returns:
        The interval; ``[0, 1]`` when there are no trials (nothing is known).

    Raises:
        ValueError: if ``successes`` is negative or above ``trials``.
    """
    if not 0 <= successes <= trials:
        raise ValueError(f"need 0 <= successes <= trials, got {successes} of {trials}")
    if trials == 0:
        return Interval(0.0, 1.0)
    share = successes / trials
    z_squared = z * z
    denominator = 1 + z_squared / trials
    centre = (share + z_squared / (2 * trials)) / denominator
    half_width = (
        z * math.sqrt(share * (1 - share) / trials + z_squared / (4 * trials * trials))
    ) / denominator
    return Interval(max(0.0, centre - half_width), min(1.0, centre + half_width))


def bootstrap_f1_interval(
    counts_per_document: Sequence[DetectionCounts],
    resamples: int,
    seed: int,
    confidence: float = 0.95,
) -> Interval:
    """Percentile bootstrap interval for the F1 of a dataset.

    Draws as many documents as there are, with replacement, sums their counts
    and computes F1; repeated ``resamples`` times. Resampling whole documents
    keeps the names of one document together, so a document that is hard as
    a whole (a bad scan) widens the interval as it should.

    Args:
        counts_per_document: the detection counts of each document.
        resamples: how many bootstrap samples to draw (e.g. 2000).
        seed: seed of the random generator, so the interval is reproducible.
        confidence: the coverage of the interval, between 0 and 1.

    Returns:
        The interval between the matching percentiles of the resampled F1s.

    Raises:
        ValueError: if there are no documents or ``resamples`` is not positive.
    """
    if not counts_per_document:
        raise ValueError("bootstrap of an empty list of documents")
    if resamples <= 0:
        raise ValueError(f"resamples must be positive, got {resamples}")
    rng = random.Random(seed)
    resampled_f1s: list[float] = []
    for _ in range(resamples):
        sample = rng.choices(counts_per_document, k=len(counts_per_document))
        resampled_f1s.append(sum(sample, DetectionCounts(0, 0, 0)).f1)
    tail_percent = (1 - confidence) / 2 * 100
    return Interval(
        low=percentile(resampled_f1s, tail_percent),
        high=percentile(resampled_f1s, 100 - tail_percent),
    )


def box_iou(first: Box, second: Box) -> float:
    """Intersection over union of two boxes in the same unit: 0 (apart) to 1 (equal)."""
    overlap_width = min(first.x + first.width, second.x + second.width) - max(first.x, second.x)
    overlap_height = min(first.y + first.height, second.y + second.height) - max(first.y, second.y)
    if overlap_width <= 0 or overlap_height <= 0:
        return 0.0
    intersection = overlap_width * overlap_height
    union = first.width * first.height + second.width * second.height - intersection
    return intersection / union


def match_boxes(expected: Sequence[Box], predicted: Sequence[Box]) -> list[float | None]:
    """Pair labelled and predicted boxes one to one, best overlap first.

    Used per (page, name): a name that appears twice on a page has two
    labelled boxes and should have two predicted ones. Greedy matching takes
    the overlapping pair with the highest IoU, removes both, and repeats.
    It is not guaranteed optimal, but boxes of different occurrences rarely
    overlap, so in practice it gives the same pairs.

    Args:
        expected: the labelled boxes.
        predicted: the boxes the service returned.

    Returns:
        For each expected box, in order, the IoU with its matched predicted
        box, or ``None`` if no remaining predicted box overlaps it.
    """
    candidate_pairs = [
        (box_iou(expected_box, predicted_box), expected_index, predicted_index)
        for expected_index, expected_box in enumerate(expected)
        for predicted_index, predicted_box in enumerate(predicted)
    ]
    overlapping_pairs = sorted(
        (pair for pair in candidate_pairs if pair[0] > 0), key=lambda pair: pair[0], reverse=True
    )

    iou_by_expected: list[float | None] = [None] * len(expected)
    used_predicted: set[int] = set()
    for iou, expected_index, predicted_index in overlapping_pairs:
        if iou_by_expected[expected_index] is None and predicted_index not in used_predicted:
            iou_by_expected[expected_index] = iou
            used_predicted.add(predicted_index)
    return iou_by_expected


def share_at_least(values: Sequence[float], threshold: float) -> float:
    """Share of ``values`` that are at or above ``threshold``.

    Raises:
        ValueError: if ``values`` is empty.
    """
    if not values:
        raise ValueError("share of an empty sequence")
    return sum(1 for value in values if value >= threshold) / len(values)
