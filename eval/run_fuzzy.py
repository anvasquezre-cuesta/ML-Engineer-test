"""Benchmark fuzzy-matching scorers and thresholds on labelled name pairs.

``eval/data/name_pairs.csv`` holds pairs of names labelled "same person" or
not, grouped by the case they test (accents, OCR errors, word order,
similar but different people...). Every scorer compares the two names after
the service's ``normalize_name`` (except the "no normalisation" row), and is
swept over thresholds. Reports precision / recall / F1 per scorer and
threshold, the best threshold per scorer, and the misclassified pairs of the
service's scorer at the configured threshold.

The pairs were written knowing the scorers, and include on purpose the cases
each scorer is expected to fail; read the results as a check of known
behaviour, not as an unbiased accuracy estimate.

Usage::

    uv run python -m eval.run_fuzzy
"""

import csv
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler

from app.config import Settings
from app.services.name_matching import MAX_RAPIDFUZZ_SCORE, name_similarity, normalize_name
from eval.measurement import DATA_DIR, write_results
from eval.metrics import compare_labels

# Thresholds swept, from 0.80 to 0.95 in steps of 0.01.
THRESHOLDS = [round(0.80 + step / 100, 2) for step in range(16)]

# A scorer takes two names and returns a similarity from 0 to 1.
Scorer = Callable[[str, str], float]


@dataclass(frozen=True)
class NamePair:
    """One labelled example: an extracted name and a requested name."""

    extracted_name: str
    requested_name: str
    same_person: bool
    case: str


def rapidfuzz_scorer(function: Callable[[str, str], float]) -> Scorer:
    """Wrap a rapidfuzz 0-100 scorer to compare normalised names on a 0-1 scale."""

    def score(first: str, second: str) -> float:
        return function(normalize_name(first), normalize_name(second)) / MAX_RAPIDFUZZ_SCORE

    return score


def service_scorer(first: str, second: str) -> float:
    """The service's scorer: max(ratio, token_sort_ratio) on normalised names."""
    return name_similarity(normalize_name(first), normalize_name(second))


def service_scorer_without_normalisation(first: str, second: str) -> float:
    """The service's scorer on the raw names, to show what normalisation adds."""
    return name_similarity(first, second)


def jaro_winkler(first: str, second: str) -> float:
    """Jaro-Winkler similarity (rewards a shared prefix) on normalised names."""
    return JaroWinkler.normalized_similarity(normalize_name(first), normalize_name(second))


SCORERS: dict[str, Scorer] = {
    "max(ratio, token_sort) [service]": service_scorer,
    "service, no normalisation": service_scorer_without_normalisation,
    "ratio": rapidfuzz_scorer(fuzz.ratio),
    "token_sort_ratio": rapidfuzz_scorer(fuzz.token_sort_ratio),
    "token_set_ratio": rapidfuzz_scorer(fuzz.token_set_ratio),
    "partial_ratio": rapidfuzz_scorer(fuzz.partial_ratio),
    "WRatio": rapidfuzz_scorer(fuzz.WRatio),
    "jaro_winkler": jaro_winkler,
}


def read_name_pairs() -> list[NamePair]:
    """Load the labelled pairs from ``eval/data/name_pairs.csv``."""
    with (DATA_DIR / "name_pairs.csv").open(encoding="utf-8", newline="") as csv_file:
        return [
            NamePair(
                extracted_name=row["extracted_name"],
                requested_name=row["requested_name"],
                same_person=row["same_person"] == "true",
                case=row["case"],
            )
            for row in csv.DictReader(csv_file)
        ]


def sweep_thresholds(scores: list[float], labels: list[bool]) -> list[dict[str, Any]]:
    """Precision, recall and F1 of one scorer at every threshold in ``THRESHOLDS``."""
    rows = []
    for threshold in THRESHOLDS:
        predicted = [score >= threshold for score in scores]
        counts = compare_labels(labels, predicted)
        rows.append(
            {
                "threshold": threshold,
                "precision": round(counts.precision, 3),
                "recall": round(counts.recall, 3),
                "f1": round(counts.f1, 3),
            }
        )
    return rows


def best_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The threshold with the highest F1; ties go to the higher recall, then threshold.

    Recall breaks ties because a missed name is the costly error in a
    compliance review; a false match is caught by the reviewer.
    """
    return max(rows, key=lambda row: (row["f1"], row["recall"], row["threshold"]))


def misclassified_pairs(
    pairs: list[NamePair], scores: list[float], threshold: float
) -> list[dict[str, Any]]:
    """Pairs whose prediction at ``threshold`` disagrees with the label."""
    errors = []
    for pair, score in zip(pairs, scores, strict=True):
        predicted_same = score >= threshold
        if predicted_same != pair.same_person:
            errors.append(
                {
                    "extracted_name": pair.extracted_name,
                    "requested_name": pair.requested_name,
                    "case": pair.case,
                    "score": round(score, 3),
                    "error": "false match" if predicted_same else "missed match",
                }
            )
    return errors


def main() -> None:
    """Score every pair with every scorer, sweep thresholds and save the results."""
    pairs = read_name_pairs()
    labels = [pair.same_person for pair in pairs]
    configured_threshold = Settings(_env_file=None).fuzzy_match_threshold

    scorers_results = []
    for scorer_name, scorer in SCORERS.items():
        scores = [scorer(pair.extracted_name, pair.requested_name) for pair in pairs]
        rows = sweep_thresholds(scores, labels)
        at_configured = next(row for row in rows if row["threshold"] == configured_threshold)
        scorers_results.append(
            {
                "scorer": scorer_name,
                "at_configured_threshold": at_configured,
                "best": best_row(rows),
                "sweep": rows,
                "errors_at_configured_threshold": misclassified_pairs(
                    pairs, scores, configured_threshold
                ),
            }
        )

    write_results(
        "fuzzy",
        {
            "pair_count": len(pairs),
            "same_person_count": sum(labels),
            "configured_threshold": configured_threshold,
            "scorers": scorers_results,
        },
    )


if __name__ == "__main__":
    main()
