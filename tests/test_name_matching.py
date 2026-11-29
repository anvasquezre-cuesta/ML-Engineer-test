"""Tests for name normalisation and fuzzy matching."""

import pytest

from app.domain.models import NameMatch
from app.services.name_matching import (
    match_names,
    name_similarity,
    normalize_name,
    unique_in_order,
)

DEFAULT_THRESHOLD = 0.90


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("María González", "maria gonzalez"),
        ("MARIA GONZALEZ", "maria gonzalez"),
        ("Dr. María  González,", "maria gonzalez"),
        ("Prof. Dr. Yuki Tanaka", "yuki tanaka"),
        ("Kevin O'Brien", "kevin obrien"),
        ("Fatima Al-Rashidi", "fatima alrashidi"),
        ("Hans Straße", "hans strasse"),
        # Letters that Unicode does not split into letter + accent.
        ("Łukasz Wałęsa", "lukasz walesa"),
        ("Søren Kierkegaard", "soren kierkegaard"),
        ("Đorđe Balašević", "dorde balasevic"),
        ("Ægir Þórsson", "aegir thorsson"),
        ("  Anna\nKowalski  ", "anna kowalski"),
        ("Drew Barrymore", "drew barrymore"),
    ],
)
def test_normalize_name(raw: str, expected: str) -> None:
    assert normalize_name(raw) == expected


# The measured pairs in docs/decisions-detail.md §8; a change in scoring shows up here.
@pytest.mark.parametrize(
    ("first", "second", "expected_score"),
    [
        ("Ann", "Ann Smith", 0.50),
        ("Robert Chen", "Chen Robert", 1.00),
        ("Fatima Al-Rashidi", "Fatima Al Rashidi", 0.97),
        ("Maria Garcia", "Maria Garcia Lopez", 0.80),
        ("Rnbert Chen", "Robert Chen", 0.91),
        ("María González", "Maria Gonzalez", 1.00),
        ("Jennifer Liu", "Jennifer Li", 0.96),
        ("Łukasz Wałęsa", "Lukasz Walesa", 1.00),
    ],
)
def test_similarity_of_measured_pairs(first: str, second: str, expected_score: float) -> None:
    score = name_similarity(normalize_name(first), normalize_name(second))

    assert score == pytest.approx(expected_score, abs=0.005)


def test_substring_is_not_a_match() -> None:
    assert match_names(["Ann"], ["Ann Smith"], DEFAULT_THRESHOLD) == []


def test_accents_case_and_titles_do_not_prevent_a_match() -> None:
    [match] = match_names(["Dr. MARÍA GONZÁLEZ"], ["Maria Gonzalez"], DEFAULT_THRESHOLD)

    assert match == NameMatch("Dr. MARÍA GONZÁLEZ", "Maria Gonzalez", 1.0)


def test_score_exactly_at_the_threshold_is_reported() -> None:
    score = name_similarity(normalize_name("Rnbert Chen"), normalize_name("Robert Chen"))

    assert len(match_names(["Rnbert Chen"], ["Robert Chen"], threshold=score)) == 1
    assert match_names(["Rnbert Chen"], ["Robert Chen"], threshold=score + 1e-9) == []


def test_every_pair_above_the_threshold_is_returned_best_first() -> None:
    matches = match_names(
        extracted_names=["Jennifer Liu", "Robert Chen"],
        requested_names=["Jennifer Li", "Jennifer Liu", "James Chen"],
        threshold=DEFAULT_THRESHOLD,
    )

    assert [(m.extracted_name, m.requested_name) for m in matches] == [
        ("Jennifer Liu", "Jennifer Liu"),
        ("Jennifer Liu", "Jennifer Li"),
    ]
    assert matches[0].score > matches[1].score


def test_ties_are_ordered_by_name() -> None:
    matches = match_names(["Robert Chen", "Anna Kowalski"], ["Anna Kowalski", "Robert Chen"], 0.9)

    assert [m.extracted_name for m in matches] == ["Anna Kowalski", "Robert Chen"]


def test_repeated_names_are_matched_once() -> None:
    # The same name found three times (or wrapped across two lines) in a document.
    extracted = ["Richard Hernandez", "Richard Hernandez", "Richard Hernandez"]

    matches = match_names(extracted, ["Richard Hernandez", "Richard Hernandez"], 0.9)

    assert matches == [NameMatch("Richard Hernandez", "Richard Hernandez", 1.0)]


def test_unique_in_order_keeps_the_first_occurrence() -> None:
    assert unique_in_order(["b", "a", "b", "c", "a"]) == ["b", "a", "c"]


@pytest.mark.parametrize(
    ("extracted", "requested"),
    [([], ["Robert Chen"]), (["Robert Chen"], []), ([], [])],
)
def test_empty_lists_give_no_matches(extracted: list[str], requested: list[str]) -> None:
    assert match_names(extracted, requested, DEFAULT_THRESHOLD) == []


def test_name_that_normalises_to_nothing_is_skipped() -> None:
    assert match_names(["...", "Robert Chen"], ["--", "Robert Chen"], 0.9) == [
        NameMatch("Robert Chen", "Robert Chen", 1.0)
    ]
