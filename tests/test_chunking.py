"""Tests for word-boundary chunking with overlap."""

import re

import pytest

from app.services.chunking import chunk_text

SAMPLE_TEXT = (
    "Robert Chen has been promoted to Vice President of Engineering.\n"
    "He will oversee all technical operations moving forward. "
    "Dr. Sarah Williams will join as Chief Data Scientist, reporting directly "
    "to the CTO, James Anderson. The budget for project Atlas was approved."
)


def words_of(text: str) -> list[str]:
    return text.split()


@pytest.mark.parametrize("max_chunk_chars", [40, 80, 120, 500])
def test_chunks_are_exact_slices_that_start_and_end_on_word_boundaries(
    max_chunk_chars: int,
) -> None:
    for chunk in chunk_text(SAMPLE_TEXT, max_chunk_chars, overlap_chars=15):
        assert chunk in SAMPLE_TEXT
        start = SAMPLE_TEXT.index(chunk)
        end = start + len(chunk)
        assert start == 0 or SAMPLE_TEXT[start - 1].isspace()
        assert end == len(SAMPLE_TEXT) or SAMPLE_TEXT[end].isspace()


@pytest.mark.parametrize("max_chunk_chars", [40, 80, 120])
def test_chunks_respect_the_maximum_length(max_chunk_chars: int) -> None:
    chunks = chunk_text(SAMPLE_TEXT, max_chunk_chars, overlap_chars=15)

    assert len(chunks) > 1
    assert all(len(chunk) <= max_chunk_chars for chunk in chunks)


def test_every_word_appears_in_order() -> None:
    chunks = chunk_text(SAMPLE_TEXT, max_chunk_chars=60, overlap_chars=0)

    assert [word for chunk in chunks for word in words_of(chunk)] == words_of(SAMPLE_TEXT)


def test_consecutive_chunks_share_their_boundary_words() -> None:
    chunks = chunk_text(SAMPLE_TEXT, max_chunk_chars=80, overlap_chars=20)

    for previous, current in zip(chunks, chunks[1:], strict=False):
        last_word_of_previous = words_of(previous)[-1]
        assert last_word_of_previous in words_of(current)[:4]


def chunk_positions(text: str, chunks: list[str]) -> list[tuple[int, int]]:
    """(start, end) of each chunk in ``text``, searching forward from the previous start."""
    positions = []
    search_from = 0
    for chunk in chunks:
        start = text.index(chunk, search_from)
        positions.append((start, start + len(chunk)))
        search_from = start + 1
    return positions


def test_overlap_never_exceeds_the_requested_size() -> None:
    chunks = chunk_text(SAMPLE_TEXT, max_chunk_chars=80, overlap_chars=20)
    positions = chunk_positions(SAMPLE_TEXT, chunks)

    for (_, previous_end), (current_start, _) in zip(positions, positions[1:], strict=False):
        overlap = previous_end - current_start
        assert 0 < overlap <= 20


def test_text_shorter_than_a_chunk_is_one_chunk() -> None:
    assert chunk_text("Robert Chen", max_chunk_chars=500, overlap_chars=75) == ["Robert Chen"]


@pytest.mark.parametrize("text", ["", "   ", "\n\n"])
def test_text_without_words_gives_no_chunks(text: str) -> None:
    assert chunk_text(text, max_chunk_chars=500, overlap_chars=75) == []


def test_word_longer_than_a_chunk_becomes_its_own_chunk() -> None:
    long_word = "x" * 30
    text = f"short {long_word} words"

    chunks = chunk_text(text, max_chunk_chars=10, overlap_chars=3)

    assert long_word in chunks
    assert [word for chunk in chunks for word in words_of(chunk) if word == long_word] == [
        long_word
    ]


def test_line_breaks_inside_a_chunk_are_kept() -> None:
    [chunk] = chunk_text("first paragraph\nsecond paragraph", 500, 75)

    assert chunk == "first paragraph\nsecond paragraph"


def test_whitespace_around_the_text_is_not_part_of_any_chunk() -> None:
    chunks = chunk_text("  \n Robert Chen  \n", 500, 75)

    assert chunks == ["Robert Chen"]
    assert not any(re.match(r"\s", chunk) for chunk in chunks)
