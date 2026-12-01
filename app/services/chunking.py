"""Splits page text into overlapping chunks for retrieval, never inside a word.

A chunk is always an exact slice of the original text that starts at the
beginning of a word and ends at the end of a word, so no word is ever cut and
line breaks inside the chunk are kept.

Consecutive chunks overlap: each one starts with the last words of the
previous one (up to ``overlap_chars``). A sentence that falls on a boundary is
then complete in at least one chunk, so it can still be retrieved.

*eval* (``eval/run_retrieval.py``, 18 answerable questions): with
500-character chunks the chunk holding the answer is in the top 3 for 18/18;
with 300 or 800 characters, 17/18.
"""

import re

# A word is any run of non-whitespace characters.
WORD = re.compile(r"\S+")


def chunk_text(text: str, max_chunk_chars: int, overlap_chars: int) -> list[str]:
    """Split ``text`` into chunks of at most ``max_chunk_chars`` characters.

    Args:
        text: the text of one page.
        max_chunk_chars: largest chunk length, counting the spaces and line
            breaks inside it. A single word longer than this becomes a chunk
            on its own (it cannot be split without cutting it).
        overlap_chars: how much of the end of a chunk is repeated at the
            start of the next one, rounded down to whole words. Must be
            smaller than ``max_chunk_chars`` (enforced by ``Settings``).

    Returns:
        The chunks in text order; empty if the text has no words.
    """
    word_spans = [match.span() for match in WORD.finditer(text)]
    chunks: list[str] = []

    first_word = 0
    while first_word < len(word_spans):
        chunk_start = word_spans[first_word][0]

        # Grow the chunk word by word while the next word still fits.
        last_word = first_word
        while (
            last_word + 1 < len(word_spans)
            and word_spans[last_word + 1][1] - chunk_start <= max_chunk_chars
        ):
            last_word += 1

        chunk_end = word_spans[last_word][1]
        chunks.append(text[chunk_start:chunk_end])

        is_last_chunk = last_word == len(word_spans) - 1
        if is_last_chunk:
            break

        # The next chunk starts with the trailing words of this one that fit
        # in the overlap. It always starts after this chunk's first word, so
        # every step moves forward.
        next_first_word = last_word + 1
        while (
            next_first_word - 1 > first_word
            and chunk_end - word_spans[next_first_word - 1][0] <= overlap_chars
        ):
            next_first_word -= 1
        first_word = next_first_word

    return chunks
