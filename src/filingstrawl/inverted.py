"""The inverted index: for each word, the chunks that hold it and how often.

Like the index at the back of a book. It also records each chunk's length in words,
which BM25 needs.
"""

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

# A word is a lowercased run of letters and digits (spec section 5).
WORD = re.compile(r"[^\W_]+")


def tokenize(text: str) -> list[str]:
    return WORD.findall(text.lower())


@dataclass(frozen=True)
class InvertedIndex:
    """Chunks are named by their position in the list the index was built from."""

    postings: dict[str, dict[int, int]]  # word -> {chunk position: times it occurs}
    lengths: list[int]  # chunk position -> number of words


def build_inverted(texts: Sequence[str]) -> InvertedIndex:
    postings: dict[str, dict[int, int]] = {}
    lengths = []
    for position, text in enumerate(texts):
        words = tokenize(text)
        lengths.append(len(words))
        for word, count in Counter(words).items():
            postings.setdefault(word, {})[position] = count
    return InvertedIndex(postings, lengths)
