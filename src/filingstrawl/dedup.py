"""Groups of duplicate chunks, built at index time (spec section 6).

Two chunks are duplicates when their fingerprints match, or when the Jaccard
similarity of their word 5-grams is at least 0.8 and they hold the same numbers.
Candidates are found with MinHash and locality-sensitive hashing, then confirmed on
the real similarity. Chunks are taken in order of filing date, then id; each joins
the first group whose first chunk it duplicates, or starts its own, so similarity
does not chain.
"""

import hashlib
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from filingstrawl.chunk import Chunk
from filingstrawl.edgar import Filing

DEDUP_VERSION = "1"
SHINGLE_WORDS = 5
THRESHOLD = 0.8
BANDS, ROWS = 16, 4  # 64 hash functions; a pair at Jaccard 0.8 is a candidate 99.9%
_MASK = (1 << 64) - 1

_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|"
    r"Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
# Dates and years are not figures: boilerplate that moves to a new year still collapses.
_DATE = re.compile(
    rf"\b{_MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?\b"
    rf"|\b{_MONTH}\.?,?\s+\d{{4}}\b"
    r"|\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/(?:\d{4}|\d{2})\b",
    re.IGNORECASE,
)
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


@dataclass(frozen=True)
class Groups:
    """The groups of one index, as chunk positions; the first of a group starts it."""

    members: tuple[tuple[int, ...], ...]
    group_of: tuple[int, ...]  # the group number of each chunk position

    def others(self, position: int) -> tuple[int, ...]:
        """The other members of a chunk's group, in group order."""
        return tuple(p for p in self.members[self.group_of[position]] if p != position)

    def to_json(self) -> str:
        return json.dumps([list(group) for group in self.members])

    @classmethod
    def from_members(cls, members: Sequence[Sequence[int]]) -> Groups:
        group_of = {p: n for n, group in enumerate(members) for p in group}
        return cls(
            tuple(tuple(group) for group in members),
            tuple(group_of[p] for p in range(len(group_of))),
        )

    @classmethod
    def from_json(cls, text: str) -> Groups:
        return cls.from_members(json.loads(text))


def _masked(text: str) -> str:
    """The text with each date and year replaced by one mark, so that a year or date
    that moves does not change the word 5-grams."""
    return _YEAR.sub("#", _DATE.sub("#", text))


def _words(text: str) -> list[str]:
    return _masked(text).casefold().split()


def shingles(text: str) -> frozenset[int]:
    """The hashes of the word 5-grams of a text (none when it has fewer than five)."""
    words = _words(text)
    return frozenset(
        _hash(" ".join(words[i : i + SHINGLE_WORDS]))
        for i in range(len(words) - SHINGLE_WORDS + 1)
    )


def _hash(value: str) -> int:
    return int.from_bytes(hashlib.blake2b(value.encode(), digest_size=8).digest())


_PERMUTATIONS = tuple(
    (_hash(f"multiplier {i}") | 1, _hash(f"offset {i}")) for i in range(BANDS * ROWS)
)


def signature(hashes: frozenset[int]) -> tuple[int, ...]:
    """The MinHash signature of a set of shingles: the smallest permuted hash of each
    of the 64 functions."""
    return tuple(min((a * h + b) & _MASK for h in hashes) for a, b in _PERMUTATIONS)


def _jaccard(a: frozenset[int], b: frozenset[int]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def jaccard(first: str, second: str) -> float:
    return _jaccard(shingles(first), shingles(second))


def figures(text: str) -> Counter[str]:
    """The numbers of a text, each with its count; years and dates are left out."""
    return Counter(m.replace(",", "") for m in _NUMBER.findall(_masked(text)))


Analysed = tuple[frozenset[int], Counter[str]]  # a text's 5-gram hashes and figures


def analyse(text: str) -> Analysed:
    return shingles(text), figures(text)


def same_passage(first: Analysed, second: Analysed) -> bool:
    """Similar enough in words, and the same figures the same number of times."""
    return _jaccard(first[0], second[0]) >= THRESHOLD and first[1] == second[1]


def near_duplicate(first: str, second: str) -> bool:
    return same_passage(analyse(first), analyse(second))


class _GroupStarts:
    """Finds the first group whose first chunk a new chunk duplicates.

    It keeps the text of each group's first chunk, and the shingles and figures of
    those that were a candidate at least once, so a chunk is hashed once and a start
    is analysed only when something might match it.
    """

    def __init__(self) -> None:
        self._by_fingerprint: dict[str, int] = {}
        self._by_band: dict[tuple[int, tuple[int, ...]], list[int]] = {}
        self._texts: list[str] = []
        self._analysed: dict[int, Analysed] = {}

    def find(self, chunk: Chunk) -> tuple[int | None, tuple[int, ...] | None]:
        """The group it joins, if any, and its signature (None without any 5-gram)."""
        found = self._by_fingerprint.get(chunk.fingerprint)
        hashes = shingles(chunk.text)
        if found is not None or not hashes:
            return found, None
        sign = signature(hashes)
        candidates = sorted(
            {
                group
                for band in range(BANDS)
                for group in self._by_band.get(self._key(sign, band), ())
            }
        )
        analysed = (hashes, figures(chunk.text))
        for group in candidates:
            if same_passage(self._analyse(group), analysed):
                return group, sign
        return None, sign

    def add(self, chunk: Chunk, sign: tuple[int, ...] | None) -> int:
        number = len(self._texts)
        self._texts.append(chunk.text)
        self._by_fingerprint[chunk.fingerprint] = number
        if sign is not None:
            for band in range(BANDS):
                self._by_band.setdefault(self._key(sign, band), []).append(number)
        return number

    def _analyse(self, group: int) -> Analysed:
        if group not in self._analysed:
            self._analysed[group] = analyse(self._texts[group])
        return self._analysed[group]

    @staticmethod
    def _key(sign: tuple[int, ...], band: int) -> tuple[int, tuple[int, ...]]:
        return band, sign[band * ROWS : (band + 1) * ROWS]


def build_groups(chunks: Sequence[Chunk], filings: Mapping[str, Filing]) -> Groups:
    """Group all the chunks of an index (a new filing can change which starts one)."""
    order = sorted(
        range(len(chunks)),
        key=lambda p: (filings[chunks[p].accession].filed, chunks[p].id),
    )
    starts = _GroupStarts()
    members: list[list[int]] = []
    for position in order:
        number, sign = starts.find(chunks[position])
        if number is None:
            number = starts.add(chunks[position], sign)
            members.append([])
        members[number].append(position)
    return Groups.from_members(members)
