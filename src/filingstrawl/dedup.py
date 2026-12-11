"""Groups of duplicate chunks, built at index time (spec section 6).

Chunks are taken in order of filing date, then id. Each joins the first group whose
first chunk it duplicates, or starts its own, so similarity does not chain.
"""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from filingstrawl.chunk import Chunk
from filingstrawl.edgar import Filing

DEDUP_VERSION = "1"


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


def build_groups(
    chunks: Sequence[Chunk],
    filings: Mapping[str, Filing],
    duplicates: Callable[[Chunk, Chunk], bool] | None = None,
) -> Groups:
    """Group the chunks; `duplicates(first, later)` is checked against group starts."""
    order = sorted(
        range(len(chunks)),
        key=lambda p: (filings[chunks[p].accession].filed, chunks[p].id),
    )
    members: list[list[int]] = []
    start_of: dict[str, int] = {}  # fingerprint of a group's first chunk -> its group
    for position in order:
        chunk = chunks[position]
        number = start_of.get(chunk.fingerprint)
        if number is None and duplicates is not None:
            number = next(
                (
                    n
                    for n, group in enumerate(members)
                    if duplicates(chunks[group[0]], chunk)
                ),
                None,
            )
        if number is None:
            number = len(members)
            members.append([])
            start_of[chunk.fingerprint] = number
        members[number].append(position)
    return Groups.from_members(members)
