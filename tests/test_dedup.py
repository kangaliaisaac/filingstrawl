from dataclasses import replace
from datetime import date

from fakes import corpus, filing

from filingstrawl.chunk import Chunk, fingerprint
from filingstrawl.dedup import Groups, build_groups
from filingstrawl.edgar import Filing

TEXTS = ["alpha beta", "gamma delta", "ALPHA   beta", "alpha beta"]


def test_chunks_with_matching_fingerprints_share_a_group() -> None:
    index = corpus(TEXTS)
    assert index.groups.members == ((0, 2, 3), (1,))
    assert index.groups.group_of == (0, 1, 0, 0)
    assert index.groups.others(2) == (0, 3)
    assert index.groups.others(1) == ()


def test_the_group_starts_with_the_oldest_filing_then_the_smallest_id() -> None:
    base = filing("0000000000-00-000000")
    filings = [
        replace(base, filed=date(2025, 3, 1)),
        replace(base, filed=date(2024, 3, 1)),
        replace(base, filed=date(2024, 3, 1)),
    ]
    index = corpus(["same words", "same words", "same words"], filings=filings)
    assert index.groups.members == ((1, 2, 0),)  # ids 000001 and 000002 tie on date


def test_a_group_never_chains() -> None:
    chunks = [_chunk(i, f"text {i}") for i in range(3)]
    filings = {c.accession: _filing(c.accession) for c in chunks}
    close = {(0, 1), (1, 2)}  # a~b and b~c, but a is not close to c

    def duplicates(first: Chunk, later: Chunk) -> bool:
        return (int(first.text[-1]), int(later.text[-1])) in close

    assert build_groups(chunks, filings, duplicates).members == ((0, 1), (2,))


def test_groups_round_trip_through_json() -> None:
    groups = Groups.from_members([[0, 2], [1]])
    assert Groups.from_json(groups.to_json()) == groups


def _filing(accession: str) -> Filing:
    return replace(filing(accession), filed=date(2024, 1, 1))


def _chunk(number: int, text: str) -> Chunk:
    accession = f"0000000000-00-{number:06d}"
    return Chunk(
        f"{accession}/main.htm@0-{len(text)}",
        accession,
        "main.htm",
        "document",
        0,
        len(text),
        text,
        fingerprint(text),
    )
