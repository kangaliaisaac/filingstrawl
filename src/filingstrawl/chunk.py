"""Chunks: the passages the index is made of, cut from the canonical text."""

import hashlib
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from filingstrawl.sections import Section
from filingstrawl.text import Block, split_blocks

# Bump it when the way text is cut changes, and when sections.py's heading rules
# change: a stale chunk would otherwise be reused from the previous build.
CHUNKER_VERSION = "1"
MAX_WORDS = 350  # whitespace-separated words per chunk
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
WORD = re.compile(r"\S+")


@dataclass(frozen=True)
class Chunk:
    """A span of one document's canonical text, inside one section."""

    id: str
    accession: str
    document: str
    section: str
    start: int
    end: int
    text: str
    fingerprint: str


def fingerprint(text: str) -> str:
    """SHA-256 of the case-folded, whitespace-collapsed text."""
    return hashlib.sha256(" ".join(text.casefold().split()).encode()).hexdigest()


def _between(text: str, cuts: Iterator[re.Match[str]]) -> Iterator[tuple[int, int]]:
    """The non-empty stretches of `text` between the matches of a separator."""
    position = 0
    for match in cuts:
        if match.start() > position:
            yield position, match.start()
        position = match.end()
    if position < len(text):
        yield position, len(text)


def _sentences(text: str) -> Iterator[tuple[int, int]]:
    return _between(text, SENTENCE_END.finditer(text))


def _lines(text: str) -> Iterator[tuple[int, int]]:
    return _between(text, re.finditer(r"\n+", text))


def _words(text: str) -> Iterator[tuple[int, int]]:
    return ((m.start(), m.end()) for m in WORD.finditer(text))


# From the coarsest unit to the finest: a piece too long for one is cut by the next.
# Lines come first because only a table has them, one row each, and a row can hold
# a full stop ("Inc. 120") that is not the end of a sentence.
SPLITTERS: tuple[Callable[[str], Iterator[tuple[int, int]]], ...] = (
    _lines,
    _sentences,
    _words,
)


def _pieces(text: str, base: int, level: int = 0) -> list[tuple[int, int]]:
    """Spans of at most MAX_WORDS words that together cover `text`'s units."""
    pieces: list[tuple[int, int]] = []
    group: tuple[int, int, int] | None = None  # start, end, words
    for start, end in SPLITTERS[level](text):
        count = len(text[start:end].split())
        if count > MAX_WORDS:
            if group:
                pieces.append((base + group[0], base + group[1]))
                group = None
            pieces += _pieces(text[start:end], base + start, level + 1)
        elif group and group[2] + count <= MAX_WORDS:
            group = (group[0], end, group[2] + count)
        else:
            if group:
                pieces.append((base + group[0], base + group[1]))
            group = (start, end, count)
    if group:
        pieces.append((base + group[0], base + group[1]))
    return pieces


def _spans(blocks: list[Block]) -> list[tuple[int, int]]:
    """Whole blocks packed up to MAX_WORDS; a block that is too long is cut."""
    spans: list[tuple[int, int]] = []
    group: tuple[int, int, int] | None = None  # start, end, words
    for block in blocks:
        if block.words > MAX_WORDS:
            if group:
                spans.append(group[:2])
                group = None
            spans += _pieces(block.text, block.start)
        elif group and group[2] + block.words <= MAX_WORDS:
            group = (group[0], block.end, group[2] + block.words)
        else:
            if group:
                spans.append(group[:2])
            group = (block.start, block.end, block.words)
    if group:
        spans.append(group[:2])
    return spans


def chunk_document(
    accession: str, document: str, text: str, sections: list[Section]
) -> list[Chunk]:
    """The chunks of one document: none crosses a section, none overlaps another."""
    blocks = split_blocks(text) if text else []
    chunks = []
    for section in sections:
        inside = [b for b in blocks if section.start <= b.start < section.end]
        for start, end in _spans(inside):
            piece = text[start:end]
            chunks.append(
                Chunk(
                    id=f"{accession}/{document}@{start}-{end}",
                    accession=accession,
                    document=document,
                    section=section.label,
                    start=start,
                    end=end,
                    text=piece,
                    fingerprint=fingerprint(piece),
                )
            )
    return chunks
