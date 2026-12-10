"""Sections: the runs of canonical text under an item heading, such as `Item 1A`."""

import itertools
import re
from dataclasses import dataclass

from filingstrawl.text import Block, split_blocks

# Forms whose primary document is organised by item headings. The others
# (`S-1`, `DEF 14A`, the late-filing notices) are all one `document` section: their
# "Item" lines are proposals or exhibits' parts, not a structure to search by.
ITEM_FORMS = frozenset({"10-K", "10-K/A", "10-Q", "10-Q/A", "8-K", "8-K/A"})
DOCUMENT = "document"
MAX_HEADING_WORDS = 25
# A table of contents is a run of heading-like blocks with next to no text between
# them, whose items the body then repeats as headings. Short real items that follow
# each other (Items 10 to 14 of a 10-K just point to the proxy statement) look the
# same but are not repeated later, so they stay headings.
MIN_CONTENTS_RUN = 3
MAX_WORDS_BETWEEN = 40
# What may stand between the headings of a contents list (or a cross-reference
# index): a page number or range, a roman numeral, `F-3`, `Page 3`, a part name with
# an optional title. Real items have text between them, even if only "None.".
PAGE_REFERENCE = re.compile(
    r"\d{1,3}(?:\s*[-\u2013\u2014]\s*\d{1,3})?"
    r"|(?=[ivx])x{0,3}(?:ix|iv|v?i{0,3})"
    r"|[a-z]-\d{1,3}(?:\s*[-\u2013\u2014]\s*[a-z]?-?\d{1,3})?"
    r"|pages?\s+\d{1,3}(?:\s*[-\u2013\u2014]\s*\d{1,3})?"
    r"|\S*\.{3,}\s*\d{1,3}"
    r"|part\s+[ivx]+(?:\s*[-\u2013\u2014.:]\s*(?!item\b)[a-z][a-z ,&']{0,60})?",
    re.IGNORECASE,
)
HEADING = re.compile(
    r"item\s+(?P<number>\d\.\d{2}|\d{1,2}[a-c]?)(?![0-9a-z])", re.IGNORECASE
)
CONTINUED = re.compile(r"\(\s*continued\s*\)\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class Section:
    """A span of the canonical text, heading included, with the heading as its label."""

    label: str
    start: int
    end: int


def _item(block: Block) -> str:
    """The item number of a heading block, such as `1a` or `4.02`."""
    found = HEADING.match(block.text)
    return found.group("number").lower() if found else ""


def _runs(blocks: list[Block], candidates: list[int]) -> list[list[int]]:
    """Candidates that follow each other closely, cut where an item repeats."""
    runs: list[list[int]] = []
    items: set[str] = set()
    for index in candidates:
        item = _item(blocks[index])
        gap = sum(b.words for b in blocks[runs[-1][-1] + 1 : index]) if runs else None
        if gap is not None and gap < MAX_WORDS_BETWEEN and item not in items:
            runs[-1].append(index)
            items.add(item)
        else:
            runs.append([index])
            items = {item}
    return runs


def _row_ends_in_a_page(blocks: list[Block], first: int, second: int) -> bool:
    """Whether only a page reference lies between two headings of a run.

    With no block between them, the page reference has to close the first heading
    itself (`Item 1A. Risk Factors 12`): headings stacked above one paragraph (several
    8-K items answered together) have nothing between them either.
    """
    between = [blocks[i].text.strip() for i in range(first + 1, second)]
    if between:
        return all(PAGE_REFERENCE.fullmatch(text) for text in between)
    return bool(PAGE_REFERENCE.fullmatch(blocks[first].text.split()[-1]))


def _is_dense(blocks: list[Block], run: list[int]) -> bool:
    """Headings with only page references between them, at least MIN_CONTENTS_RUN."""
    return len(run) >= MIN_CONTENTS_RUN and all(
        _row_ends_in_a_page(blocks, a, b) for a, b in itertools.pairwise(run)
    )


def _heading_blocks(blocks: list[Block]) -> list[int]:
    """Indexes of the blocks that are headings: no page headers, no contents list."""
    candidates = [
        i
        for i, block in enumerate(blocks)
        if HEADING.match(block.text)
        and block.words <= MAX_HEADING_WORDS
        and not CONTINUED.search(block.text)
    ]
    runs = [r for r in _runs(blocks, candidates) if not _is_dense(blocks, r)]
    headings = []
    for position, run in enumerate(runs):
        later = {_item(blocks[i]) for after in runs[position + 1 :] for i in after}
        repeated = sum(_item(blocks[i]) in later for i in run)
        if len(run) < MIN_CONTENTS_RUN or 2 * repeated < len(run):
            headings += run
    return headings


def find_sections(text: str, form: str, *, is_primary: bool) -> list[Section]:
    """The sections of one document, covering all of its text without a gap.

    Text before the first heading, and every document that has no recognised
    headings, is the section `document`.
    """
    if not text:
        return []
    blocks = split_blocks(text)
    # A page header such as "Item 1. BUSINESS (Continued)" is not a heading: it
    # continues the section it repeats.
    starts = _heading_blocks(blocks) if form in ITEM_FORMS and is_primary else []
    if not starts:
        return [Section(DOCUMENT, 0, len(text))]
    cuts = [blocks[i].start for i in starts] + [len(text)]
    sections = [
        Section(" ".join(blocks[i].text.split()), start, end)
        for i, start, end in zip(starts, cuts[:-1], cuts[1:], strict=True)
    ]
    if cuts[0] > 0:
        sections.insert(0, Section(DOCUMENT, 0, cuts[0]))
    return sections
