"""Sections: the runs of canonical text under an item heading, such as `Item 1A`."""

import re
from dataclasses import dataclass

# Forms whose primary document is organised by item headings. The others
# (`S-1`, `DEF 14A`, the late-filing notices) are all one `document` section: their
# "Item" lines are proposals or exhibits' parts, not a structure to search by.
ITEM_FORMS = frozenset({"10-K", "10-K/A", "10-Q", "10-Q/A", "8-K", "8-K/A"})
DOCUMENT = "document"
MAX_HEADING_WORDS = 25
# A table of contents is a run of this many heading-like blocks with next to no text
# between them; real headings are separated by the text of their section.
MIN_CONTENTS_RUN = 5
MAX_WORDS_BETWEEN = 40
HEADING = re.compile(r"item\s+(?:\d\.\d{2}|\d{1,2}[a-c]?)(?![0-9a-z])", re.IGNORECASE)
CONTINUED = re.compile(r"\(\s*continued\s*\)\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class Section:
    """A span of the canonical text, heading included, with the heading as its label."""

    label: str
    start: int
    end: int


@dataclass(frozen=True)
class _Block:
    start: int
    end: int
    text: str

    @property
    def words(self) -> int:
        return len(self.text.split())


def _blocks(text: str) -> list[_Block]:
    blocks, position = [], 0
    for part in text.split("\n\n"):
        blocks.append(_Block(position, position + len(part), part))
        position += len(part) + 2
    return blocks


def _heading_blocks(blocks: list[_Block]) -> list[int]:
    """Indexes of the blocks that look like a heading, table of contents excluded."""
    candidates = [
        i
        for i, block in enumerate(blocks)
        if HEADING.match(block.text) and block.words <= MAX_HEADING_WORDS
    ]
    runs: list[list[int]] = []
    for index in candidates:
        between = (
            sum(b.words for b in blocks[runs[-1][-1] + 1 : index]) if runs else None
        )
        if between is not None and between < MAX_WORDS_BETWEEN:
            runs[-1].append(index)
        else:
            runs.append([index])
    return [i for run in runs if len(run) < MIN_CONTENTS_RUN for i in run]


def find_sections(text: str, form: str, *, is_primary: bool) -> list[Section]:
    """The sections of one document, covering all of its text without a gap.

    Text before the first heading, and every document that has no recognised
    headings, is the section `document`.
    """
    if not text:
        return []
    blocks = _blocks(text)
    headings = _heading_blocks(blocks) if form in ITEM_FORMS and is_primary else []
    # A page header such as "Item 1. BUSINESS (Continued)" continues its section.
    starts = [i for i in headings if not CONTINUED.search(blocks[i].text)]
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
