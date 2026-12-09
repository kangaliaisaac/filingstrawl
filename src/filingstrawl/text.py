"""Canonical text: the one plain-text string each document becomes.

Every character span in the index refers to this string, so the same bytes must
always give the same text; `EXTRACTOR_VERSION` names the rules below.
"""

import re
from dataclasses import dataclass
from functools import cached_property
from html.parser import HTMLParser

EXTRACTOR_VERSION = "1"

# Content a reader never sees: hidden XBRL facts, scripts, styles, the head.
HIDDEN_TAGS = frozenset({"script", "style", "head", "ix:header"})
# Tags that end the current block (a blank line between blocks in the output).
BLOCK_TAGS = frozenset(
    {"p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "ul", "ol", "pre"}
)
VOID_TAGS = frozenset(
    {"br", "img", "hr", "meta", "link", "input", "area", "base", "col", "wbr"}
)
TABLE_PARTS = frozenset({"tr", "td", "th"})
SPACES = re.compile(r"\s+")  # also matches the non-breaking space


@dataclass(frozen=True)
class Block:
    """One block of the canonical text and where it sits in it."""

    start: int
    end: int
    text: str

    @cached_property
    def words(self) -> int:
        return len(self.text.split())


def split_blocks(text: str) -> list[Block]:
    """The blocks of a canonical text, which are separated by one blank line."""
    blocks, position = [], 0
    for part in text.split("\n\n"):
        blocks.append(Block(position, position + len(part), part))
        position += len(part) + 2
    return blocks


def _collapse(text: str) -> str:
    return SPACES.sub(" ", text).strip()


class _Visible(HTMLParser):
    """Visible text as blocks. A table is one block with one line per row."""

    def __init__(self) -> None:
        super().__init__()
        self.blocks: list[str] = []
        # Open tags with whether each is hidden, itself or through an ancestor.
        self._open: list[tuple[str, bool]] = []
        self._text: list[str] = []
        self._table = 0  # depth; text of a nested table joins the outer cell
        self._cells: list[str] = []
        self._rows: list[str] = []

    def _hidden(self) -> bool:
        return bool(self._open) and self._open[-1][1]

    def _flush_text(self) -> None:
        text = _collapse("".join(self._text))
        self._text = []
        if text:
            self.blocks.append(text)

    def _flush_cell(self) -> None:
        text = _collapse("".join(self._text))
        self._text = []
        if text:
            self._cells.append(text)

    def _flush_row(self) -> None:
        self._flush_cell()
        if self._cells:
            self._rows.append(" ".join(self._cells))
        self._cells = []

    def _flush_table(self) -> None:
        self._flush_row()
        if self._rows:
            self.blocks.append("\n".join(self._rows))
        self._rows = []

    def _break(self, tag: str) -> None:
        """A tag that ends a block, a table row or a table cell, opening or closing."""
        if tag in TABLE_PARTS:
            if self._table > 1:  # a nested table joins the outer cell
                self._text.append(" ")
            elif self._table and tag == "tr":
                self._flush_row()
            elif self._table:
                self._flush_cell()
        elif tag in BLOCK_TAGS:
            if self._table:
                self._text.append(" ")
            else:
                self._flush_text()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in VOID_TAGS:
            if tag == "br" and not self._hidden():
                self._text.append(" ")
            return
        style = (dict(attrs).get("style") or "").replace(" ", "").lower()
        hidden = self._hidden() or tag in HIDDEN_TAGS or "display:none" in style
        self._open.append((tag, hidden))
        if hidden:
            return
        if tag == "table":
            if not self._table:
                self._flush_text()
            self._table += 1
        else:
            self._break(tag)

    def handle_endtag(self, tag: str) -> None:
        was_hidden = self._hidden()
        for position in range(len(self._open) - 1, -1, -1):
            if self._open[position][0] == tag:
                # Hidden is a property of the element being closed, not of whatever
                # unclosed element happened to be open inside it.
                was_hidden = self._open[position][1]
                del self._open[position:]
                break
        if was_hidden:
            return
        if tag == "table" and self._table:
            self._table -= 1
            if not self._table:
                self._flush_table()
        else:
            self._break(tag)

    def handle_data(self, data: str) -> None:
        if not self._hidden():
            self._text.append(data)

    def finish(self) -> list[str]:
        """The blocks, after closing whatever a cut-off document left open."""
        self.close()
        if self._table:
            self._flush_table()
        self._flush_text()
        return self.blocks


def decode(data: bytes) -> str:
    """UTF-8, or Windows-1252 for the older filings that are not."""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def extract_text(data: bytes, name: str) -> str:
    """The canonical text of one document (HTML or plain text)."""
    text = decode(data)
    if name.lower().endswith(".txt"):
        blocks = [_collapse(paragraph) for paragraph in re.split(r"\n\s*\n", text)]
    else:
        parser = _Visible()
        parser.feed(text)
        blocks = parser.finish()
    return "\n\n".join(block for block in blocks if block)
