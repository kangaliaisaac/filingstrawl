"""Filings as EDGAR describes them, and the rules for which documents to take."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from html.parser import HTMLParser
from typing import Any

NEEDED_FORMS = frozenset(
    {
        "10-K",
        "10-K/A",
        "10-Q",
        "10-Q/A",
        "NT 10-K",
        "NT 10-Q",
        "8-K",
        "8-K/A",
        "S-1",
        "S-1/A",
        "DEF 14A",
    }
)

# Forms whose substance often sits in an exhibit, and the exhibit type taken.
EXHIBIT_TAKEN = {"8-K": "EX-99", "8-K/A": "EX-99", "10-K": "EX-13", "10-K/A": "EX-13"}

SUBMISSIONS_URL = "https://data.sec.gov/submissions/"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/"


class InvalidFiltersError(ValueError):
    """Filters that cannot select anything, or that ask for more than v0.1 takes."""


class MalformedHistoryError(ValueError):
    """EDGAR sent a filing history that does not have the documented shape."""

    def __init__(self, detail: str) -> None:
        super().__init__(f"unexpected response: {detail}")


class UnsupportedFormError(InvalidFiltersError):
    """A form outside the v0.1 list: add a test for it before fetching it."""


@dataclass(frozen=True)
class Filters:
    """What to ingest: companies, forms and a filing-date range (both ends kept)."""

    ciks: frozenset[int]
    forms: frozenset[str]
    start: date
    end: date

    def __post_init__(self) -> None:
        if self.start > self.end:
            msg = f"the date range is empty: {self.start} is after {self.end}"
            raise InvalidFiltersError(msg)
        unknown = sorted(self.forms - NEEDED_FORMS)
        if unknown:
            msg = (
                f"form {', '.join(unknown)} is not in the v0.1 list; "
                f"use one of {', '.join(sorted(NEEDED_FORMS))}"
            )
            raise UnsupportedFormError(msg)


@dataclass(frozen=True)
class Filing:
    cik: int
    company: str
    accession: str
    form: str
    filed: date
    report: date | None
    primary_document: str


def filing_to_json(filing: Filing) -> dict[str, Any]:
    return {
        "cik": filing.cik,
        "company": filing.company,
        "accession": filing.accession,
        "form": filing.form,
        "filed": filing.filed.isoformat(),
        "report": filing.report.isoformat() if filing.report else "",
        "primary_document": filing.primary_document,
    }


def filing_from_json(data: Mapping[str, Any]) -> Filing:
    return Filing(
        cik=data["cik"],
        company=data["company"],
        accession=data["accession"],
        form=data["form"],
        filed=date.fromisoformat(data["filed"]),
        report=date.fromisoformat(data["report"]) if data["report"] else None,
        primary_document=data["primary_document"],
    )


@dataclass(frozen=True)
class Document:
    accession: str
    name: str
    url: str
    data: bytes


@dataclass(frozen=True)
class IndexRow:
    """One line of a filing's index page: a document's name and its type."""

    name: str
    kind: str


def submissions_url(cik: int) -> str:
    return f"{SUBMISSIONS_URL}CIK{cik:010d}.json"


def document_url(filing: Filing, name: str) -> str:
    folder = filing.accession.replace("-", "")
    return f"{ARCHIVE_URL}{filing.cik}/{folder}/{name}"


def index_name(filing: Filing) -> str:
    return f"{filing.accession}-index.htm"


# The order is the unpacking order in parse_filings.
BLOCK_COLUMNS = (
    "form",
    "filingDate",
    "reportDate",
    "accessionNumber",
    "primaryDocument",
)


def check_block(block: object) -> Mapping[str, Sequence[str]]:
    """A history block as parallel columns of text, all of one length."""
    if not isinstance(block, Mapping):
        raise MalformedHistoryError("a history block is not an object")
    lengths = set()
    for key in BLOCK_COLUMNS:
        column = block.get(key)
        if not isinstance(column, list) or not all(isinstance(v, str) for v in column):
            raise MalformedHistoryError(f"column {key!r} is not a list of text")
        lengths.add(len(column))
    if len(lengths) > 1:
        raise MalformedHistoryError("the columns of a history block differ in length")
    return block


def _is_file_entry(entry: object) -> bool:
    keys = ("name", "filingFrom", "filingTo")
    return isinstance(entry, Mapping) and all(
        isinstance(entry.get(k), str) for k in keys
    )


def check_history(history: object) -> Mapping[str, Any]:
    """A submissions response: a name, a recent block and a list of older files."""
    if not isinstance(history, Mapping):
        raise MalformedHistoryError("the history is not an object")
    filings = history.get("filings")
    if not isinstance(history.get("name"), str) or not isinstance(filings, Mapping):
        raise MalformedHistoryError("the history has no company name or filings")
    files = filings.get("files")
    if not isinstance(files, list) or not all(_is_file_entry(f) for f in files):
        raise MalformedHistoryError("the list of older history files is malformed")
    for entry in files:  # whatever the filters, the same history gets the same verdict
        _day(entry["filingFrom"])
        _day(entry["filingTo"])
    check_block(filings.get("recent"))
    return history


def _day(text: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError as error:
        raise MalformedHistoryError(f"{text!r} is not a date") from error


def older_history_names(
    history: Mapping[str, Mapping[str, Any]], filters: Filters
) -> list[str]:
    """The older-history files that can hold filings in the filters' date range."""
    return [
        older["name"]
        for older in history["filings"]["files"]
        if _day(older["filingTo"]) >= filters.start
        and _day(older["filingFrom"]) <= filters.end
    ]


def parse_filings(
    block: Mapping[str, Sequence[str]], cik: int, company: str, filters: Filters
) -> list[Filing]:
    """The filings of one history block (parallel arrays) that match the filters."""
    rows = zip(*(block[column] for column in BLOCK_COLUMNS), strict=True)
    return [
        Filing(
            cik=cik,
            company=company,
            accession=accession,
            form=form,
            filed=_day(filed),
            report=_day(report) if report else None,
            primary_document=primary,
        )
        for form, filed, report, accession, primary in rows
        if form in filters.forms and filters.start <= _day(filed) <= filters.end
    ]


class _IndexPage(HTMLParser):
    """Collects (document name, type) from the rows of a filing index page."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[IndexRow] = []
        self._cells: list[str] = []
        self._href = ""
        self._in_cell = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self._cells, self._href = [], ""
        elif tag == "td":
            self._in_cell = True
            self._cells.append("")
        elif tag == "a" and self._in_cell and not self._href:
            self._href = dict(attrs).get("href") or ""

    def handle_endtag(self, tag: str) -> None:
        if tag == "td":
            self._in_cell = False
        elif tag == "tr" and len(self._cells) >= 4 and self._href:  # noqa: PLR2004
            name = self._href.rsplit("/", 1)[-1]
            self.rows.append(IndexRow(name, self._cells[3].strip()))

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cells[-1] += data


def parse_index(html: str) -> list[IndexRow]:
    page = _IndexPage()
    page.feed(html)
    return page.rows


def needs_index(form: str) -> bool:
    return form in EXHIBIT_TAKEN


def exhibits_taken(form: str, rows: Sequence[IndexRow]) -> list[str]:
    """The exhibits the form's rule asks for: the wanted type and its numbered parts."""
    wanted = EXHIBIT_TAKEN.get(form)
    return [
        row.name
        for row in rows
        if wanted and (row.kind == wanted or row.kind.startswith(wanted + "."))
    ]


def documents_to_take(filing: Filing, rows: Sequence[IndexRow]) -> list[str]:
    """The primary document first, then the exhibits the form's rule asks for."""
    exhibits = exhibits_taken(filing.form, rows)
    return list(dict.fromkeys([filing.primary_document, *exhibits]))
