"""Where fetched documents are kept, so none is fetched twice."""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from filingstrawl.atomic import write_atomically
from filingstrawl.edgar import Filing, filing_from_json, filing_to_json

# Names come from the network: only plain file names under one accession folder.
SAFE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.(?i:htm|html|txt)")
SAFE_ACCESSION = re.compile(r"[0-9]{10}-[0-9]{2}-[0-9]{6}")


class UnsafeNameError(ValueError):
    """An accession or document name that could leave the cache folder."""


class DocumentCache(Protocol):
    def get(self, accession: str, name: str) -> bytes | None: ...

    def put(self, accession: str, name: str, data: bytes) -> None: ...


def check_name(accession: str, name: str) -> None:
    if not SAFE_ACCESSION.fullmatch(accession) or not SAFE_NAME.fullmatch(name):
        msg = f"refusing to cache {accession!r} / {name!r}: not a plain document name"
        raise UnsafeNameError(msg)


class CorruptFilingLogError(RuntimeError):
    """`filings.json` cannot be read; the documents are cached, so fetch rebuilds it."""


@dataclass(frozen=True)
class FilingRecord:
    """A filing that was fetched and the names of the documents taken for it."""

    filing: Filing
    documents: tuple[str, ...]


def record_to_json(record: FilingRecord) -> dict[str, Any]:
    return {**filing_to_json(record.filing), "documents": list(record.documents)}


def record_from_json(item: Mapping[str, Any]) -> FilingRecord:
    return FilingRecord(filing_from_json(item), tuple(item["documents"]))


class FilingLog:
    """The fetched filings, in `<root>/filings.json`, so indexing needs no network."""

    def __init__(self, root: Path) -> None:
        self._path = root / "filings.json"

    def records(self) -> list[FilingRecord]:
        if not self._path.is_file():
            return []
        try:
            items = json.loads(self._path.read_text())
            if not isinstance(items, list):
                msg = "not a list of filings"
                raise TypeError(msg)  # reported below, with the file's name
            return [record_from_json(item) for item in items]
        except (ValueError, KeyError, TypeError) as error:
            msg = f"{self._path} cannot be read ({error!r}); delete it and run fetch"
            raise CorruptFilingLogError(msg) from error

    def record(self, filing: Filing, documents: list[str]) -> None:
        """Add or replace a filing's record; the file is replaced in one step."""
        kept = [r for r in self.records() if r.filing.accession != filing.accession]
        kept.append(FilingRecord(filing, tuple(documents)))
        kept.sort(key=lambda r: (r.filing.cik, r.filing.filed, r.filing.accession))
        text = json.dumps([record_to_json(r) for r in kept], indent=1)
        write_atomically(self._path, text.encode())


class DiskCache:
    """Documents under `<root>/documents/<accession>/<name>`; never committed."""

    def __init__(self, root: Path) -> None:
        self._root = root / "documents"
        self.log = FilingLog(root)

    def get(self, accession: str, name: str) -> bytes | None:
        check_name(accession, name)
        path = self._root / accession / name
        return path.read_bytes() if path.is_file() else None

    def put(self, accession: str, name: str, data: bytes) -> None:
        check_name(accession, name)
        path = self._root / accession / name
        write_atomically(path, data)
