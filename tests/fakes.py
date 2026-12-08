"""Offline stand-ins for the network and the clock."""

import json
from collections.abc import Mapping
from datetime import date
from pathlib import Path

from filingstrawl.edgar import Filing


class FakeClock:
    """Time that moves only when something sleeps."""

    def __init__(self) -> None:
        self.time = 0.0
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.time

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.time += seconds


class ScriptedTransport:
    """Answers each URL from a script: a list of (status, body) per URL, in order."""

    def __init__(self, script: Mapping[str, list[tuple[int, bytes]]]) -> None:
        self._script = {url: list(replies) for url, replies in script.items()}
        self.calls: list[tuple[str, Mapping[str, str]]] = []

    def __call__(self, url: str, headers: Mapping[str, str]) -> tuple[int, bytes]:
        self.calls.append((url, headers))
        replies = self._script.get(url)
        if not replies:
            return 404, b""
        return replies.pop(0) if len(replies) > 1 else replies[0]


FIXTURES = Path(__file__).parent / "fixtures"


def fixture_bytes(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def filing_from_row(row: dict[str, str | int]) -> Filing:
    return Filing(
        cik=int(row["cik"]),
        company=str(row["company"]),
        accession=str(row["accession"]),
        form=str(row["form"]),
        filed=date.fromisoformat(str(row["filed"])),
        report=date.fromisoformat(str(row["report"])) if row["report"] else None,
        primary_document=str(row["primary_document"]),
    )


def recorded_filing(accession: str) -> Filing:
    """A filing of the recorded corpus listing, by accession number."""
    rows = json.loads(fixture_bytes("corpus.json"))
    return filing_from_row(next(r for r in rows if r["accession"] == accession))


class MemoryCache:
    """A document cache in a dict, for tests."""

    def __init__(self) -> None:
        self._documents: dict[tuple[str, str], bytes] = {}

    def get(self, accession: str, name: str) -> bytes | None:
        return self._documents.get((accession, name))

    def put(self, accession: str, name: str, data: bytes) -> None:
        self._documents[(accession, name)] = data
