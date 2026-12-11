"""Offline stand-ins for the network and the clock."""

import hashlib
import itertools
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import cast

from loomcore import ModelRequest
from loomcore.events import JsonObject

from filingstrawl.cache import FilingRecord
from filingstrawl.chunk import MAX_WORDS, Chunk, fingerprint
from filingstrawl.edgar import Filing
from filingstrawl.embed import EmbeddingError, EmbeddingIdentity, InputType
from filingstrawl.index import Index, index_from_texts
from filingstrawl.sections import Section
from filingstrawl.vectors import EMPTY, VectorStore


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


class FakeEmbedder:
    """A deterministic embedder that records what it was asked, and costs nothing."""

    def __init__(
        self,
        version: str = "1",
        dimension: int = 8,
        *,
        broken: bool = False,
        fail_on_call: int | None = None,
    ) -> None:
        self.version = version
        self.dimension = dimension
        self.broken = broken
        self.fail_on_call = fail_on_call  # the 1-based embed call that fails
        self.counted: list[int] = []
        self.calls: list[list[str]] = []  # the texts of each embed call

    def identity(self, input_type: InputType) -> EmbeddingIdentity:
        return EmbeddingIdentity(
            "fake-embed", self.dimension, "int8", input_type, self.version
        )

    def count_tokens(self, texts: Sequence[str]) -> int:
        self.counted.append(sum(len(text.split()) for text in texts))
        return self.counted[-1]

    def embed(self, texts: Sequence[str], input_type: InputType) -> list[bytes]:
        self.calls.append(list(texts))
        if self.broken or self.fail_on_call == len(self.calls):
            msg = "the embedding service is down"
            raise EmbeddingError(msg)
        return [
            hashlib.sha256(f"{text}|{input_type}".encode()).digest()[: self.dimension]
            for text in texts
        ]

    @property
    def embedded(self) -> list[str]:
        return [text for call in self.calls for text in call]


ACCESSION = "0000093410-25-000009"
NAME = "a.htm"


def check_chunk_invariants(
    text: str,
    chunks: list[Chunk],
    sections: list[Section],
    accession: str = ACCESSION,
    name: str = NAME,
) -> None:
    for chunk in chunks:
        assert chunk.text == text[chunk.start : chunk.end]
        assert 0 < len(chunk.text.split()) <= MAX_WORDS
        assert chunk.id == f"{accession}/{name}@{chunk.start}-{chunk.end}"
        assert chunk.fingerprint == fingerprint(chunk.text)
        home = [s for s in sections if s.label == chunk.section]
        assert any(s.start <= chunk.start and chunk.end <= s.end for s in home)
    for before, after in itertools.pairwise(chunks):
        assert before.end <= after.start  # no overlap, in order
    # nothing is lost: the same words, in the same order
    assert " ".join(c.text for c in chunks).split() == text.split()


BODY = " ".join(f"word{i}" for i in range(60))


def html(*paragraphs: str) -> bytes:
    return "".join(f"<div>{p}</div>" for p in paragraphs).encode()


def filing(accession: str, form: str = "8-K") -> Filing:
    return Filing(
        cik=7084,
        company="ARCHER-DANIELS-MIDLAND CO",
        accession=accession,
        form=form,
        filed=date(2024, 11, 4),
        report=None,
        primary_document="main.htm",
    )


class World:
    """Two filings in a cache, and the records that say what was fetched."""

    def __init__(self) -> None:
        self.cache = MemoryCache()
        self.records: list[FilingRecord] = []
        self.add("0000007084-24-000001", html("Cover", "Item 2.02 Results", BODY))
        self.add(
            "0000007084-24-000002",
            html("Item 4.02 Non-Reliance", "restated " + BODY),
            exhibit=html("Press release about the restatement"),
        )

    def add(self, accession: str, main: bytes, exhibit: bytes | None = None) -> None:
        names = ["main.htm"]
        self.cache.put(accession, "main.htm", main)
        if exhibit:
            names.append("ex99.htm")
            self.cache.put(accession, "ex99.htm", exhibit)
        self.records = [r for r in self.records if r.filing.accession != accession]
        self.records.append(FilingRecord(filing(accession), tuple(names)))


def corpus(
    texts: Sequence[str],
    *,
    filings: Sequence[Filing] | None = None,
    vectors: Sequence[bytes] | None = None,
) -> Index:
    """An index with a one-chunk document per text, at positions 0, 1, ...

    `filings` replaces the default filing of each; `vectors` (one per text) gives the
    chunks vectors of the identity `corpus_identity()`.
    """
    records, by_key = [], {}
    for i, text in enumerate(texts):
        accession = f"0000000000-00-{i:06d}"
        base = filing(accession)
        given = filings[i] if filings else base
        record = FilingRecord(
            replace(given, accession=accession, primary_document="main.htm"),
            ("main.htm",),
        )
        records.append(record)
        by_key[(accession, "main.htm")] = text
    store = EMPTY
    if vectors:
        store = VectorStore(
            corpus_identity(),
            {fingerprint(t): v for t, v in zip(texts, vectors, strict=True)},
        )
    return index_from_texts(Path(), records, by_key, store)


def corpus_identity(input_type: InputType = "document") -> EmbeddingIdentity:
    return EmbeddingIdentity("fake-embed", 2, "int8", input_type, "1")


def vec(*numbers: int) -> bytes:
    """A vector of signed bytes."""
    return bytes(n & 0xFF for n in numbers)


Step = JsonObject | Callable[[ModelRequest], JsonObject]


def reply(n: int, name: str, output_tokens: int = 20, **args: object) -> JsonObject:
    """A model reply that calls a tool (`finish` included)."""
    return {
        "id": f"msg_{n}",
        "model": "claude-sonnet-5-5",
        "role": "assistant",
        "content": [
            {
                "type": "tool_use",
                "id": f"t{n}",
                "name": name,
                "input": cast("JsonObject", args),
            }
        ],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 100, "output_tokens": output_tokens},
    }


class Script:
    """A model that plays its steps in order and keeps every request it was sent."""

    def __init__(self, steps: Sequence[Step]) -> None:
        self.steps = list(steps)
        self.seen: list[ModelRequest] = []

    def __call__(self, request: ModelRequest) -> JsonObject:
        self.seen.append(request)
        step = self.steps.pop(0)
        return step(request) if callable(step) else step


def last_tool_data(request: ModelRequest) -> object:
    """The JSON the last tool result carries, read out of its `tool_data` tags."""
    content = request.messages[-1]["content"]
    assert isinstance(content, list)
    block = content[0]
    assert isinstance(block, dict)
    text = str(block["content"])
    return json.loads(re.search(r"<tool_data[^>]*>\n(.*)\n</tool_data", text, re.S)[1])  # type: ignore[index]
