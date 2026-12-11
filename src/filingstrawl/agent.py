"""The thin agent (spec section 7): the three functions of section 5 as read-only
loomcore tools, and the check that decides whether a run's result may stand.

This is the only module that imports loomcore; the engine does not.
"""

from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from loomcore.replay import RunState
from loomcore.tools import ToolError
from loomcore.verify import Verdict

from filingstrawl.search import (
    Citation,
    Hit,
    Passage,
    Searcher,
    SearchFilters,
    UnknownPassageError,
)

ANSWERED = "answered"
NOT_IN_CORPUS = "not_in_corpus"
STOPPED = "stopped"
NOT_IN_CORPUS_ANSWER = "not in the corpus"
HITS = 5  # passages a `search` call returns
VERIFIER = "filingstrawl-citations"


class RejectedResultError(ValueError):
    """The run's result may not stand; the message says what to fix."""


@dataclass(frozen=True)
class AgentResult:
    """How a run ends: a status, the answer and the chunk ids it relies on."""

    status: str
    answer: str
    chunk_ids: tuple[str, ...]


def stopped() -> AgentResult:
    """A run that reached a cap, the turn limit or a failed check: no answer. Only the
    code makes this; the model cannot."""
    return AgentResult(STOPPED, "", ())


def not_in_corpus() -> AgentResult:
    """The run found no passage that answers the question."""
    return AgentResult(NOT_IN_CORPUS, NOT_IN_CORPUS_ANSWER, ())


@dataclass
class Retrieval:
    """What a run has retrieved so far: the chunk ids it was shown, and how many
    `search` calls it made. A cited id must be in `ids`."""

    ids: set[str] = field(default_factory=set)
    searches: int = 0


def _fields(raw: object) -> tuple[str, str, tuple[str, ...]]:
    """The status, answer and distinct chunk ids of a result of the right shape."""
    if not isinstance(raw, dict):
        msg = "the result must be an object with status, answer and chunk_ids"
        raise RejectedResultError(msg)
    status, answer = raw.get("status"), raw.get("answer", "")
    ids = raw.get("chunk_ids", [])
    if status not in (ANSWERED, NOT_IN_CORPUS, STOPPED):
        msg = f"status must be {ANSWERED!r} or {NOT_IN_CORPUS!r}, not {status!r}"
        raise RejectedResultError(msg)
    if not isinstance(answer, str):
        raise RejectedResultError("answer must be a string")
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise RejectedResultError("chunk_ids must be a list of chunk id strings")
    return status, answer, tuple(dict.fromkeys(ids))  # once each, in order


def check_result(raw: object, retrieved: Collection[str]) -> AgentResult:
    """The typed result a `finish` value holds, or `RejectedResultError`.

    It rejects a chunk id the run did not retrieve, an `answered` result with no id
    and a `not_in_corpus` or `stopped` result with any.
    """
    status, answer, cited = _fields(raw)
    if status != ANSWERED:
        if cited:
            msg = f"a {status} result cites no chunk ids"
            raise RejectedResultError(msg)
        return stopped() if status == STOPPED else not_in_corpus()
    if not cited:
        msg = "an answered result must cite the chunk ids it relies on"
        raise RejectedResultError(msg)
    if not answer.strip():
        raise RejectedResultError("an answered result needs an answer")
    unknown = [i for i in cited if i not in retrieved]
    if unknown:
        msg = f"cited chunk ids this run did not retrieve: {', '.join(unknown)}"
        raise RejectedResultError(msg)
    return AgentResult(ANSWERED, answer, cited)


def model_result(raw: object, retrieved: Collection[str]) -> AgentResult:
    """`check_result` for what the model itself says: it may answer or say the corpus
    does not answer, and may not declare the run stopped."""
    result = check_result(raw, retrieved)
    if result.status == STOPPED:
        msg = f"status must be {ANSWERED!r} or {NOT_IN_CORPUS!r}: the code sets stopped"
        raise RejectedResultError(msg)
    return result


def verifier(retrieval: Retrieval) -> Callable[[RunState], Verdict]:
    """The `finish` verifier: a bad result goes back to the model to fix. The check
    runs again on the finished run, so it does not rest on this hook alone."""

    def verify(state: RunState) -> Verdict:
        raw = state.finishing[1] if state.finishing else None
        try:
            model_result(raw, retrieval.ids)
        except RejectedResultError as error:
            return Verdict(False, VERIFIER, str(error))
        return Verdict(True, VERIFIER)

    return verify


def _citation_json(citation: Citation) -> dict[str, Any]:
    return {
        "company": citation.company,
        "form": citation.form,
        "filed": citation.filed.isoformat(),
        "accession": citation.accession,
        "document": citation.document,
        "url": citation.url,
        "section": citation.section,
        "start": citation.start,
        "end": citation.end,
    }


def _hit_json(hit: Hit) -> dict[str, Any]:
    return {
        "chunk_id": hit.chunk.id,
        "text": hit.chunk.text,
        "citation": _citation_json(hit.citation),
        "also_in": list(hit.also_in),
    }


def _passage_json(chunk_id: str, passage: Passage) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "text": passage.text,
        "citation": _citation_json(passage.citation),
    }


def _filters(
    ciks: list[int] | None,
    forms: list[str] | None,
    start: str | None,
    end: str | None,
) -> SearchFilters:
    try:
        return SearchFilters(
            ciks=frozenset(ciks) if ciks else None,
            forms=frozenset(forms) if forms else None,
            start=date.fromisoformat(start) if start else None,
            end=date.fromisoformat(end) if end else None,
        )
    except ValueError as error:
        msg = f"start and end are ISO dates such as 2024-03-31: {error}"
        raise ToolError(msg) from error


@dataclass(frozen=True)
class Tools:
    """The three functions, each ready for `register(fn, read_only=True)`."""

    search: Callable[..., dict[str, Any]]
    get_passage: Callable[..., dict[str, Any]]
    list_filings: Callable[..., dict[str, Any]]

    def all(self) -> tuple[Callable[..., dict[str, Any]], ...]:
        return self.search, self.get_passage, self.list_filings


def tools(searcher: Searcher, retrieval: Retrieval, *, max_searches: int) -> Tools:
    """`search`, `get_passage` and `list_filings` as plain functions that return JSON.
    What `search` shows is recorded in `retrieval`, and a call past `max_searches` is
    refused."""

    def search(
        query: str,
        *,
        ciks: list[int] | None = None,
        forms: list[str] | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> dict[str, Any]:
        """Search the indexed SEC filings. Returns the best passages, each with its
        chunk_id, text and citation. Filters are optional: ciks (company numbers),
        forms (such as 10-K), start and end (ISO filing dates)."""
        if retrieval.searches >= max_searches:
            msg = f"at most {max_searches} searches are allowed in one run"
            raise ToolError(msg)
        retrieval.searches += 1
        found = searcher.search(query, HITS, _filters(ciks, forms, start, end))
        for hit in found.hits:
            retrieval.ids.add(hit.chunk.id)
            retrieval.ids.update(hit.also_in)
        return {"hits": [_hit_json(hit) for hit in found.hits]}

    def get_passage(chunk_id: str) -> dict[str, Any]:
        """Fetch one passage by its chunk_id, with its citation."""
        try:
            passage = searcher.get_passage(chunk_id)
        except UnknownPassageError as error:
            raise ToolError(f"no passage has the chunk id {chunk_id!r}") from error
        retrieval.ids.add(chunk_id)
        return _passage_json(chunk_id, passage)

    def list_filings(
        *,
        ciks: list[int] | None = None,
        forms: list[str] | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> dict[str, Any]:
        """List the indexed filings that match the filters, oldest first."""
        found = searcher.list_filings(_filters(ciks, forms, start, end))
        return {
            "filings": [
                {
                    "company": f.company,
                    "cik": f.cik,
                    "form": f.form,
                    "filed": f.filed.isoformat(),
                    "accession": f.accession,
                }
                for f in found
            ]
        }

    return Tools(search, get_passage, list_filings)
