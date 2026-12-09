"""Search: ranked passages with citations, one passage by id, the filings indexed."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any

from filingstrawl.chunk import Chunk
from filingstrawl.edgar import Filing, document_url
from filingstrawl.embed import Embedder, EmbeddingError
from filingstrawl.index import Index
from filingstrawl.rank import Cosine, bm25, fuse, top_k
from filingstrawl.scoring import Shown
from filingstrawl.text import EXTRACTOR_VERSION

BM25 = "bm25"
EMBEDDINGS = "embeddings"


class UnknownPassageError(KeyError):
    """No chunk in the index has this id."""


@dataclass(frozen=True)
class SearchFilters:
    """What a search may be limited to; a field left out limits nothing."""

    ciks: frozenset[int] | None = None
    forms: frozenset[str] | None = None
    start: date | None = None
    end: date | None = None

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> SearchFilters:
        """The filters of a question: `forms`, `ciks`, `from` and `to` (ISO dates)."""
        return cls(
            ciks=frozenset(data["ciks"]) if "ciks" in data else None,
            forms=frozenset(data["forms"]) if "forms" in data else None,
            start=date.fromisoformat(data["from"]) if "from" in data else None,
            end=date.fromisoformat(data["to"]) if "to" in data else None,
        )

    def matches(self, filing: Filing) -> bool:
        return (
            (self.ciks is None or filing.cik in self.ciks)
            and (self.forms is None or filing.form in self.forms)
            and (self.start is None or filing.filed >= self.start)
            and (self.end is None or filing.filed <= self.end)
        )


@dataclass(frozen=True)
class Citation:
    """Where a passage comes from, exactly."""

    company: str
    form: str
    filed: date
    accession: str
    document: str
    url: str
    section: str
    start: int
    end: int
    extractor_version: str


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    citation: Citation
    also_in: tuple[str, ...] = ()  # the other places the same passage appears (card 07)

    def shown(self) -> Shown:
        """The hit as the eval scores it: the text and the span its citation gives."""
        c = self.chunk
        span = (self.citation.start, self.citation.end)
        return Shown(c.accession, c.document, c.text, *span, c.fingerprint)


@dataclass(frozen=True)
class SearchResult:
    hits: tuple[Hit, ...]
    rankers: tuple[str, ...]  # which rankers ran


@dataclass(frozen=True)
class Passage:
    text: str
    citation: Citation


class Searcher:
    """Search over one index, with an embedder for the query if it has vectors."""

    def __init__(self, index: Index, embedder: Embedder | None = None) -> None:
        self._index = index
        self._embedder = embedder
        self._positions = {chunk.id: i for i, chunk in enumerate(index.chunks)}
        self._cosine = (
            Cosine.of(index.vectors.vectors) if self.uses_embeddings else None
        )

    @property
    def uses_embeddings(self) -> bool:
        """Whether the embedding ranker runs: an embedder, and a vector per chunk."""
        chunks, store = self._index.chunks, self._index.vectors
        has_all = bool(chunks) and all(c.fingerprint in store.vectors for c in chunks)
        return self._embedder is not None and has_all

    def _citation(self, chunk: Chunk) -> Citation:
        filing = self._index.filings[chunk.accession]
        return Citation(
            company=filing.company,
            form=filing.form,
            filed=filing.filed,
            accession=chunk.accession,
            document=chunk.document,
            url=document_url(filing, chunk.document),
            section=chunk.section,
            start=chunk.start,
            end=chunk.end,
            extractor_version=EXTRACTOR_VERSION,
        )

    def _candidates(self, filters: SearchFilters | None) -> list[int]:
        index = self._index
        if filters is None:
            return list(range(len(index.chunks)))
        return [
            i
            for i, chunk in enumerate(index.chunks)
            if filters.matches(index.filings[chunk.accession])
        ]

    def _check_identity(self, embedder: Embedder) -> None:
        """The query must be embedded as the chunks were (the input type differs)."""
        chunks, query = self._index.vectors.identity, embedder.identity("query")
        same = chunks is not None and (
            chunks.model,
            chunks.dimension,
            chunks.dtype,
            chunks.version,
        ) == (query.model, query.dimension, query.dtype, query.version)
        if not same:
            msg = f"the index was embedded with {chunks}, the query embedder is {query}"
            raise EmbeddingError(msg)

    def search(
        self, query: str, k: int, filters: SearchFilters | None = None
    ) -> SearchResult:
        """The k best passages for a query, and which rankers produced them."""
        index = self._index
        candidates = self._candidates(filters)
        rankings = [[p for p, _ in bm25(index, query, candidates)]]
        rankers = [BM25]
        if self._cosine is not None and self._embedder is not None:
            self._check_identity(self._embedder)
            vector = self._embedder.embed([query], "query")[0]
            rankings.append(
                [p for p, _ in self._cosine.rank(index, vector, candidates)]
            )
            rankers.append(EMBEDDINGS)
        scores = fuse(rankings)
        best = top_k(scores, k, lambda p: index.chunks[p].id)
        hits = tuple(
            Hit(index.chunks[p], scores[p], self._citation(index.chunks[p]))
            for p in best
        )
        return SearchResult(hits, tuple(rankers))

    def get_passage(self, chunk_id: str) -> Passage:
        position = self._positions.get(chunk_id)
        if position is None:
            raise UnknownPassageError(chunk_id)
        chunk = self._index.chunks[position]
        return Passage(chunk.text, self._citation(chunk))

    def list_filings(self, filters: SearchFilters | None = None) -> list[Filing]:
        """The indexed filings that match, oldest first."""
        found = [
            f
            for f in self._index.filings.values()
            if filters is None or filters.matches(f)
        ]
        return sorted(found, key=lambda f: (f.filed, f.accession))
