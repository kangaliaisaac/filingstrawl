from collections.abc import Sequence
from dataclasses import replace
from datetime import date

import pytest
from fakes import corpus, corpus_identity, filing, vec

from filingstrawl.embed import EmbeddingError, EmbeddingIdentity, InputType
from filingstrawl.rank import fuse
from filingstrawl.search import Searcher, SearchFilters, UnknownPassageError

# Four filings. BM25 prefers the ones with the words; the vectors prefer other ones.
TEXTS = [
    "annual report filed late because of an investigation",  # 0
    "report of the quarter results",  # 1
    "press release about a new chapter",  # 2
    "annual report risk factors",  # 3
]
VECTORS = [vec(1, 0), vec(0, 1), vec(10, 1), vec(-1, 0)]


class QueryEmbedder:
    """Embeds a query as a fixed vector, and counts the calls."""

    def __init__(self, vector: bytes = vec(1, 0), *, model: str = "fake-embed") -> None:
        self._vector = vector
        self._model = model
        self.queries: list[str] = []

    def identity(self, input_type: InputType) -> EmbeddingIdentity:
        return EmbeddingIdentity(self._model, 2, "int8", input_type, "1")

    def count_tokens(self, texts: Sequence[str]) -> int:
        return 0

    def embed(self, texts: Sequence[str], input_type: InputType) -> list[bytes]:
        assert input_type == "query"
        self.queries.extend(texts)
        return [self._vector for _ in texts]


def test_without_an_embedder_search_is_bm25_and_says_so() -> None:
    result = Searcher(corpus(TEXTS)).search("annual report", 10)

    assert result.rankers == ("bm25",)
    assert [h.chunk.text for h in result.hits] == [TEXTS[3], TEXTS[0], TEXTS[1]]
    assert all(h.score > 0 for h in result.hits)
    assert len(Searcher(corpus(TEXTS)).search("annual report", 1).hits) == 1


def test_a_query_that_no_word_matches_gives_no_hits_without_embeddings() -> None:
    assert Searcher(corpus(TEXTS)).search("zebra", 5).hits == ()


def test_with_embeddings_both_rankers_run_and_their_lists_are_fused() -> None:
    index = corpus(TEXTS, vectors=VECTORS)
    embedder = QueryEmbedder(vec(1, 0))
    result = Searcher(index, embedder).search("annual report", 4)

    assert result.rankers == ("bm25", "embeddings")
    assert embedder.queries == ["annual report"]  # the query is embedded once
    # BM25 ranks chunks 3, 0, 1; cosine to (1, 0) ranks 0, 2, 1, 3 (0 is closest).
    bm25_order = [3, 0, 1]
    cosine_order = [0, 2, 1, 3]
    expected = fuse([bm25_order, cosine_order])
    ranked = sorted(expected, key=lambda p: (-expected[p], index.chunks[p].id))
    assert [h.chunk.id for h in result.hits] == [index.chunks[p].id for p in ranked]
    assert [h.score for h in result.hits] == pytest.approx(
        [expected[p] for p in ranked]
    )


def test_embeddings_give_hits_even_when_no_word_matches() -> None:
    result = Searcher(corpus(TEXTS, vectors=VECTORS), QueryEmbedder()).search(
        "zebra", 3
    )
    assert result.rankers == ("bm25", "embeddings")
    assert len(result.hits) == 3


def test_a_missing_vector_or_no_embedder_means_bm25_only() -> None:
    index = corpus(TEXTS, vectors=VECTORS)
    embedder = QueryEmbedder()
    assert Searcher(index).search("annual", 3).rankers == (
        "bm25",
    )  # vectors, no embedder

    partial = corpus(TEXTS, vectors=VECTORS)
    gone = partial.chunks[0].fingerprint
    thinner = replace(
        partial,
        vectors=replace(
            partial.vectors,
            vectors={k: v for k, v in partial.vectors.vectors.items() if k != gone},
        ),
    )
    searcher = Searcher(thinner, embedder)
    assert searcher.search("annual", 3).rankers == (
        "bm25",
    )  # an embedder, a missing vector
    assert embedder.queries == []  # nothing was sent


def test_an_index_embedded_by_another_model_is_refused_not_ignored() -> None:
    searcher = Searcher(
        corpus(TEXTS, vectors=VECTORS), QueryEmbedder(model="another-model")
    )
    with pytest.raises(EmbeddingError, match="another-model"):
        searcher.search("annual", 3)


def test_a_failed_query_embedding_is_an_error_and_not_a_fallback() -> None:
    class Broken(QueryEmbedder):
        def embed(self, texts: Sequence[str], input_type: InputType) -> list[bytes]:
            msg = "the embedding service is down"
            raise EmbeddingError(msg)

    with pytest.raises(EmbeddingError, match="down"):
        Searcher(corpus(TEXTS, vectors=VECTORS), Broken()).search("annual", 3)


def test_the_same_query_gives_the_same_result_every_time() -> None:
    searcher = Searcher(corpus(TEXTS, vectors=VECTORS), QueryEmbedder())
    assert searcher.search("annual report", 4) == searcher.search("annual report", 4)


def varied() -> list:  # type: ignore[type-arg]
    base = filing("0000000000-00-000000")
    return [
        replace(base, cik=1, form="10-K", filed=date(2024, 3, 1)),
        replace(base, cik=2, form="10-K", filed=date(2024, 9, 1)),
        replace(base, cik=1, form="8-K", filed=date(2025, 1, 15)),
        replace(base, cik=2, form="NT 10-K", filed=date(2025, 6, 1)),
    ]


SAME = [
    "annual report one",
    "annual report two",
    "annual report three",
    "annual report four",
]


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        (SearchFilters(forms=frozenset({"10-K"})), [0, 1]),
        (SearchFilters(ciks=frozenset({1})), [0, 2]),
        (SearchFilters(ciks=frozenset({2}), forms=frozenset({"10-K", "8-K"})), [1]),
        (
            SearchFilters(start=date(2024, 9, 1), end=date(2025, 1, 15)),
            [1, 2],
        ),  # both ends kept
        (SearchFilters(start=date(2025, 1, 16)), [3]),
        (SearchFilters(forms=frozenset({"S-1"})), []),
        (SearchFilters(), [0, 1, 2, 3]),
    ],
)
def test_filters_limit_the_candidates_before_either_ranker_runs(
    filters: SearchFilters, expected: list[int]
) -> None:
    index = corpus(SAME, filings=varied(), vectors=[vec(1, 0)] * 4)
    result = Searcher(index, QueryEmbedder()).search("annual report", 10, filters)
    assert sorted(h.chunk.accession for h in result.hits) == [
        f"0000000000-00-{i:06d}" for i in expected
    ]


def test_filters_come_from_a_questions_json() -> None:
    assert SearchFilters.from_json({"forms": ["NT 10-K"]}) == SearchFilters(
        forms=frozenset({"NT 10-K"})
    )
    full = SearchFilters.from_json(
        {"ciks": [1, 2], "forms": ["8-K"], "from": "2024-01-01", "to": "2024-12-31"}
    )
    assert full == SearchFilters(
        frozenset({1, 2}), frozenset({"8-K"}), date(2024, 1, 1), date(2024, 12, 31)
    )
    assert SearchFilters.from_json({}) == SearchFilters()


def test_a_hit_carries_an_exact_citation() -> None:
    index = corpus(TEXTS)
    (hit,) = Searcher(index).search("investigation", 1).hits
    c = hit.citation
    assert (c.company, c.form, c.filed) == (
        "ARCHER-DANIELS-MIDLAND CO",
        "8-K",
        date(2024, 11, 4),
    )
    assert (c.accession, c.document, c.section) == (
        "0000000000-00-000000",
        "main.htm",
        "document",
    )
    assert (
        c.url
        == "https://www.sec.gov/Archives/edgar/data/7084/000000000000000000/main.htm"
    )
    assert (c.start, c.end) == (hit.chunk.start, hit.chunk.end)
    assert c.extractor_version == "1"
    text = index.texts[(c.accession, c.document)]
    assert text[c.start : c.end] == hit.chunk.text


def test_the_citation_names_the_extractor_that_made_the_index_not_the_code() -> None:
    index = corpus(TEXTS)
    old = replace(index, manifest=replace(index.manifest, extractor_version="0"))
    (hit,) = Searcher(old).search("investigation", 1).hits
    assert hit.citation.extractor_version == "0"


def test_a_passage_is_found_by_its_id_with_its_citation() -> None:
    searcher = Searcher(corpus(TEXTS))
    (hit,) = searcher.search("investigation", 1).hits
    passage = searcher.get_passage(hit.chunk.id)
    assert passage.text == TEXTS[0]
    assert passage.citation == hit.citation
    with pytest.raises(UnknownPassageError, match="no-such-chunk"):
        searcher.get_passage("no-such-chunk")


def test_the_filings_indexed_are_listed_oldest_first_and_can_be_filtered() -> None:
    searcher = Searcher(corpus(SAME, filings=list(reversed(varied()))))
    assert [f.filed for f in searcher.list_filings()] == sorted(
        f.filed for f in varied()
    )
    only = searcher.list_filings(SearchFilters(forms=frozenset({"10-K"})))
    assert [f.cik for f in only] == [1, 2]
    assert searcher.list_filings(SearchFilters(forms=frozenset({"S-1"}))) == []


def test_an_empty_index_searches_to_nothing() -> None:
    assert Searcher(corpus([])).search("anything", 5).hits == ()
    assert corpus_identity("query").input_type == "query"


REPEATS = [
    "the annual report describes restated results",
    "a quarterly filing about something unrelated entirely",
    "THE ANNUAL REPORT  describes restated results",
    "the annual report describes restated results",
]


def test_a_search_returns_each_group_once_and_lists_the_others() -> None:
    index = corpus(REPEATS)
    searcher = Searcher(index)

    hits = searcher.search("annual report restated", 10).hits

    assert len(hits) == 1  # the only other chunk matches no query word
    (hit,) = hits
    assert hit.chunk.text == REPEATS[0]
    assert hit.also_in == (index.chunks[2].id, index.chunks[3].id)
    assert hit.group == index.groups.group_of[0]


def test_collapsing_off_returns_every_passage() -> None:
    result = Searcher(corpus(REPEATS)).search("annual report", 10, collapse=False)
    assert len(result.hits) == 3
    assert all(h.also_in == () for h in result.hits)


def test_a_filter_decides_which_members_are_listed_and_which_is_the_hit() -> None:
    base = filing("0000000000-00-000000")
    filings = [
        replace(base, form="10-K", filed=date(2023, 1, 5)),
        replace(base, form="10-Q", filed=date(2024, 1, 5)),
        replace(base, form="10-Q", filed=date(2025, 1, 5)),
    ]
    index = corpus(["same restated words"] * 3, filings=filings)
    searcher = Searcher(index)

    everything = searcher.search("restated", 5).hits
    only_q = searcher.search("restated", 5, SearchFilters(forms=frozenset({"10-Q"})))

    assert len(everything) == 1
    assert everything[0].chunk.id == index.chunks[0].id  # the group starts there
    assert everything[0].also_in == (index.chunks[1].id, index.chunks[2].id)
    (hit,) = only_q.hits
    assert hit.chunk.id == index.chunks[1].id  # the 10-K does not pass the filter
    assert hit.also_in == (index.chunks[2].id,)
