import math

import pytest
from fakes import corpus, vec

from filingstrawl.chunk import fingerprint
from filingstrawl.dedup import Groups
from filingstrawl.index import Index
from filingstrawl.rank import Cosine, bm25, collapse_top_k, fuse, top_k

DOCS = [
    "apple apple banana",  # 3 words
    "banana cherry",  # 2
    "cherry cherry cherry date",  # 4
    "elderberry",  # 1
]  # N = 4, average length 2.5


def all_positions(n: int) -> list[int]:
    return list(range(n))


def test_bm25_scores_match_a_hand_computed_example() -> None:
    index = corpus(DOCS)
    # idf(apple) = ln(1 + 3.5 / 1.5) = 1.2040, idf(banana) = ln(1 + 2.5 / 2.5) = 0.6931.
    # d0: apple tf 2, banana tf 1, length factor 1 - 0.75 + 0.75 * 3 / 2.5 = 1.15
    #     1.2040 * 2 * 2.2 / (2 + 1.2 * 1.15) + 0.6931 * 2.2 / (1 + 1.2 * 1.15) = 2.2080
    # d1: banana tf 1, length factor 0.85: 0.6931 * 2.2 / (1 + 1.2 * 0.85) = 0.7549
    ranked = bm25(index, "apple banana", all_positions(4))

    assert [p for p, _ in ranked] == [0, 1]  # chunks matching no query word get no rank
    assert [s for _, s in ranked] == pytest.approx([2.2080, 0.7549], abs=1e-4)


def naive_bm25(texts: list[str], query: str) -> dict[int, float]:
    """A second, deliberately plain implementation to check the real one against."""
    n = len(texts)
    words = [t.split() for t in texts]
    average = sum(len(w) for w in words) / n
    scores: dict[int, float] = {}
    for term in set(query.split()):
        holding = [i for i, w in enumerate(words) if term in w]
        idf = math.log(1 + (n - len(holding) + 0.5) / (len(holding) + 0.5))
        for i in holding:
            tf = words[i].count(term)
            norm = 1.2 * (1 - 0.75 + 0.75 * len(words[i]) / average)
            scores[i] = scores.get(i, 0.0) + idf * tf * 2.2 / (tf + norm)
    return scores


@pytest.mark.parametrize(
    "query", ["cherry", "apple banana cherry", "date elderberry apple", "banana"]
)
def test_bm25_agrees_with_a_plain_implementation(query: str) -> None:
    ranked = dict(bm25(corpus(DOCS), query, all_positions(4)))
    expected = naive_bm25(DOCS, query)
    assert ranked.keys() == expected.keys()
    assert [ranked[i] for i in sorted(ranked)] == pytest.approx(
        [expected[i] for i in sorted(ranked)]
    )


def test_a_query_word_repeated_counts_once_and_case_and_punctuation_do_not_matter() -> (
    None
):
    index = corpus(DOCS)
    once = bm25(index, "apple", all_positions(4))
    assert bm25(index, "APPLE apple, Apple!", all_positions(4)) == once


def test_filters_choose_the_candidates_but_not_the_statistics() -> None:
    index = corpus(DOCS)
    everything = dict(bm25(index, "banana", all_positions(4)))
    only_d1 = bm25(index, "banana", [1, 2, 3])
    assert [p for p, _ in only_d1] == [1]
    assert only_d1[0][1] == everything[1]  # the same score as without the filter


def test_the_idf_is_never_negative_so_a_matching_chunk_always_scores_above_zero() -> (
    None
):
    index = corpus(["common word", "common thing", "common place"])  # in every chunk
    ranked = bm25(index, "common", all_positions(3))
    assert len(ranked) == 3
    assert all(score > 0 for _, score in ranked)


def test_equal_scores_are_broken_by_chunk_id_and_nothing_matching_ranks_nothing() -> (
    None
):
    index = corpus(["same words here", "same words here", "other text"])
    ranked = bm25(index, "same", all_positions(3))
    ids = [index.chunks[p].id for p, _ in ranked]
    assert ids == sorted(ids)
    assert bm25(index, "absent", all_positions(3)) == []
    assert bm25(index, "", all_positions(3)) == []
    assert bm25(corpus([]), "anything", []) == []


def vectors_for(index_texts: list[str], vectors: list[bytes]) -> tuple[Index, Cosine]:
    index = corpus(index_texts)
    store = {fingerprint(t): v for t, v in zip(index_texts, vectors, strict=True)}
    return index, Cosine.of(store)


def test_cosine_is_one_for_the_same_direction_minus_one_for_opposite() -> None:
    texts = ["same", "opposite", "apart", "scaled"]
    index, cosine = vectors_for(
        texts, [vec(3, 4), vec(-3, -4), vec(4, -3), vec(30, 40)]
    )
    ranked = dict(cosine.rank(index, vec(3, 4), all_positions(4)))
    assert ranked[0] == pytest.approx(1.0)
    assert ranked[1] == pytest.approx(-1.0)
    assert ranked[2] == pytest.approx(0.0)
    assert ranked[3] == pytest.approx(1.0)


def test_cosine_ranks_every_candidate_best_first_with_ties_by_chunk_id() -> None:
    texts = ["b twin", "a twin", "far", "near"]
    index, cosine = vectors_for(texts, [vec(1, 1), vec(1, 1), vec(-1, 1), vec(2, 1)])
    ranked = cosine.rank(index, vec(1, 0), all_positions(4))
    order = [p for p, _ in ranked]
    assert order[0] == 3  # (2, 1) is closest to (1, 0)
    assert order[1:3] == sorted([0, 1], key=lambda p: index.chunks[p].id)
    assert order[3] == 2
    assert [p for p, _ in cosine.rank(index, vec(1, 0), [2, 0])] == [0, 2]


def test_a_zero_vector_has_no_similarity_instead_of_a_division_error() -> None:
    index, cosine = vectors_for(["x", "y"], [vec(0, 0), vec(1, 2)])
    assert dict(cosine.rank(index, vec(1, 2), [0, 1]))[0] == 0.0
    assert dict(cosine.rank(index, vec(0, 0), [0, 1])) == {0: 0.0, 1: 0.0}


def test_fusion_adds_one_over_the_constant_plus_the_rank_in_each_list() -> None:
    scores = fuse([[0, 1, 2], [1, 2, 3]])  # a, b, c and b, c, d
    assert scores == pytest.approx(
        {0: 1 / 61, 1: 1 / 62 + 1 / 61, 2: 1 / 63 + 1 / 62, 3: 1 / 63}
    )
    assert top_k(scores, 4, str) == [1, 2, 0, 3]


def test_fusion_of_one_list_keeps_its_order_and_the_constant_can_change() -> None:
    assert top_k(fuse([[5, 3, 9]]), 3, str) == [5, 3, 9]
    assert fuse([[0, 1]], constant=1) == {0: 1 / 2, 1: 1 / 3}
    assert fuse([]) == {}


def test_top_k_breaks_ties_by_chunk_id_and_returns_fewer_when_there_are_fewer() -> None:
    scores = {0: 1.0, 1: 1.0, 2: 1.0, 3: 0.5}
    ids = {0: "c", 1: "a", 2: "b", 3: "z"}
    assert top_k(scores, 3, ids.__getitem__) == [1, 2, 0]
    assert top_k(scores, 10, ids.__getitem__) == [1, 2, 0, 3]
    assert top_k(scores, 0, ids.__getitem__) == []
    assert top_k({}, 5, str) == []


def test_a_group_comes_back_once_at_its_best_members_rank() -> None:
    groups = Groups.from_members([[0, 2, 4], [1], [3]])  # 0, 2 and 4 are one passage
    scores = {0: 0.4, 1: 0.9, 2: 0.8, 3: 0.5, 4: 0.1}
    ids = {p: f"c{p}" for p in range(5)}

    found = collapse_top_k(scores, 3, groups, set(range(5)), ids.__getitem__)

    assert found == [(1, ()), (2, (0, 4)), (3, ())]  # 2 is the best of its group


def test_members_that_fail_the_filters_are_neither_the_hit_nor_listed() -> None:
    groups = Groups.from_members([[0, 1, 2]])
    scores = {1: 0.5, 2: 0.4}  # chunk 0 was filtered out, so it is not ranked
    found = collapse_top_k(scores, 5, groups, {1, 2}, str)
    assert found == [(1, (2,))]


def test_equal_group_scores_and_equal_members_are_broken_by_chunk_id() -> None:
    groups = Groups.from_members([[0, 1], [2, 3]])
    scores = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}
    ids = {0: "d", 1: "c", 2: "b", 3: "a"}

    found = collapse_top_k(scores, 2, groups, set(scores), ids.__getitem__)

    assert [position for position, _ in found] == [3, 1]  # a, then c
    assert collapse_top_k(scores, 2, groups, set(scores), ids.__getitem__) == found
    assert collapse_top_k(scores, 0, groups, set(scores), str) == []
