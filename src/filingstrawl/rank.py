"""The rankers (BM25 and cosine similarity) and how their lists are joined.

Chunks are named by their position in the index. Each ranker takes the positions that
passed the filters and returns the ones it ranks, best first, with ties broken by
chunk id, so a query over one index always gives the same lists.
"""

import heapq
import math
from array import array
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass

from filingstrawl.dedup import Groups
from filingstrawl.index import Index
from filingstrawl.inverted import tokenize

K1 = 1.2
B = 0.75
RRF_CONSTANT = 60


def bm25(
    index: Index, query: str, candidates: Sequence[int]
) -> list[tuple[int, float]]:
    """The candidate chunks that match a query word, with their BM25 scores.

    Word statistics come from the whole index, so a score does not change with the
    filters. Each distinct query word counts once; a chunk matching none gets no rank.
    """
    chunks, lengths = index.chunks, index.inverted.lengths
    if not chunks:
        return []
    average = sum(lengths) / len(chunks) or 1.0
    allowed = set(candidates)
    scores: dict[int, float] = {}
    for word in sorted(set(tokenize(query))):
        postings = index.inverted.postings.get(word, {})
        idf = math.log(1 + (len(chunks) - len(postings) + 0.5) / (len(postings) + 0.5))
        for position, count in postings.items():
            if position in allowed:
                length = 1 - B + B * lengths[position] / average
                scores[position] = scores.get(position, 0.0) + idf * (
                    count * (K1 + 1) / (count + K1 * length)
                )
    return sorted(scores.items(), key=lambda item: (-item[1], chunks[item[0]].id))


@dataclass(frozen=True)
class Cosine:
    """Cosine similarity over the index's vectors (signed bytes, one per dimension)."""

    arrays: Mapping[str, array[int]]  # chunk fingerprint -> vector
    norms: Mapping[str, float]

    @classmethod
    def of(cls, vectors: Mapping[str, bytes]) -> Cosine:
        arrays = {}
        for fingerprint, raw in vectors.items():
            vector = array("b")
            vector.frombytes(raw)
            arrays[fingerprint] = vector
        return cls(
            arrays, {f: math.sqrt(math.sumprod(v, v)) for f, v in arrays.items()}
        )

    def rank(
        self, index: Index, query: bytes, candidates: Sequence[int]
    ) -> list[tuple[int, float]]:
        """Every candidate chunk, most similar to the query first."""
        wanted = array("b")
        wanted.frombytes(query)
        length = math.sqrt(math.sumprod(wanted, wanted))
        scores = []
        for position in candidates:
            fingerprint = index.chunks[position].fingerprint
            norm = self.norms[fingerprint] * length
            dot = math.sumprod(wanted, self.arrays[fingerprint])
            scores.append((position, dot / norm if norm else 0.0))
        return sorted(scores, key=lambda item: (-item[1], index.chunks[item[0]].id))


def fuse(
    rankings: Sequence[Sequence[int]], constant: int = RRF_CONSTANT
) -> dict[int, float]:
    """Reciprocal rank fusion: a chunk scores 1 / (constant + rank) in each list that
    ranks it (ranks start at 1), and the scores add up."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, position in enumerate(ranking, start=1):
            scores[position] = scores.get(position, 0.0) + 1 / (constant + rank)
    return scores


def top_k(
    scores: Mapping[int, float], k: int, chunk_id: Callable[[int], str]
) -> list[int]:
    """The k best positions by score, ties by chunk id; a heap, not a full sort."""
    return heapq.nsmallest(k, scores, key=lambda p: (-scores[p], chunk_id(p)))


def collapse_top_k(
    scores: Mapping[int, float],
    k: int,
    groups: Groups,
    allowed: Collection[int],
    chunk_id: Callable[[int], str],
) -> list[tuple[int, tuple[int, ...]]]:
    """The k best groups, each as its best-scoring member and the other members that
    pass the filters (`allowed`); ties between members and between groups go to the
    smaller chunk id. A heap over the groups, keyed by the best member's score."""

    def order(position: int) -> tuple[float, str]:
        return -scores[position], chunk_id(position)

    best: dict[int, int] = {}
    for position in scores:
        group = groups.group_of[position]
        if group not in best or order(position) < order(best[group]):
            best[group] = position
    winners = heapq.nsmallest(k, best.values(), key=order)
    return [
        (
            winner,
            tuple(p for p in groups.others(winner) if p in allowed),
        )
        for winner in winners
    ]
