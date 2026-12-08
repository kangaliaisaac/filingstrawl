import random
import re

from filingstrawl.inverted import build_inverted, tokenize


def test_a_word_is_a_lowercased_run_of_letters_and_digits() -> None:
    assert tokenize("Net Sales rose 4.5% to $1,200M; EX-99.1 (Item 4.02)") == [
        "net", "sales", "rose", "4", "5", "to", "1", "200m", "ex", "99", "1",
        "item", "4", "02",
    ]  # fmt: skip
    assert tokenize("snake_case under_score") == ["snake", "case", "under", "score"]
    assert tokenize("Café ÜBER naïve") == ["café", "über", "naïve"]
    assert tokenize(" \n\t ") == []


def test_postings_hold_the_chunk_and_the_count_and_lengths_the_words() -> None:
    index = build_inverted(["the cat sat", "the cat and the hat", ""])
    assert index.postings["the"] == {0: 1, 1: 2}
    assert index.postings["cat"] == {0: 1, 1: 1}
    assert index.postings["hat"] == {1: 1}
    assert "dog" not in index.postings
    assert index.lengths == [3, 5, 0]


def test_no_chunks_is_an_empty_index() -> None:
    index = build_inverted([])
    assert index.postings == {}
    assert index.lengths == []


def brute_force(texts: list[str]) -> tuple[dict[str, dict[int, int]], list[int]]:
    """Counts by scanning each text for each word, with no shared code."""
    vocabulary = {w.lower() for t in texts for w in re.findall(r"[^\W_]+", t)}
    postings: dict[str, dict[int, int]] = {}
    for word in vocabulary:
        for position, text in enumerate(texts):
            count = len(
                re.findall(rf"(?<![^\W_]){re.escape(word)}(?![^\W_])", text.lower())
            )
            if count:
                postings.setdefault(word, {})[position] = count
    return postings, [len(re.findall(r"[^\W_]+", t)) for t in texts]


def test_the_counts_and_lengths_match_a_brute_force_count() -> None:
    rng = random.Random(3)
    vocabulary = [
        "Revenue",
        "revenue",
        "10-K",
        "risk",
        "RISK",
        "item",
        "1A",
        "x_y",
        "café",
        "$5",
    ]
    texts = [
        " ".join(rng.choice(vocabulary) for _ in range(rng.randint(0, 60)))
        for _ in range(30)
    ]
    index = build_inverted(texts)
    postings, lengths = brute_force(texts)
    assert index.postings == postings
    assert index.lengths == lengths
