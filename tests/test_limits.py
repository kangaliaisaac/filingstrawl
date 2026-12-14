from collections.abc import Sequence

import pytest
from fakes import FakeEmbedder

from filingstrawl.embed import EmbeddingError, InputType
from filingstrawl.limits import LimitedEmbedder


def test_calls_past_the_limit_are_refused_before_anything_is_spent() -> None:
    inner = FakeEmbedder()
    clock = [100.0]
    limited = LimitedEmbedder(inner, 2, lambda: clock[0])

    limited.embed(["a"], "query")
    limited.embed(["b"], "query")
    with pytest.raises(EmbeddingError, match="2 a minute"):
        limited.embed(["c"], "query")

    assert inner.embedded == ["a", "b"]


def test_a_call_that_fails_upstream_still_uses_a_slot() -> None:
    class Down(FakeEmbedder):
        def embed(self, texts: Sequence[str], input_type: InputType) -> list[bytes]:
            msg = "upstream down"
            raise EmbeddingError(msg)

    limited = LimitedEmbedder(Down(), 1, lambda: 100.0)

    with pytest.raises(EmbeddingError, match="upstream down"):
        limited.embed(["a"], "query")
    with pytest.raises(EmbeddingError, match="1 a minute"):
        limited.embed(["b"], "query")


def test_the_count_forgets_calls_older_than_a_minute() -> None:
    inner = FakeEmbedder()
    clock = [100.0]
    limited = LimitedEmbedder(inner, 1, lambda: clock[0])

    limited.embed(["a"], "query")
    clock[0] = 159.0
    with pytest.raises(EmbeddingError):
        limited.embed(["b"], "query")
    clock[0] = 160.0
    limited.embed(["c"], "query")

    assert inner.embedded == ["a", "c"]


def test_identity_and_token_counts_pass_through_unspent() -> None:
    inner = FakeEmbedder()
    limited = LimitedEmbedder(inner, 1, lambda: 0.0)

    assert limited.identity("query") == inner.identity("query")
    assert limited.count_tokens(["two words"]) == 2
    limited.embed(["a"], "query")
