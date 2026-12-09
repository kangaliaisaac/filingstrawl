"""The embedding port: text in, vectors out, behind a spend limit."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

InputType = Literal["query", "document"]
# Embedding the whole corpus is the one big paid call; a build that would pass this
# stops before it starts. Any positive number can be set; it cannot be switched off.
DEFAULT_MAX_TOKENS = 15_000_000


@dataclass(frozen=True)
class EmbeddingIdentity:
    """Everything that makes two vectors comparable (and so reusable)."""

    model: str
    dimension: int
    dtype: str
    input_type: str
    version: str


class Embedder(Protocol):
    """Turns texts into vectors of `dimension` signed bytes each."""

    def identity(self, input_type: InputType) -> EmbeddingIdentity: ...

    def count_tokens(self, texts: Sequence[str]) -> int: ...

    def embed(self, texts: Sequence[str], input_type: InputType) -> list[bytes]: ...


class EmbeddingError(RuntimeError):
    """The embedder failed or answered with something that is not a vector."""


class TokenCeilingError(RuntimeError):
    """A build that would embed more tokens than the ceiling allows."""

    def __init__(self, needed: int, ceiling: int) -> None:
        super().__init__(
            f"embedding would use {needed:,} tokens, over the ceiling of {ceiling:,}; "
            "nothing was sent. Raise it with --max-tokens if that is what you want."
        )
        self.needed = needed
        self.ceiling = ceiling


def check_ceiling(needed: int, ceiling: int) -> None:
    if ceiling < 1:
        msg = f"the token ceiling must be a positive number, not {ceiling}"
        raise ValueError(msg)
    if needed > ceiling:
        raise TokenCeilingError(needed, ceiling)
