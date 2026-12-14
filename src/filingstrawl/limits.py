"""A ceiling on how often the server may pay to embed a query."""

import threading
from collections import deque
from collections.abc import Callable, Sequence

from filingstrawl.embed import Embedder, EmbeddingError, EmbeddingIdentity, InputType

WINDOW_SECONDS = 60.0
DEFAULT_EMBEDDINGS_PER_MINUTE = 60


class QueryLimitError(EmbeddingError):
    """The per-minute limit on query embeddings was reached; safe to show a caller."""


class LimitedEmbedder:
    """Passes everything to `inner`, but lets at most `per_minute` embedding calls
    through in any 60 seconds; the next one raises `EmbeddingError` before anything is
    spent. The count is per process and starts at zero on every start."""

    def __init__(
        self, inner: Embedder, per_minute: int, now: Callable[[], float]
    ) -> None:
        self._inner = inner
        self._per_minute = per_minute
        self._now = now
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()  # tools run on worker threads

    def identity(self, input_type: InputType) -> EmbeddingIdentity:
        return self._inner.identity(input_type)

    def count_tokens(self, texts: Sequence[str]) -> int:
        return self._inner.count_tokens(texts)

    def embed(self, texts: Sequence[str], input_type: InputType) -> list[bytes]:
        with self._lock:
            now = self._now()
            while self._calls and self._calls[0] <= now - WINDOW_SECONDS:
                self._calls.popleft()
            if len(self._calls) >= self._per_minute:
                msg = (
                    f"query embedding limit reached ({self._per_minute} a minute): "
                    "try again shortly"
                )
                raise QueryLimitError(msg)
            self._calls.append(now)
        return self._inner.embed(texts, input_type)
