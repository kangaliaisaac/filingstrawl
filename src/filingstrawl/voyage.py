"""The Voyage embeddings API: the only module that talks to Voyage.

Plain HTTPS with `urllib`, no client library. The key is passed in by the caller and
is never stored or written into a message.
"""

import json
import urllib.request
from collections.abc import Callable, Mapping, Sequence

from filingstrawl.embed import EmbeddingError, EmbeddingIdentity, InputType
from filingstrawl.fetch import NETWORK_ERROR, send

URL = "https://api.voyageai.com/v1/embeddings"
MODEL = "voyage-4"
DIMENSION = 512
DTYPE = "int8"
# Bumped when the way the API is called changes what the vectors mean.
VERSION = "1"
INT8 = range(-128, 128)
# Voyage has no token-counting endpoint, and its own rule of thumb is five characters
# a token. Filing tables of figures and symbols run denser, so the estimate is
# pessimistic: a ceiling that stops too early is safe, one that stops too late is not.
CHARS_PER_TOKEN = 3
# A full build is hundreds of paid calls in a row, so a throttled one waits longer than
# the SEC fetcher does before it gives up and the paid vectors so far are kept.
RETRY_WAITS = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 60.0)
RETRY_STATUSES = frozenset({429})

# (url, headers, body) -> (status, body): the real network or a recorded answer.
Post = Callable[[str, Mapping[str, str], bytes], tuple[int, bytes]]


def urllib_post(url: str, headers: Mapping[str, str], body: bytes) -> tuple[int, bytes]:
    request = urllib.request.Request(
        url, data=body, headers=dict(headers), method="POST"
    )
    return send(request, follow=False)  # the key goes to Voyage and nowhere else


def _detail(body: bytes) -> str:
    """The error message of a failed call, as Voyage sends it or as plain text."""
    try:
        detail = json.loads(body).get("detail")
    except ValueError, AttributeError:
        detail = None
    return str(detail) if detail else body.decode("utf-8", "replace")[:200]


def parse_response(body: bytes, expected: int) -> list[bytes]:
    """The vectors of a successful answer, in input order, each a byte per dimension."""
    try:
        rows = sorted(json.loads(body)["data"], key=lambda row: row["index"])
        ordered = [row["index"] for row in rows] == list(range(expected))
        numbers = [v for row in rows for v in row["embedding"]]
        in_range = all(type(v) is int and v in INT8 for v in numbers)
        vectors = [bytes(value & 0xFF for value in row["embedding"]) for row in rows]
    except (ValueError, KeyError, TypeError) as error:
        msg = f"Voyage answered with something that is not a list of vectors: {error!r}"
        raise EmbeddingError(msg) from error
    wrong_width = {len(v) for v in vectors} - {DIMENSION}
    if len(vectors) != expected or not ordered or not in_range or wrong_width:
        msg = f"Voyage did not return {expected} int8 vectors of {DIMENSION} numbers"
        raise EmbeddingError(msg)
    return vectors


class VoyageEmbedder:
    """`voyage-4`, 512 dimensions, 8-bit integers: the embedder of v0.1."""

    def __init__(
        self, api_key: str, post: Post, sleep: Callable[[float], None]
    ) -> None:
        if not api_key.strip():
            msg = "VOYAGE_API_KEY is empty"
            raise EmbeddingError(msg)
        self._headers = {
            "Authorization": f"Bearer {api_key.strip()}",
            "Content-Type": "application/json",
        }
        self._post = post
        self._sleep = sleep

    def identity(self, input_type: InputType) -> EmbeddingIdentity:
        return EmbeddingIdentity(MODEL, DIMENSION, DTYPE, input_type, VERSION)

    def count_tokens(self, texts: Sequence[str]) -> int:
        return sum(-(-len(text) // CHARS_PER_TOKEN) for text in texts)

    def request(self, texts: Sequence[str], input_type: InputType) -> bytes:
        """The body of a successful answer; throttled or failed calls are retried.

        A call that timed out after Voyage accepted it is sent again and may be billed
        twice, and these retries are not counted against the token ceiling; both are
        bounded by the retry waits and cost next to nothing at Voyage's prices.
        """
        payload = json.dumps(
            {
                "input": list(texts),
                "model": MODEL,
                "input_type": input_type,
                "output_dimension": DIMENSION,
                "output_dtype": DTYPE,
                "truncation": False,  # a text that is too long is an error, not cut
            }
        ).encode()
        waits = iter(RETRY_WAITS)
        while True:
            status, body = self._post(URL, self._headers, payload)
            if status == 200:  # noqa: PLR2004
                return body
            retry = status in RETRY_STATUSES or status >= 500 or status == NETWORK_ERROR  # noqa: PLR2004
            wait = next(waits, None) if retry else None
            if wait is None:
                msg = f"Voyage answered {status}: {_detail(body)}"
                raise EmbeddingError(msg)
            self._sleep(wait)

    def embed(self, texts: Sequence[str], input_type: InputType) -> list[bytes]:
        return parse_response(self.request(texts, input_type), len(texts))
