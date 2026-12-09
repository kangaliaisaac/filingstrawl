import http.server
import json
import threading
from array import array
from collections.abc import Mapping

import pytest
from fakes import FIXTURES, FakeClock

from filingstrawl.cli import embedder_from_env
from filingstrawl.embed import EmbeddingError
from filingstrawl.fetch import NETWORK_ERROR
from filingstrawl.vectors import EMPTY, fill_missing
from filingstrawl.voyage import (
    DIMENSION,
    URL,
    VoyageEmbedder,
    parse_response,
    urllib_post,
)

KEY = "pa-test-key-not-real"


def documented_response(count: int, *, shuffled: bool = False) -> bytes:
    """A response of the documented shape (api reference, 2026): built by hand, not
    recorded. Vector k holds the numbers -128..127 rotated by k, so vectors differ."""
    rows = [
        {
            "object": "embedding",
            "embedding": [(i + k) % 256 - 128 for i in range(DIMENSION)],
            "index": k,
        }
        for k in range(count)
    ]
    if shuffled:
        rows.reverse()
    body = {
        "object": "list",
        "data": rows,
        "model": "voyage-4",
        "usage": {"total_tokens": 8},
    }
    return json.dumps(body).encode()


class FakePost:
    """Answers each call from a list of (status, body), the last one repeating."""

    def __init__(self, *answers: tuple[int, bytes]) -> None:
        self.answers = list(answers)
        self.calls: list[tuple[str, Mapping[str, str], dict[str, object]]] = []

    def __call__(
        self, url: str, headers: Mapping[str, str], body: bytes
    ) -> tuple[int, bytes]:
        self.calls.append((url, headers, json.loads(body)))
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


def embedder(post: FakePost, clock: FakeClock | None = None) -> VoyageEmbedder:
    return VoyageEmbedder(KEY, post, (clock or FakeClock()).sleep)


def test_the_request_has_the_documented_shape() -> None:
    post = FakePost((200, documented_response(2)))
    embedder(post).embed(["first text", "second text"], "document")

    ((url, headers, body),) = post.calls
    assert url == URL == "https://api.voyageai.com/v1/embeddings"
    assert headers["Authorization"] == f"Bearer {KEY}"
    assert headers["Content-Type"] == "application/json"
    assert body == {
        "input": ["first text", "second text"],
        "model": "voyage-4",
        "input_type": "document",
        "output_dimension": 512,
        "output_dtype": "int8",
        "truncation": False,
    }


def test_the_input_type_is_sent_as_given() -> None:
    post = FakePost((200, documented_response(1)))
    embedder(post).embed(["a question"], "query")
    assert post.calls[0][2]["input_type"] == "query"


def test_vectors_come_back_in_input_order_as_signed_bytes() -> None:
    post = FakePost((200, documented_response(3, shuffled=True)))
    vectors = embedder(post).embed(["a", "b", "c"], "document")

    assert [len(v) for v in vectors] == [512, 512, 512]
    first = array("b")
    first.frombytes(vectors[0])
    assert (
        first[0] == -128 and first[255] == 127 and first[256] == -128
    )  # signed, in order
    assert vectors[1] != vectors[0]
    assert vectors[0][:2] == bytes([0x80, 0x81])  # -128, -127 as two's complement


def vectors_body(*rows: tuple[object, int]) -> bytes:
    """An answer with these (embedding, index) rows."""
    return json.dumps(
        {"data": [{"embedding": e, "index": i} for e, i in rows]}
    ).encode()


GOOD = [1] * 512


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (b"not json", 1),
        (b"[]", 1),
        (vectors_body(([1, 2], 0)), 1),  # too short
        (vectors_body(([300] * 512, 0)), 1),  # not int8
        (vectors_body((["x"] * 512, 0)), 1),
        (vectors_body(([True] * 512, 0)), 1),  # a boolean is not an int8
        (b'{"data": []}', 1),  # too few vectors
        (vectors_body((GOOD, 0), (GOOD, 0)), 2),  # the same index twice
        (vectors_body((GOOD, 3)), 1),  # an index outside 0..n-1
        (json.dumps({"data": [{"index": 0}]}).encode(), 1),  # no embedding
    ],
)
def test_an_answer_that_is_not_the_vectors_asked_for_is_an_error(
    body: bytes, expected: int
) -> None:
    with pytest.raises(EmbeddingError, match="Voyage"):
        parse_response(body, expected)


def test_a_failed_call_names_the_status_and_voyages_message_and_is_not_retried() -> (
    None
):
    post = FakePost((401, b'{"detail": "Provided API key is invalid."}'))
    clock = FakeClock()
    with pytest.raises(
        EmbeddingError, match="Voyage answered 401: Provided API key is invalid"
    ) as raised:
        embedder(post, clock).embed(["x"], "document")
    assert len(post.calls) == 1
    assert clock.sleeps == []
    assert KEY not in str(raised.value)


def test_an_error_body_that_is_not_json_is_shown_as_text() -> None:
    post = FakePost((400, b"plain text complaint"))
    with pytest.raises(EmbeddingError, match="answered 400: plain text complaint"):
        embedder(post).embed(["x"], "document")


@pytest.mark.parametrize("status", [429, 500, 503, NETWORK_ERROR])
def test_a_throttled_or_failed_call_is_retried_with_growing_waits(status: int) -> None:
    post = FakePost((status, b""), (status, b""), (200, documented_response(1)))
    clock = FakeClock()
    assert len(embedder(post, clock).embed(["x"], "document")) == 1
    assert clock.sleeps == [1.0, 2.0]


def test_a_call_that_keeps_failing_waits_longer_each_time_and_then_gives_up() -> None:
    post = FakePost((503, b'{"detail": "overloaded"}'))
    clock = FakeClock()
    with pytest.raises(EmbeddingError, match="answered 503: overloaded"):
        embedder(post, clock).embed(["x"], "document")
    assert clock.sleeps == [1, 2, 4, 8, 16, 32, 60]
    assert len(post.calls) == 8


def test_a_refused_call_is_not_throttling_and_is_not_retried() -> None:
    post = FakePost((403, b'{"detail": "forbidden"}'))
    with pytest.raises(EmbeddingError, match="answered 403"):
        embedder(post).embed(["x"], "document")
    assert len(post.calls) == 1


def test_the_identity_names_everything_that_makes_vectors_comparable() -> None:
    voyage = embedder(FakePost())
    document, query = voyage.identity("document"), voyage.identity("query")
    assert (document.model, document.dimension, document.dtype) == (
        "voyage-4",
        512,
        "int8",
    )
    assert (document.input_type, query.input_type) == ("document", "query")
    assert document != query


def test_tokens_are_estimated_high_so_the_ceiling_errs_on_the_side_of_stopping() -> (
    None
):
    voyage = embedder(FakePost())
    assert voyage.count_tokens(["a", "abc", "abcd"]) == 1 + 1 + 2  # three a token
    assert voyage.count_tokens([]) == 0


def test_an_empty_key_is_refused_without_a_call() -> None:
    post = FakePost((200, b""))
    with pytest.raises(EmbeddingError, match="empty"):
        VoyageEmbedder("  ", post, FakeClock().sleep)
    assert post.calls == []


def test_filling_vectors_goes_through_the_adapter_in_batches() -> None:
    texts = {f"fp{i}": f"text {i}" for i in range(70)}
    post = FakePost((200, documented_response(64)), (200, documented_response(6)))

    store = fill_missing(EMPTY, texts, embedder(post), 1_000_000)

    assert [len(call[2]["input"]) for call in post.calls] == [64, 6]  # type: ignore[arg-type]
    assert len(store.vectors) == 70
    assert store.identity == embedder(post).identity("document")


def test_the_key_comes_from_the_environment_and_without_one_there_is_no_embedder() -> (
    None
):
    assert embedder_from_env({}) is None
    assert embedder_from_env({"VOYAGE_API_KEY": "  "}) is None
    assert isinstance(embedder_from_env({"VOYAGE_API_KEY": KEY}), VoyageEmbedder)


class Local:
    """A small HTTP server on this machine that records what it was sent."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, str, bytes, str | None]] = []
        local = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                local.seen.append(
                    (self.command, self.path, body, self.headers.get("Authorization"))
                )
                if self.path == "/moved":
                    self.send_response(302)
                    self.send_header("Location", "/elsewhere")
                    self.end_headers()
                else:
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"ok")

            def log_message(self, *_args: object) -> None:
                return None

        self.server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> Local:
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.server.shutdown()
        self.server.server_close()

    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}{path}"


def test_the_real_post_sends_a_post_with_the_key_and_the_body() -> None:
    with Local() as local:
        answer = urllib_post(
            local.url("/v1/embeddings"), {"Authorization": "Bearer k"}, b"{}"
        )

    assert answer == (200, b"ok")
    assert local.seen == [("POST", "/v1/embeddings", b"{}", "Bearer k")]


def test_a_redirect_is_an_answer_and_is_not_followed_with_the_key() -> None:
    with Local() as local:
        status, _ = urllib_post(
            local.url("/moved"), {"Authorization": "Bearer k"}, b"{}"
        )

    assert status == 302
    assert [path for _, path, _, _ in local.seen] == [
        "/moved"
    ]  # /elsewhere never asked


RECORDED = FIXTURES / "voyage_response.json"


@pytest.mark.skipif(
    not RECORDED.exists(),
    reason="no recorded Voyage response yet; run record_fixtures.py voyage, with a key",
)
def test_a_recorded_voyage_response_parses() -> None:
    body = RECORDED.read_bytes()
    rows = json.loads(body)["data"]
    vectors = parse_response(body, len(rows))
    assert len(vectors) == len(rows) >= 1
    assert all(len(v) == DIMENSION for v in vectors)
    assert json.loads(body)["model"].startswith("voyage-4")
