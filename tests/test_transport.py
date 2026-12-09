import gzip
import http.client
import io
import urllib.error
from collections.abc import Callable
from email.message import Message
from typing import Any

import pytest

from filingstrawl.fetch import NETWORK_ERROR, urllib_transport

URL = "https://data.sec.gov/submissions/CIK0000093410.json"
HEADERS = {"User-Agent": "Test Reader reader@example.com", "Accept-Encoding": "gzip"}


class Answer:
    """What urlopen returns: a context manager with a status, headers and a body."""

    def __init__(self, body: bytes, encoding: str | None = None) -> None:
        self.status = 200
        self.headers = Message()
        if encoding:
            self.headers["Content-Encoding"] = encoding
        self._body = body

    def __enter__(self) -> Answer:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def read(self) -> bytes:
        return self._body


def serve(
    monkeypatch: pytest.MonkeyPatch, outcome: Callable[..., Any] | Answer
) -> None:
    def urlopen(*_: object, **__: object) -> Answer:
        if isinstance(outcome, Answer):
            return outcome
        raise outcome()

    monkeypatch.setattr("urllib.request.urlopen", urlopen)


def test_a_plain_body_comes_back_with_its_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve(monkeypatch, Answer(b"hello"))
    assert urllib_transport(URL, HEADERS) == (200, b"hello")


def test_a_gzip_body_is_decoded(monkeypatch: pytest.MonkeyPatch) -> None:
    serve(monkeypatch, Answer(gzip.compress(b"hello"), "gzip"))
    assert urllib_transport(URL, HEADERS) == (200, b"hello")


def test_an_http_error_keeps_its_body(monkeypatch: pytest.MonkeyPatch) -> None:
    def refused() -> Exception:
        body = io.BytesIO(b'{"detail": "bad key"}')
        return urllib.error.HTTPError(URL, 401, "Unauthorized", Message(), body)

    serve(monkeypatch, refused)
    assert urllib_transport(URL, HEADERS) == (401, b'{"detail": "bad key"}')


def test_an_error_body_that_cannot_be_read_still_gives_the_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Cut(io.BytesIO):
        def read(self, *_: object) -> bytes:
            raise http.client.IncompleteRead(b"par")

    def refused() -> Exception:
        return urllib.error.HTTPError(URL, 503, "Unavailable", Message(), Cut(b"x"))

    serve(monkeypatch, refused)
    assert urllib_transport(URL, HEADERS) == (503, b"")


def test_an_http_error_comes_back_as_its_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refused() -> Exception:
        return urllib.error.HTTPError(URL, 429, "Too Many Requests", Message(), None)

    serve(monkeypatch, refused)
    assert urllib_transport(URL, HEADERS) == (429, b"")


@pytest.mark.parametrize(
    "failure",
    [
        lambda: urllib.error.URLError("no route to host"),
        lambda: TimeoutError("timed out"),
        lambda: ConnectionResetError("reset"),
        lambda: http.client.RemoteDisconnected("closed"),
        lambda: http.client.IncompleteRead(b"par"),
    ],
)
def test_a_failure_before_an_answer_is_a_network_error(
    monkeypatch: pytest.MonkeyPatch, failure: Callable[[], Exception]
) -> None:
    serve(monkeypatch, failure)
    status, body = urllib_transport(URL, HEADERS)
    assert status == NETWORK_ERROR
    assert type(failure()).__name__.encode() in body


def test_a_corrupt_gzip_body_is_a_network_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve(monkeypatch, Answer(b"not gzip at all", "gzip"))
    status, body = urllib_transport(URL, HEADERS)
    assert status == NETWORK_ERROR
    assert b"BadGzipFile" in body
