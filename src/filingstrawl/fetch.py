"""Fetching from EDGAR under the SEC's access rules; the network is passed in."""

import gzip
import http.client
import json
import time
import urllib.error
import urllib.request
import zlib
from collections.abc import Callable, Mapping
from typing import Any, Protocol

from filingstrawl.cache import DocumentCache
from filingstrawl.edgar import (
    SUBMISSIONS_URL,
    Document,
    Filing,
    Filters,
    check_block,
    check_history,
    document_url,
    documents_to_take,
    index_name,
    needs_index,
    older_history_names,
    parse_filings,
    parse_index,
    submissions_url,
)

# The SEC allows 10 requests a second per user; v0.1 stays at 5.
MIN_INTERVAL = 0.2
# Waits before each retry of a throttled or refused request.
RETRY_WAITS = (1.0, 2.0, 4.0)
RETRY_STATUSES = frozenset({403, 429})
TIMEOUT = 60


class MissingUserAgentError(RuntimeError):
    """No contact in the User-Agent: the SEC asks every client to name itself."""


# Not an HTTP status: the request never got an answer (no route, timeout, a cut or
# garbled body). It is retried like a refusal; the body carries the reason.
NETWORK_ERROR = 599


class EdgarError(RuntimeError):
    """A request that failed for good, with the URL and the last status."""

    def __init__(self, url: str, status: int, detail: str = "") -> None:
        if status == NETWORK_ERROR:
            message = f"{url} could not be reached"
        else:
            message = f"{url} answered {status}"
        super().__init__(f"{message}: {detail}" if detail else message)
        self.url = url
        self.status = status


class Transport(Protocol):
    def __call__(self, url: str, headers: Mapping[str, str]) -> tuple[int, bytes]: ...


class Clock(Protocol):
    def now(self) -> float: ...

    def sleep(self, seconds: float) -> None: ...


class SystemClock:
    def now(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


def user_agent_from_env(environ: Mapping[str, str]) -> str:
    user_agent = environ.get("FILINGSTRAWL_USER_AGENT", "").strip()
    if not user_agent:
        msg = (
            "set FILINGSTRAWL_USER_AGENT to your name and a contact address, "
            "for example 'Jane Doe jane@example.com': the SEC requires it"
        )
        raise MissingUserAgentError(msg)
    return user_agent


class Fetcher:
    """GET with a User-Agent, at most 5 requests a second and retries with backoff."""

    def __init__(self, user_agent: str, transport: Transport, clock: Clock) -> None:
        if not user_agent.strip():
            msg = "a Fetcher needs a User-Agent; see user_agent_from_env"
            raise MissingUserAgentError(msg)
        self._headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip"}
        self._transport = transport
        self._clock = clock
        self._last: float | None = None

    def get(self, url: str) -> bytes:
        waits = iter(RETRY_WAITS)
        while True:
            status, body = self._once(url)
            if status == 200:  # noqa: PLR2004
                return body
            retryable = status in RETRY_STATUSES or status >= 500  # noqa: PLR2004
            wait = next(waits, None) if retryable else None
            if wait is None:
                reason = (
                    body.decode("utf-8", "replace") if status == NETWORK_ERROR else ""
                )
                raise EdgarError(url, status, reason)
            self._clock.sleep(wait)

    def get_json(self, url: str) -> Mapping[str, Any]:
        try:
            result: Mapping[str, Any] = json.loads(self.get(url))
        except ValueError as error:  # bad JSON text, or bytes that are not UTF-8
            raise EdgarError(url, 200, "the body is not JSON") from error
        return result

    def _once(self, url: str) -> tuple[int, bytes]:
        if self._last is not None:
            gap = MIN_INTERVAL - (self._clock.now() - self._last)
            if gap > 0:
                self._clock.sleep(gap)
        self._last = self._clock.now()
        return self._transport(url, self._headers)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is an answer, not something to follow: a bearer token must not be
    carried to another address."""

    def redirect_request(self, *_args: object, **_kwargs: object) -> None:
        return None


def send(request: urllib.request.Request, *, follow: bool = True) -> tuple[int, bytes]:
    """The real network: HTTP errors come back as statuses (with their body), gzip is
    undone.

    Anything that stops an answer arriving (no route, a timeout, a cut connection,
    a corrupt gzip body) becomes NETWORK_ERROR, so that it is retried.
    """
    try:
        opener = (
            urllib.request.urlopen
            if follow
            else urllib.request.build_opener(_NoRedirect).open
        )
        with opener(request, timeout=TIMEOUT) as response:
            body = response.read()
            if response.headers.get("Content-Encoding") == "gzip":
                body = gzip.decompress(body)
            return response.status, body
    except urllib.error.HTTPError as error:
        try:
            body = error.read() if error.fp else b""
        except OSError, http.client.HTTPException:
            body = b""  # the status is what matters; the message was cut off
        finally:
            error.close()
        return error.code, body
    except (OSError, http.client.HTTPException, EOFError, zlib.error) as error:
        return NETWORK_ERROR, f"{type(error).__name__}: {error}".encode()


def urllib_transport(url: str, headers: Mapping[str, str]) -> tuple[int, bytes]:
    return send(urllib.request.Request(url, headers=dict(headers)))


def list_filings(
    get_json: Callable[[str], Mapping[str, Any]], cik: int, filters: Filters
) -> list[Filing]:
    """Every filing of one company that matches the filters, newest history first."""
    history = check_history(get_json(submissions_url(cik)))
    company = history["name"]
    blocks = [history["filings"]["recent"]]
    blocks += [
        check_block(get_json(SUBMISSIONS_URL + name))
        for name in older_history_names(history, filters)
    ]
    return [
        filing
        for block in blocks
        for filing in parse_filings(block, cik, company, filters)
    ]


def fetch_documents(
    fetcher: Fetcher, cache: DocumentCache, filing: Filing
) -> list[Document]:
    """The documents the spec takes for this filing; each is fetched once."""

    def cached_get(name: str) -> bytes:
        data = cache.get(filing.accession, name)
        if data is None:
            data = fetcher.get(document_url(filing, name))
            cache.put(filing.accession, name, data)
        return data

    rows = []
    if needs_index(filing.form):
        rows = parse_index(cached_get(index_name(filing)).decode("utf-8", "replace"))
    return [
        Document(filing.accession, name, document_url(filing, name), cached_get(name))
        for name in documents_to_take(filing, rows)
    ]
