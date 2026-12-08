import pytest
from fakes import FakeClock, ScriptedTransport

from filingstrawl.fetch import (
    NETWORK_ERROR,
    EdgarError,
    Fetcher,
    MissingUserAgentError,
    user_agent_from_env,
)

URL = "https://data.sec.gov/submissions/CIK0000093410.json"
AGENT = "Test Reader reader@example.com"


def make(
    script: dict[str, list[tuple[int, bytes]]],
) -> tuple[Fetcher, ScriptedTransport, FakeClock]:
    transport, clock = ScriptedTransport(script), FakeClock()
    return Fetcher(AGENT, transport, clock), transport, clock


def test_no_user_agent_refuses_to_start() -> None:
    with pytest.raises(MissingUserAgentError, match="FILINGSTRAWL_USER_AGENT"):
        user_agent_from_env({})
    with pytest.raises(MissingUserAgentError):
        user_agent_from_env({"FILINGSTRAWL_USER_AGENT": "  "})
    with pytest.raises(MissingUserAgentError):
        Fetcher("", ScriptedTransport({}), FakeClock())


def test_user_agent_is_read_and_sent() -> None:
    assert user_agent_from_env({"FILINGSTRAWL_USER_AGENT": AGENT}) == AGENT
    fetcher, transport, _ = make({URL: [(200, b"{}")]})
    fetcher.get(URL)
    assert transport.calls[0][1]["User-Agent"] == AGENT


def test_requests_stay_at_or_under_five_a_second() -> None:
    fetcher, transport, clock = make({URL: [(200, b"x")]})
    for _ in range(11):
        fetcher.get(URL)
    # 11 requests need at least 10 gaps of 0.2 s.
    assert len(transport.calls) == 11
    assert clock.time >= 2.0 - 1e-9


@pytest.mark.parametrize("status", [429, 403, 503])
def test_a_throttled_request_is_retried_with_growing_waits(status: int) -> None:
    fetcher, transport, clock = make(
        {URL: [(status, b""), (status, b""), (200, b"ok")]}
    )
    assert fetcher.get(URL) == b"ok"
    assert len(transport.calls) == 3
    assert [s for s in clock.sleeps if s >= 1.0] == [1.0, 2.0]


def test_a_request_that_keeps_failing_names_the_url_and_status() -> None:
    fetcher, transport, _ = make({URL: [(429, b"")]})
    with pytest.raises(EdgarError, match=r"CIK0000093410\.json answered 429") as raised:
        fetcher.get(URL)
    assert raised.value.status == 429
    assert len(transport.calls) == 4  # the first try and three retries


def test_a_missing_page_fails_at_once() -> None:
    fetcher, transport, _ = make({})
    with pytest.raises(EdgarError, match="answered 404"):
        fetcher.get(URL)
    assert len(transport.calls) == 1


def test_get_json_parses_the_body() -> None:
    fetcher, _, _ = make({URL: [(200, b'{"name": "CHEVRON CORP"}')]})
    assert fetcher.get_json(URL)["name"] == "CHEVRON CORP"


def test_a_request_that_never_got_an_answer_is_retried_and_then_says_so() -> None:
    fetcher, transport, _ = make({URL: [(NETWORK_ERROR, b""), (200, b"ok")]})
    assert fetcher.get(URL) == b"ok"
    assert len(transport.calls) == 2

    fetcher, transport, _ = make({URL: [(NETWORK_ERROR, b"URLError: no route")]})
    with pytest.raises(EdgarError, match="could not be reached: URLError: no route"):
        fetcher.get(URL)
    assert len(transport.calls) == 4


@pytest.mark.parametrize("body", [b"<html>blocked</html>", b'{"a": "\x80"}'])
def test_a_body_that_is_not_json_fails_with_the_url(body: bytes) -> None:
    fetcher, _, _ = make({URL: [(200, body)]})
    with pytest.raises(EdgarError, match=r"CIK0000093410\.json.*not JSON"):
        fetcher.get_json(URL)
