import io
import json
from pathlib import Path

import pytest
from fakes import FakeClock, ScriptedTransport, fixture_bytes

from filingstrawl.cli import run

AGENT = {"FILINGSTRAWL_USER_AGENT": "Test Reader reader@example.com"}
SUBMISSIONS = "https://data.sec.gov/submissions/CIK0000093410.json"
OLDER = "https://data.sec.gov/submissions/CIK0000093410-submissions-001.json"
FILING = "https://www.sec.gov/Archives/edgar/data/93410/000009341019000008/"
FETCH = ["fetch", "--cik", "93410", "--form", "10-K", "--from", "2019-01-01"]


def transport() -> ScriptedTransport:
    # The index body is a stand-in: any 10-K index page without an EX-13 will do.
    return ScriptedTransport(
        {
            SUBMISSIONS: [(200, fixture_bytes("submissions.json"))],
            OLDER: [(200, fixture_bytes("submissions_older.json"))],
            FILING + "0000093410-19-000008-index.htm": [
                (200, fixture_bytes("index_10-K-plain.htm"))
            ],
            FILING + "cvx12312018-10kdoc.htm": [(200, b"the annual report")],
        }
    )


def fetch(tmp_path: Path, wire: ScriptedTransport) -> tuple[int, str]:
    out = io.StringIO()
    argv = [*FETCH, "--to", "2019-12-31", "--cache-dir", str(tmp_path)]
    return run(argv, AGENT, wire, FakeClock(), out), out.getvalue()


def test_fetch_lists_the_filings_and_stores_their_documents(tmp_path: Path) -> None:
    status, out = fetch(tmp_path, transport())
    assert status == 0
    assert out == "0000093410-19-000008 10-K 2019-02-22: cvx12312018-10kdoc.htm\n"
    stored = tmp_path / "documents" / "0000093410-19-000008" / "cvx12312018-10kdoc.htm"
    assert stored.read_bytes() == b"the annual report"


def test_a_second_run_makes_no_document_requests(tmp_path: Path) -> None:
    fetch(tmp_path, transport())
    wire = transport()
    assert fetch(tmp_path, wire)[0] == 0
    assert [url for url, _ in wire.calls] == [SUBMISSIONS, OLDER]


def test_without_a_user_agent_it_refuses_and_says_what_to_set(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = [*FETCH, "--to", "2019-12-31", "--cache-dir", str(tmp_path)]
    wire = transport()
    assert run(argv, {}, wire, FakeClock(), io.StringIO()) == 2
    assert "FILINGSTRAWL_USER_AGENT" in capsys.readouterr().err
    assert not wire.calls


def test_a_form_outside_the_v01_list_is_refused_before_any_request(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["fetch", "--cik", "93410", "--form", "20-F", "--from", "2019-01-01"]
    argv += ["--to", "2019-12-31", "--cache-dir", str(tmp_path)]
    wire = transport()
    assert run(argv, AGENT, wire, FakeClock(), io.StringIO()) == 2
    assert "20-F" in capsys.readouterr().err
    assert not wire.calls


def test_a_failed_request_exits_with_the_url_and_status(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = [*FETCH, "--to", "2019-12-31", "--cache-dir", str(tmp_path)]
    assert run(argv, AGENT, ScriptedTransport({}), FakeClock(), io.StringIO()) == 1
    assert "CIK0000093410.json answered 404" in capsys.readouterr().err


def test_a_document_name_that_is_not_plain_stops_the_run_and_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    older = json.loads(fixture_bytes("submissions_older.json"))
    older["primaryDocument"][older["form"].index("10-K")] = "../escape.htm"
    wire = ScriptedTransport(
        {
            SUBMISSIONS: [(200, fixture_bytes("submissions.json"))],
            OLDER: [(200, json.dumps(older).encode())],
            FILING + "0000093410-19-000008-index.htm": [
                (200, fixture_bytes("index_10-K-plain.htm"))
            ],
        }
    )
    status, _ = fetch(tmp_path, wire)
    assert status == 1
    assert "refusing to cache" in capsys.readouterr().err
    assert not any("escape" in url for url, _ in wire.calls)  # never even requested
    assert not list(tmp_path.rglob("escape*"))


def test_a_date_range_that_ends_before_it_starts_is_refused_before_any_request(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["fetch", "--cik", "93410", "--form", "10-K", "--from", "2025-01-01"]
    argv += ["--to", "2024-01-01", "--cache-dir", str(tmp_path)]
    wire = transport()
    assert run(argv, AGENT, wire, FakeClock(), io.StringIO()) == 2
    assert "is after" in capsys.readouterr().err
    assert not wire.calls


def test_a_cik_given_twice_is_fetched_once(tmp_path: Path) -> None:
    argv = [
        *FETCH,
        "--cik",
        "93410",
        "--to",
        "2019-12-31",
        "--cache-dir",
        str(tmp_path),
    ]
    wire = transport()
    out = io.StringIO()
    assert run(argv, AGENT, wire, FakeClock(), out) == 0
    assert out.getvalue().count("0000093410-19-000008") == 1
    assert [url for url, _ in wire.calls].count(SUBMISSIONS) == 1
