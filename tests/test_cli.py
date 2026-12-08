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


QUARTERLY = "https://www.sec.gov/Archives/edgar/data/93410/000009341019000014/"
BOTH = [
    "fetch", "--cik", "93410", "--form", "10-K", "--form", "10-Q",
    "--from", "2019-01-01", "--to", "2019-12-31",
]  # fmt: skip


def both(
    tmp_path: Path, script: dict[str, list[tuple[int, bytes]]]
) -> tuple[int, str, ScriptedTransport]:
    """A 10-Q then a 10-K of 2019, served from `script` plus the recorded histories."""
    wire = ScriptedTransport(
        {
            SUBMISSIONS: [(200, fixture_bytes("submissions.json"))],
            OLDER: [(200, fixture_bytes("submissions_older.json"))],
            **script,
        }
    )
    out = io.StringIO()
    argv = [*BOTH, "--cache-dir", str(tmp_path)]
    return run(argv, AGENT, wire, FakeClock(), out), out.getvalue(), wire


ANNUAL_INDEX = {
    FILING + "0000093410-19-000008-index.htm": [
        (200, fixture_bytes("index_10-K-plain.htm"))
    ],
    FILING + "cvx12312018-10kdoc.htm": [(200, b"the annual report")],
}
QUARTERLY_PAGE = {
    QUARTERLY + "cvx03312019-10qdoc.htm": [(200, b"the quarterly report")]
}


def test_a_filing_with_an_unsafe_name_is_skipped_and_the_rest_are_fetched(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    older = json.loads(fixture_bytes("submissions_older.json"))
    older["primaryDocument"][older["form"].index("10-Q")] = "../escape.htm"
    script = {OLDER: [(200, json.dumps(older).encode())], **ANNUAL_INDEX}

    status, out, wire = both(tmp_path, script)

    err = capsys.readouterr().err
    assert status == 1
    assert "skipped 0000093410-19-000014 10-Q" in err
    assert "refusing to cache" in err
    assert "1 skipped" in err
    assert out == "0000093410-19-000008 10-K 2019-02-22: cvx12312018-10kdoc.htm\n"
    assert not any("escape" in url for url, _ in wire.calls)  # never even requested
    assert not list(tmp_path.rglob("escape*"))


def test_a_filing_whose_page_is_missing_is_skipped_and_the_rest_are_fetched(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    status, out, _ = both(tmp_path, QUARTERLY_PAGE)  # the 10-K's pages answer 404

    err = capsys.readouterr().err
    assert status == 1
    assert "skipped 0000093410-19-000008 10-K" in err
    assert "answered 404" in err
    assert out == "0000093410-19-000014 10-Q 2019-05-02: cvx03312019-10qdoc.htm\n"


def test_a_run_that_skips_nothing_exits_zero(tmp_path: Path) -> None:
    status, out, _ = both(tmp_path, {**QUARTERLY_PAGE, **ANNUAL_INDEX})
    assert status == 0
    assert out.count("\n") == 2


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
