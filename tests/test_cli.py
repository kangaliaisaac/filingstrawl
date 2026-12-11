import fcntl
import io
import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest
from fakes import (
    BODY,
    FakeClock,
    FakeEmbedder,
    Script,
    ScriptedTransport,
    World,
    fixture_bytes,
    html,
    last_tool_data,
    reply,
)
from loomcore import ModelRequest
from loomcore.events import JsonObject

from filingstrawl.cache import FilingLog
from filingstrawl.cli import run
from filingstrawl.index import build_index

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


def test_a_company_that_cannot_be_listed_is_skipped_with_the_url_and_status(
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
    assert "skipped companies: 0, filings: 1" in err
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


SECOND = "https://data.sec.gov/submissions/CIK0001045609.json"
SECOND_FILING = "https://www.sec.gov/Archives/edgar/data/1045609/000009341019000008/"


def two_companies(
    tmp_path: Path, script: dict[str, list[tuple[int, bytes]]]
) -> tuple[int, str, ScriptedTransport]:
    """93410 first, then 1045609 (sorted order); the recorded history stands in for the
    second company."""
    wire = ScriptedTransport(
        {OLDER: [(200, fixture_bytes("submissions_older.json"))], **script}
    )
    out = io.StringIO()
    argv = ["fetch", "--cik", "1045609", "--cik", "93410", "--form", "10-K"]
    argv += ["--from", "2019-01-01", "--to", "2019-12-31", "--cache-dir", str(tmp_path)]
    return run(argv, AGENT, wire, FakeClock(), out), out.getvalue(), wire


SECOND_PAGES = {
    SECOND: [(200, fixture_bytes("submissions.json"))],
    SECOND_FILING + "0000093410-19-000008-index.htm": [
        (200, fixture_bytes("index_10-K-plain.htm"))
    ],
    SECOND_FILING + "cvx12312018-10kdoc.htm": [(200, b"the annual report")],
}


def asked(wire: ScriptedTransport) -> list[str]:
    return [url for url, _ in wire.calls]


def test_a_company_whose_history_is_missing_is_skipped_and_the_next_is_fetched(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    status, out, wire = two_companies(
        tmp_path, SECOND_PAGES
    )  # 93410's history is a 404

    err = capsys.readouterr().err
    assert status == 1
    assert "skipped company 93410" in err
    assert "answered 404" in err
    assert "skipped companies: 1, filings: 0" in err
    assert asked(wire).index(SUBMISSIONS) < asked(wire).index(
        SECOND
    )  # the failure came first
    assert out == "0000093410-19-000008 10-K 2019-02-22: cvx12312018-10kdoc.htm\n"


@pytest.mark.parametrize(
    "body",
    [
        b"[]",
        b"null",
        b'{"name": "CHEVRON CORP"}',
        b'{"name": "X", "filings": []}',
        b'{"name": "X", "filings": {"files": null}}',
    ],
)
def test_a_history_of_the_wrong_shape_skips_the_company_without_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], body: bytes
) -> None:
    status, out, wire = two_companies(
        tmp_path, {**SECOND_PAGES, SUBMISSIONS: [(200, body)]}
    )

    assert status == 1
    assert "skipped company 93410: unexpected response" in capsys.readouterr().err
    assert asked(wire).index(SUBMISSIONS) < asked(wire).index(SECOND)
    assert out.count("\n") == 1  # the second company was still fetched


def test_a_company_with_no_matching_filings_says_so_and_exits_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["fetch", "--cik", "93410", "--form", "S-1", "--from", "2019-01-01"]
    argv += ["--to", "2019-12-31", "--cache-dir", str(tmp_path)]
    wire = transport()
    out = io.StringIO()

    assert run(argv, AGENT, wire, FakeClock(), out) == 0

    assert (
        "company 93410: no filings match those forms and dates"
        in capsys.readouterr().err
    )
    assert out.getvalue() == ""


def test_fetch_records_each_filing_it_fetched(tmp_path: Path) -> None:
    status, _ = fetch(tmp_path, transport())

    assert status == 0
    (record,) = FilingLog(tmp_path).records()
    assert record.filing.accession == "0000093410-19-000008"
    assert record.documents == ("cvx12312018-10kdoc.htm",)


def test_a_filing_that_is_skipped_is_not_recorded(tmp_path: Path) -> None:
    status, _, _ = both(tmp_path, QUARTERLY_PAGE)  # the 10-K's pages answer 404

    assert status == 1
    assert [r.filing.form for r in FilingLog(tmp_path).records()] == ["10-Q"]


def run_index(tmp_path: Path, *extra: str) -> tuple[int, str]:
    out = io.StringIO()
    argv = ["index", "--cache-dir", str(tmp_path), *extra]
    return run(argv, {}, ScriptedTransport({}), FakeClock(), out), out.getvalue()


def test_index_builds_from_what_was_fetched_without_the_network(tmp_path: Path) -> None:
    fetch(tmp_path, transport())

    status, out = run_index(tmp_path)
    assert status == 0
    assert out.startswith("indexed 1 documents (0 reused), ")
    assert (tmp_path / "index" / "CURRENT").read_text() == "build-000001"

    status, out = run_index(tmp_path)
    assert out.startswith("indexed 1 documents (1 reused), ")


def test_index_with_nothing_fetched_says_so_and_changes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    status, out = run_index(tmp_path)

    assert (status, out) == (1, "")
    assert "run fetch first" in capsys.readouterr().err
    assert not (tmp_path / "index").exists()


def test_a_corrupt_filing_log_stops_fetch_and_index_with_a_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "filings.json").write_text("garbage")

    assert fetch(tmp_path, transport())[0] == 1
    assert run_index(tmp_path)[0] == 1

    err = capsys.readouterr().err
    assert err.count("delete it and run fetch") == 2


def test_the_token_ceiling_must_be_a_positive_number(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        run_index(tmp_path, "--max-tokens", "0")


def test_index_says_when_a_fetched_document_is_gone_from_the_cache(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fetch(tmp_path, transport())
    for stored in (tmp_path / "documents").rglob("*.htm"):
        stored.unlink()

    status, _ = run_index(tmp_path)

    assert status == 1
    assert "not in the document cache; fetch it again" in capsys.readouterr().err


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permissions")
def test_a_cache_folder_that_cannot_be_written_is_reported_not_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        status, _ = fetch(locked, transport())
    finally:
        locked.chmod(0o700)

    assert status == 1
    assert "Permission denied" in capsys.readouterr().err


def test_an_index_that_is_being_built_elsewhere_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fetch(tmp_path, transport())
    (tmp_path / "index").mkdir()
    with (tmp_path / "index" / ".lock").open("a") as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status, _ = run_index(tmp_path)

    assert status == 1
    assert "another build is running" in capsys.readouterr().err


def searchable(tmp_path: Path) -> Path:
    """An index of two small filings, built without any embedder."""
    world = World()
    build_index(tmp_path / "idx", world.records, world.cache)
    return tmp_path / "idx"


def run_search(
    index_dir: Path, *args: str, environ: dict[str, str] | None = None
) -> tuple[int, str]:
    out = io.StringIO()
    argv = ["search", *args, "--index-dir", str(index_dir)]
    status = run(argv, environ or {}, ScriptedTransport({}), FakeClock(), out)
    return status, out.getvalue()


def test_search_prints_where_else_a_collapsed_passage_appears(tmp_path: Path) -> None:
    world = World()
    world.add(
        "0000007084-24-000003", html("Item 4.02 Non-Reliance", "restated " + BODY)
    )
    build_index(tmp_path / "idx", world.records, world.cache)

    status, out = run_search(tmp_path / "idx", "restated", "--k", "5")

    assert status == 0
    assert out.count("restated") >= 1
    assert "also in: 0000007084-24-000003/main.htm@" in out
    assert out.count(". [") == 1  # one hit for the two identical passages


def test_search_prints_ranked_passages_with_citations_and_the_rankers(
    tmp_path: Path,
) -> None:
    status, out = run_search(searchable(tmp_path), "restated", "--k", "2")

    assert status == 0
    lines = out.splitlines()
    assert lines[0].startswith("1. [")
    assert (
        "ARCHER-DANIELS-MIDLAND CO, 8-K filed 2024-11-04, Item 4.02 Non-Reliance"
        in lines[0]
    )
    assert lines[1].startswith("   0000007084-24-000002 main.htm, characters ")
    assert (
        lines[2]
        .strip()
        .startswith(
            "https://www.sec.gov/Archives/edgar/data/7084/000000708424000002/main.htm"
        )
    )
    assert "restated" in lines[3]
    assert lines[-1] == "rankers: bm25"


def test_search_filters_by_form_and_date_and_company(tmp_path: Path) -> None:
    index_dir = searchable(tmp_path)
    status, out = run_search(index_dir, "results", "--form", "10-K")
    assert (status, out) == (0, "rankers: bm25\n")  # nothing is a 10-K
    assert run_search(index_dir, "results", "--cik", "7084")[1].startswith("1. [")
    assert run_search(index_dir, "results", "--cik", "1")[1] == "rankers: bm25\n"
    assert (
        run_search(index_dir, "results", "--from", "2025-01-01")[1] == "rankers: bm25\n"
    )


def test_search_without_an_index_says_to_build_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    status, out = run_search(tmp_path / "nowhere", "anything")
    assert (status, out) == (1, "")
    assert "run `filingstrawl index` first" in capsys.readouterr().err


def test_search_embeds_the_question_once_when_the_index_has_vectors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = World()
    fake = FakeEmbedder()
    build_index(tmp_path / "idx", world.records, world.cache, fake)
    fake.calls.clear()
    monkeypatch.setattr("filingstrawl.cli.embedder_from_env", lambda _environ: fake)

    status, out = run_search(tmp_path / "idx", "restated")

    assert status == 0
    assert out.splitlines()[-1] == "rankers: bm25, embeddings"
    assert fake.calls == [["restated"]]  # one call, one query


def test_search_reports_an_index_embedded_by_another_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    world = World()
    build_index(tmp_path / "idx", world.records, world.cache, FakeEmbedder(dimension=8))
    monkeypatch.setattr(
        "filingstrawl.cli.embedder_from_env", lambda _environ: FakeEmbedder(dimension=4)
    )
    status, out = run_search(tmp_path / "idx", "restated")
    assert (status, out) == (1, "")
    assert "the index was embedded with" in capsys.readouterr().err


def test_index_says_when_it_has_no_vectors_because_there_is_no_key(
    tmp_path: Path,
) -> None:
    fetch(tmp_path, transport())
    out = run_index(tmp_path)[1]
    assert (
        out.splitlines()[-1]
        == "no vectors: VOYAGE_API_KEY is not set, so search uses keywords only"
    )


def test_index_with_an_embedder_does_not_say_there_are_no_vectors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fetch(tmp_path, transport())
    monkeypatch.setattr(
        "filingstrawl.cli.embedder_from_env", lambda _environ: FakeEmbedder()
    )
    out = run_index(tmp_path)[1]
    assert "no vectors" not in out
    assert "vectors for 1 documents" in out


def run_ask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: Script | None
) -> tuple[int, str]:
    searchable(tmp_path)
    monkeypatch.setattr("filingstrawl.cli.model_from_env", lambda _environ: model)
    out = io.StringIO()
    argv = ["ask", "restated", "--index-dir", str(tmp_path / "idx")]
    argv += ["--cache-dir", str(tmp_path / "cache")]
    status = run(argv, {}, ScriptedTransport({}), FakeClock(), out)
    return status, out.getvalue()


def finish_with(
    status: str, cite: bool = False
) -> Callable[[ModelRequest], JsonObject]:
    def step(request: ModelRequest) -> JsonObject:
        hits = last_tool_data(request)["hits"]  # type: ignore[index]
        ids = [hits[0]["chunk_id"]] if cite else []
        answer = {"status": status, "answer": "It was restated.", "chunk_ids": ids}
        return reply(2, "finish", result=answer)

    return step


def test_ask_prints_the_answer_and_the_citation_of_each_passage_it_cites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = Script(
        [reply(1, "search", query="restated"), finish_with("answered", True)]
    )

    status, out = run_ask(tmp_path, monkeypatch, model)

    assert status == 0
    lines = out.splitlines()
    assert lines[0] == "It was restated."
    assert "ARCHER-DANIELS-MIDLAND CO, 8-K filed 2024-11-04, Item 4.02" in lines[1]
    assert lines[2].startswith("    0000007084-24-000002 main.htm, characters ")
    assert lines[3].strip().startswith("https://www.sec.gov/Archives/")
    assert (tmp_path / "cache" / "agent" / "spend.jsonl").is_file()


def test_ask_says_not_in_the_corpus_and_exits_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = Script([reply(1, "search", query="restated"), finish_with("not_in_corpus")])
    assert run_ask(tmp_path, monkeypatch, model) == (0, "not in the corpus\n")


def test_ask_exits_one_when_the_run_is_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    forged = reply(
        2, "finish", result={"status": "answered", "answer": "x", "chunk_ids": ["zz"]}
    )
    model = Script([reply(1, "search", query="restated"), forged, forged, forged])

    status, out = run_ask(tmp_path, monkeypatch, model)

    assert status == 1
    assert out.startswith("stopped: no answer")


def test_ask_without_a_key_cannot_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_ask(tmp_path, monkeypatch, None) == (2, "")
    assert "ANTHROPIC_API_KEY is not set" in capsys.readouterr().err


def test_ask_without_an_index_says_to_build_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = io.StringIO()
    argv = ["ask", "q", "--index-dir", str(tmp_path / "none")]
    assert run(argv, {}, ScriptedTransport({}), FakeClock(), out) == 2
    assert "run `filingstrawl index` first" in capsys.readouterr().err


def test_ask_cannot_start_when_the_spend_folder_does_not_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    searchable(tmp_path)
    model = Script([])
    monkeypatch.setattr("filingstrawl.cli.model_from_env", lambda _environ: model)
    argv = ["ask", "restated", "--index-dir", str(tmp_path / "idx")]
    argv += ["--cache-dir", str(tmp_path / "cache")]
    argv += ["--spend-file", str(tmp_path / "nowhere" / "spend.jsonl")]
    out = io.StringIO()

    assert run(argv, {}, ScriptedTransport({}), FakeClock(), out) == 2
    assert "spend file does not exist" in capsys.readouterr().err
    assert model.seen == []


def test_ask_cannot_start_when_the_query_embedder_does_not_fit_the_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    world = World()
    build_index(tmp_path / "idx", world.records, world.cache, FakeEmbedder(dimension=8))
    monkeypatch.setattr(
        "filingstrawl.cli.embedder_from_env", lambda _environ: FakeEmbedder(dimension=4)
    )
    model = Script([])
    monkeypatch.setattr("filingstrawl.cli.model_from_env", lambda _environ: model)
    argv = ["ask", "restated", "--index-dir", str(tmp_path / "idx")]
    argv += ["--cache-dir", str(tmp_path / "cache")]
    out = io.StringIO()

    assert run(argv, {}, ScriptedTransport({}), FakeClock(), out) == 2
    assert "the index was embedded with" in capsys.readouterr().err
    assert model.seen == []  # no paid call was made
