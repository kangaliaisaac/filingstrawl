import io
from collections.abc import AsyncIterator
from pathlib import Path

import httpx2
import pytest
from fakes import FakeClock, ScriptedTransport, World, corpus
from keys import ISSUER, NOW, POLICY, RESOURCE, list_tools, mint
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from starlette.types import ASGIApp

from filingstrawl.cli import run
from filingstrawl.index import build_index
from filingstrawl.search import Searcher
from filingstrawl.server import build_app


def serve_args(tmp_path: Path, *extra: str) -> list[str]:
    key = tmp_path / "key.pem"
    key.write_text(POLICY.public_key)
    return [
        "serve",
        "--issuer",
        ISSUER,
        "--resource",
        RESOURCE,
        "--public-key-file",
        str(key),
        "--index-dir",
        str(tmp_path / "idx"),
        *extra,
    ]


def start(tmp_path: Path, argv: list[str]) -> int:
    return run(argv, {}, ScriptedTransport({}), FakeClock(), io.StringIO())


@pytest.fixture
def served(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Builds an index, runs `serve` with the web host replaced, and records what
    it was given."""
    world = World()
    build_index(tmp_path / "idx", world.records, world.cache)
    seen: dict[str, object] = {}

    def fake_run(app: ASGIApp, **options: object) -> None:
        seen["app"] = app
        seen.update(options)

    monkeypatch.setattr("filingstrawl.cli.uvicorn.run", fake_run)
    seen["status"] = start(tmp_path, serve_args(tmp_path, "--port", "9001"))
    return seen


def test_serve_starts_the_app_on_loopback_by_default(
    served: dict[str, object],
) -> None:
    assert served["status"] == 0
    assert served["host"] == "127.0.0.1"
    assert served["port"] == 9001


@pytest.mark.anyio
async def test_a_client_with_a_token_lists_and_calls_the_tools_over_http(
    served: dict[str, object],
) -> None:
    app = served["app"]
    async with app.router.lifespan_context(app):  # type: ignore[attr-defined]
        http = httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app),  # type: ignore[arg-type]
            base_url="https://filings.example.test",
            headers={"Authorization": f"Bearer {mint()}"},
        )
        async with Client(streamable_http_client(RESOURCE, http_client=http)) as client:
            tools = {t.name for t in (await client.list_tools()).tools}
            found = await client.call_tool("search", {"query": "restated"})

    assert tools == {"search", "get_passage", "list_filings"}
    assert not found.is_error
    assert found.structured_content is not None
    assert found.structured_content["hits"]


@pytest.fixture
async def http() -> AsyncIterator[httpx2.AsyncClient]:
    app = build_app(Searcher(corpus(["annual report"])), POLICY, lambda: NOW)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app),
            base_url="https://filings.example.test",
        ) as client,
    ):
        yield client


@pytest.mark.anyio
async def test_the_endpoint_answers_posts_only(http: httpx2.AsyncClient) -> None:
    headers = {
        "Authorization": f"Bearer {mint()}",
        "MCP-Protocol-Version": "2026-07-28",
    }

    for refused in (
        await http.get("/mcp", headers=headers),
        await http.delete("/mcp", headers=headers),
    ):
        assert refused.status_code == 405
        assert refused.headers["Allow"] == "POST"


@pytest.mark.anyio
async def test_a_request_that_does_not_name_this_revision_is_refused(
    http: httpx2.AsyncClient,
) -> None:
    auth = {"Authorization": f"Bearer {mint()}"}

    assert (await http.get("/mcp", headers=auth)).status_code == 400
    old = {**auth, "MCP-Protocol-Version": "2025-06-18"}
    assert (await http.get("/mcp", headers=old)).status_code == 400
    assert (await http.post("/mcp", headers=old, json={})).status_code == 400


@pytest.mark.anyio
async def test_a_foreign_host_or_origin_is_refused_before_anything_else(
    http: httpx2.AsyncClient,
) -> None:
    token = mint()
    elsewhere = httpx2.AsyncClient(
        transport=http._transport,
        base_url="https://evil.example.test",
    )

    assert (await list_tools(elsewhere, token)).status_code == 421
    assert (
        await list_tools(http, token, {"Origin": "https://evil.example.test"})
    ).status_code == 403
    assert (
        await list_tools(http, token, {"Origin": "https://filings.example.test"})
    ).status_code == 200


def test_serve_without_an_index_says_to_build_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert start(tmp_path, serve_args(tmp_path)) == 2
    assert "run `filingstrawl index` first" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("flag", "value", "message"),
    [
        ("--public-key-file", "missing.pem", "not a readable PEM public key"),
        ("--resource", "filings.example.test/mcp", "must be an http(s) URL"),
        ("--issuer", "ftp://auth.example.test", "must be an http(s) URL"),
        ("--resource", "https://:8443/mcp", "must be an http(s) URL"),
        ("--resource", "https://filings.example.test:99999/mcp", "bad port"),
        ("--resource", "https://filings.example.test:abc/mcp", "bad port"),
        ("--resource", "http://filings.example.test/mcp", "must be https"),
        ("--issuer", "http://auth.example.test", "must be https"),
    ],
)
def test_serve_cannot_start_with_a_bad_key_or_url(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    flag: str,
    value: str,
    message: str,
) -> None:
    build_index(tmp_path / "idx", World().records, World().cache)
    argv = serve_args(tmp_path)
    argv[argv.index(flag) + 1] = value

    assert start(tmp_path, argv) == 2
    assert message in capsys.readouterr().err


def test_serve_has_no_way_to_start_without_auth(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as stopped:
        start(tmp_path, ["serve", "--index-dir", str(tmp_path)])

    assert stopped.value.code == 2
