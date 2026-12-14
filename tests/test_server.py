from typing import Any, cast

import pytest
from fakes import FakeEmbedder, corpus, corpus_identity, vec
from mcp import Client
from mcp.server import MCPServer
from mcp_types import CallToolResult

from filingstrawl.limits import LimitedEmbedder
from filingstrawl.search import Searcher
from filingstrawl.server import build_server

TEXTS = [
    "annual report filed late because of an investigation",
    "report of the quarter results",
    "annual report risk factors",
]


@pytest.fixture
def searcher() -> Searcher:
    return Searcher(corpus(TEXTS))


@pytest.fixture
def server(searcher: Searcher) -> MCPServer:
    return build_server(searcher)


async def call(
    server: MCPServer, tool: str, arguments: dict[str, Any]
) -> CallToolResult:
    async with Client(server) as client:
        return await client.call_tool(tool, arguments)


def structured(result: CallToolResult) -> dict[str, Any]:
    assert not result.is_error, result.content
    assert result.structured_content is not None
    return cast("dict[str, Any]", result.structured_content)


@pytest.mark.anyio
async def test_exactly_three_read_only_tools_with_typed_schemas(
    server: MCPServer,
) -> None:
    async with Client(server) as client:
        tools = (await client.list_tools()).tools

    assert {t.name for t in tools} == {"search", "get_passage", "list_filings"}
    for tool in tools:
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is True
        assert tool.output_schema is not None
    search = next(t for t in tools if t.name == "search")
    assert search.input_schema["required"] == ["query"]
    assert search.input_schema["properties"]["k"]["maximum"] == 20


@pytest.mark.anyio
async def test_search_returns_what_the_searcher_returns(
    server: MCPServer, searcher: Searcher
) -> None:
    expected = searcher.search("annual report", 5)

    got = structured(await call(server, "search", {"query": "annual report"}))

    assert got["rankers"] == list(expected.rankers)
    assert [h["chunk_id"] for h in got["hits"]] == [h.chunk.id for h in expected.hits]
    assert [h["score"] for h in got["hits"]] == [h.score for h in expected.hits]
    first, hit = got["hits"][0], expected.hits[0]
    assert first["text"] == hit.chunk.text
    assert first["citation"]["url"] == hit.citation.url
    assert first["citation"]["start"] == hit.citation.start


@pytest.mark.anyio
async def test_search_filters_and_k_limit_the_hits(server: MCPServer) -> None:
    one = structured(await call(server, "search", {"query": "report", "k": 1}))
    none = structured(
        await call(
            server, "search", {"query": "report", "filters": {"forms": ["10-K"]}}
        )
    )

    assert len(one["hits"]) == 1
    assert none["hits"] == []


@pytest.mark.anyio
async def test_search_refuses_k_above_the_limit_and_an_empty_query(
    server: MCPServer,
) -> None:
    too_many = await call(server, "search", {"query": "report", "k": 21})
    empty = await call(server, "search", {"query": ""})
    blank = await call(server, "search", {"query": "  \n "})
    huge = await call(server, "search", {"query": "x" * 2001})

    assert too_many.is_error
    assert empty.is_error
    assert blank.is_error
    assert huge.is_error


@pytest.mark.anyio
async def test_get_passage_reads_a_passage_found_by_search(
    server: MCPServer,
) -> None:
    hit = structured(await call(server, "search", {"query": "investigation"}))["hits"][
        0
    ]

    passage = structured(
        await call(server, "get_passage", {"chunk_id": hit["chunk_id"]})
    )

    assert passage["text"] == hit["text"]
    assert passage["citation"] == hit["citation"]


@pytest.mark.anyio
async def test_an_unknown_chunk_id_is_a_tool_error_that_says_what_to_do(
    server: MCPServer,
) -> None:
    result = await call(server, "get_passage", {"chunk_id": "nope"})

    assert result.is_error
    assert "use one from `search`" in str(result.content)


@pytest.mark.anyio
async def test_list_filings_matches_the_searcher_and_a_bad_date_is_refused(
    server: MCPServer, searcher: Searcher
) -> None:
    got = structured(await call(server, "list_filings", {}))
    bad = await call(server, "list_filings", {"filters": {"start": "last week"}})

    assert [f["accession"] for f in got["filings"]] == [
        f.accession for f in searcher.list_filings()
    ]
    assert bad.is_error


@pytest.mark.anyio
@pytest.mark.parametrize("tool", ["search", "list_filings"])
@pytest.mark.parametrize("field", ["ciks", "forms"])
async def test_an_empty_ciks_or_forms_list_is_a_tool_error_that_says_what_to_do(
    server: MCPServer, tool: str, field: str
) -> None:
    arguments: dict[str, Any] = {"filters": {field: []}}
    if tool == "search":
        arguments["query"] = "report"

    result = await call(server, tool, arguments)

    assert result.is_error
    assert "leave the field out" in str(result.content)


@pytest.mark.anyio
async def test_a_refused_query_embedding_is_a_tool_error_that_says_so() -> None:
    inner = FakeEmbedder(dimension=2)
    limited = LimitedEmbedder(inner, 1, lambda: 0.0)
    vectors = [vec(1, 0), vec(0, 1), vec(1, 1)]
    index = corpus(TEXTS, vectors=vectors)
    server = build_server(Searcher(index, limited))
    inner_identity = corpus_identity("query")
    assert inner.identity("query").dimension == inner_identity.dimension

    first = await call(server, "search", {"query": "report"})
    second = await call(server, "search", {"query": "report"})

    assert not first.is_error
    assert second.is_error
    assert "limit reached" in str(second.content)


@pytest.mark.anyio
async def test_an_embedding_service_failure_does_not_reach_the_caller() -> None:
    inner = FakeEmbedder(dimension=2, broken=True)
    index = corpus(TEXTS, vectors=[vec(1, 0), vec(0, 1), vec(1, 1)])
    server = build_server(Searcher(index, inner))

    result = await call(server, "search", {"query": "report"})

    assert result.is_error
    assert "service is down" not in str(result.content)
    assert "try again" in str(result.content)
