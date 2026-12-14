# Changelog

## Unreleased

The MCP tools refuse an empty `ciks` or `forms` filter list with a tool error; before, an empty list meant no filter. Leave the field out to not filter.

## 0.1.0

First release. Fetches SEC filings, indexes them as canonical text with citable character spans, ranks passages by BM25 fused with embeddings, collapses near-duplicate boilerplate, and measures recall and precision on a labelled question set in CI. A thin agent, built on `loomcore`, writes cited answers. `filingstrawl serve` exposes `search`, `get_passage` and `list_filings` as read-only MCP tools over Streamable HTTP (revision 2026-07-28); it verifies bearer tokens, issues none, and caps paid query embeddings at 60 a minute by default. Install it from the `v0.1.0` tag; there is no PyPI release.
