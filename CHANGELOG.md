# Changelog

## 0.1.0

First release. Fetches SEC filings, indexes them as canonical text with citable character spans, ranks passages by BM25 fused with embeddings, collapses near-duplicate boilerplate, and measures recall and precision on a labelled question set in CI. A thin agent, built on `loomcore`, writes cited answers. Install it from the `v0.1.0` tag; there is no PyPI release.
