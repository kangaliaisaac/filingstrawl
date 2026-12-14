# `filingstrawl`

A Python library that answers questions about public company filings and shows where each answer came from.

- [`filingstrawl`](#filingstrawl)
  - [What it is](#what-it-is)
  - [How to use it](#how-to-use-it)
  - [How well it retrieves](#how-well-it-retrieves)
  - [How not to use it](#how-not-to-use-it)
  - [Design](#design)
  - [References](#references)
  - [Licence](#licence)

**Status: v0.1.** Fetching, indexing, ranking with duplicate collapsing, the retrieval eval in CI and a thin answering agent and a token-checked MCP server work. It needs Python 3.15 or later, and it is not on PyPI: install it from the `v0.1.0` tag on GitHub, which builds from source. What made retrieval better, and by how much, is in [docs/writeup.md](docs/writeup.md); changes are in [CHANGELOG.md](CHANGELOG.md).

## What it is

You ask a question in plain language; `filingstrawl` returns ranked passages from SEC EDGAR filings, each with a citation to the filing, the section and the character span. The work is the retrieval engine underneath: it fetches filings, splits them into chunks, indexes them, ranks the chunks, collapses near-duplicate boilerplate and measures how good the result is. A thin agent built on [`loomcore`](https://github.com/kangaliaisaac/loomcore) writes an answer from the passages.

Amendments (`/A`) and late-filing notices (`NT 10-K`, `NT 10-Q`) are first-class: they are fetched, indexed and findable as their own kinds of document.

## How to use it

Install it from the tag (`loomcore`, the agent harness it depends on, is installed from its own tag the same way, and `pip` or `uv pip` both work):

```bash
pip install "filingstrawl @ git+https://github.com/kangaliaisaac/filingstrawl@v0.1.0"
```

Set a User-Agent that names you and a contact address (the SEC requires it), then fetch the filings you want; documents are cached under `.filingstrawl/` and never fetched twice:

```bash
export FILINGSTRAWL_USER_AGENT="Jane Doe jane@example.com"
uv run filingstrawl fetch --cik 7084 --form 10-K --form 10-K/A --from 2024-01-01 --to 2025-12-31
```

Then build the index from what was fetched. It needs no network; with `VOYAGE_API_KEY` set it also computes embeddings (the text of the filings is sent to Voyage), otherwise the index has no vectors and search will use keywords only:

```bash
uv run filingstrawl index
```

Search runs on the index that `filingstrawl index` builds. The example below runs offline on the recorded snapshot the eval uses (`evals/snapshot/`: 42 real filings with their embeddings recorded), so it needs no network and no key. The snapshot holds vectors only for the eval's own questions (this one is the first), so another question needs `Searcher(snap.index, None)`, which ranks with BM25 alone. A test runs it from the repository root and checks the output:

<!-- example -->
```python
from pathlib import Path

from filingstrawl.search import Searcher, SearchFilters
from filingstrawl.snapshot import load_snapshot

snap = load_snapshot(Path("evals/snapshot"))
searcher = Searcher(snap.index, snap.embedder)
question = "Why could Archer-Daniels-Midland not file its annual report for 2023 on time?"
result = searcher.search(question, 3, SearchFilters(forms=frozenset({"NT 10-K"})))
for hit in result.hits:
    c = hit.citation
    print(f"{c.company}, {c.form} filed {c.filed}, characters {c.start} to {c.end}")
    print(f"    {c.url}")
```

<!-- example-output -->
```text
Archer-Daniels-Midland Co, NT 10-K filed 2024-03-01, characters 2048 to 4392
    https://www.sec.gov/Archives/edgar/data/7084/000119312524054362/d33594dnt10k.htm
Chemours Co, NT 10-K filed 2024-02-29, characters 2083 to 4069
    https://www.sec.gov/Archives/edgar/data/1627223/000119312524051942/d768418dnt10k.htm
Archer-Daniels-Midland Co, NT 10-K filed 2024-03-01, characters 0 to 2046
    https://www.sec.gov/Archives/edgar/data/7084/000119312524054362/d33594dnt10k.htm
```

Each hit carries a citation: the company, the form, the filing date, the section and the character span of the passage in the filing's text. On your own index, `uv run filingstrawl search "<question>"` prints the same, and `uv run filingstrawl ask "<question>"` has the agent write a one- or two-sentence answer that cites the passages it used (it needs `ANTHROPIC_API_KEY` and spends money: at most $0.50 a run and $10 a month of model spend, and a run that reaches a limit gives no answer; with `VOYAGE_API_KEY` set, each search also pays for one query embedding, and a run makes at most 6 searches).

## How well it retrieves

Scores on the 56 answerable questions of the 60 labelled ones (`dev` 37, `test` 19; the 4 unanswerable ones test the agent and are not scored here). The questions come from 42 filings (`evals/corpus.json`), so the scores hold for that set only. `dev` was used to choose the design; `test` was never used to tune anything. Recall@k is, for each question, the share of its evidence quotes found in the top k passages, averaged over questions; precision@5 is the share of the top 5 passages that hold evidence; MRR is the mean of 1 over the rank of the first passage that does. "Collapsed" means near-duplicate passages come back once. The shipped configuration is BM25 with embeddings, collapsed; CI fails a pull request whose `dev` recall@10 or precision@5 falls more than 0.02 below `evals/baseline.json`.

<!-- eval-numbers -->
| configuration | dev recall@5 | dev recall@10 | dev precision@5 | dev MRR | test recall@10 | test precision@5 | dev duplicate rate@10 |
|---|---|---|---|---|---|---|---|
| bm25 | 0.649 | 0.676 | 0.135 | 0.456 | 0.789 | 0.095 | 0.027 |
| fused | 0.730 | 0.811 | 0.151 | 0.558 | 0.947 | 0.147 | 0.027 |
| bm25_collapsed | 0.649 | 0.676 | 0.130 | 0.458 | 0.789 | 0.095 | 0.000 |
| fused_collapsed | 0.730 | 0.811 | 0.146 | 0.558 | 0.947 | 0.147 | 0.000 |
<!-- end eval-numbers -->

`uv run python evals/score.py` rewrites `evals/scores.json` and prints this table; a test fails when the table here differs from `evals/scores.json`.

### As an MCP server

`serve` exposes `search`, `get_passage` and `list_filings` as read-only tools over Streamable HTTP (MCP revision 2026-07-28). It is a resource server: it verifies bearer tokens issued by an authorization server you run, and it will not start without the settings that do so. Give it the issuer, its own public URL, and the issuer's RS256 or ES256 public key:

```bash
uv run filingstrawl serve --issuer https://auth.example.com \
  --resource https://filings.example.com/mcp --public-key-file issuer.pem
```

A token must be signed by that key, name the issuer, have `https://filings.example.com/mcp` as its audience, carry an `exp` and include the scope `filings:read`. See [spec.md](spec.md), section 11. With `VOYAGE_API_KEY` set, each `search` call pays for one query embedding; the server lets 60 a minute through (`--query-embeddings-per-minute`) and answers the rest with an error.

## How not to use it

- It finds passages. It does not give investment advice and does not compute financial figures.
- It covers the filing types in [spec.md](spec.md) only; a question about anything else gets "not in the corpus".
- The index is files, read into memory: it suits tens of thousands of chunks, not millions.
- The fetcher follows the SEC's access rules and needs a `User-Agent` that names you and a contact address. Do not point it at EDGAR without one.
- Filing text sent to an embedding provider leaves your machine; without a key, search uses keywords only.

## Design

- [intent.md](intent.md): what it is for and what it will not do.
- [spec.md](spec.md): the contract for v0.1.
- [docs/writeup.md](docs/writeup.md): what made retrieval better and by how much.
- [evals/questions.jsonl](evals/questions.jsonl): 60 labelled questions, 40 for tuning and 20 held out, each with quotes from the filing that answer it.

## References

- [SEC: accessing EDGAR data](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data): the rate limit and `User-Agent` rules the fetcher follows.
- Robertson and Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009): the keyword ranking baseline.
- Cormack, Clarke and Büttcher, *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods* (SIGIR 2009): how the two rankings are joined.
- Broder, *On the resemblance and containment of documents* (1997): MinHash, used to find near-duplicates.
- Mueller and Guido, *Introduction to Machine Learning with Python*, chapter 5: precision, recall and how to evaluate a model.

## Licence

MIT. See [LICENSE](LICENSE).
