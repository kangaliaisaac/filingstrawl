# `filingstrawl`

A Python library that answers questions about public company filings and shows where each answer came from.

- [`filingstrawl`](#filingstrawl)
  - [What it is](#what-it-is)
  - [How to use it](#how-to-use-it)
  - [How not to use it](#how-not-to-use-it)
  - [Design](#design)
  - [References](#references)
  - [Licence](#licence)

**Status: building.** The intent, the spec, the plan and a labelled question set exist. Ingestion from EDGAR (`filingstrawl fetch`) and the index (`filingstrawl index`) work; ranking and the rest are not built yet.

## What it is

You ask a question in plain language; `filingstrawl` returns ranked passages from SEC EDGAR filings, each with a citation to the filing, the section and the character span. The work is the retrieval engine underneath: it fetches filings, splits them into chunks, indexes them, ranks the chunks, collapses near-duplicate boilerplate and measures how good the result is. A thin agent built on [`loomcore`](https://github.com/kangaliaisaac/loomcore) writes an answer from the passages.

Amendments (`/A`) and late-filing notices (`NT 10-K`, `NT 10-Q`) are first-class: they are fetched, indexed and findable as their own kinds of document.

## How to use it

Fetching works today. Set a User-Agent that names you and a contact address (the SEC requires it), then fetch the filings you want; documents are cached under `.filingstrawl/` and never fetched twice:

```bash
export FILINGSTRAWL_USER_AGENT="Jane Doe jane@example.com"
uv run filingstrawl fetch --cik 7084 --form 10-K --form 10-K/A --from 2024-01-01 --to 2025-12-31
```

Then build the index from what was fetched. It needs no network; with `VOYAGE_API_KEY` set it also computes embeddings (the text of the filings is sent to Voyage), otherwise the index has no vectors and search will use keywords only:

```bash
uv run filingstrawl index
```

Search is not usable yet. The target, to be replaced by an example that a test runs:

```python
# Target API, not working code.
hits = search(Query("Why was the annual report filed late?"), k=5)
for hit in hits:
    print(hit.citation.company, hit.citation.form, hit.citation.section, hit.score)
```

## How not to use it

- It finds passages. It does not give investment advice and does not compute financial figures.
- It covers the filing types in [spec.md](spec.md) only; a question about anything else gets "not in the corpus".
- The index is files, read into memory: it suits tens of thousands of chunks, not millions.
- The fetcher follows the SEC's access rules and needs a `User-Agent` that names you and a contact address. Do not point it at EDGAR without one.
- Filing text sent to an embedding provider leaves your machine; without a key, search uses keywords only.

## Design

- [intent.md](intent.md): what it is for and what it will not do.
- [spec.md](spec.md): the contract for v0.1.
- [evals/questions.jsonl](evals/questions.jsonl): 60 labelled questions, 40 for tuning and 20 held out, each with quotes from the filing that answer it.

## References

- [SEC: accessing EDGAR data](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data): the rate limit and `User-Agent` rules the fetcher follows.
- Robertson and Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009): the keyword ranking baseline.
- Cormack, Clarke and Büttcher, *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods* (SIGIR 2009): how the two rankings are joined.
- Broder, *On the resemblance and containment of documents* (1997): MinHash, used to find near-duplicates.
- Mueller and Guido, *Introduction to Machine Learning with Python*, chapter 5: precision, recall and how to evaluate a model.

## Licence

MIT. See [LICENSE](LICENSE).
