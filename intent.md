# `filingstrawl`: intent

- [`filingstrawl`: intent](#filingstrawl-intent)
  - [What it is](#what-it-is)
  - [Who it is for](#who-it-is-for)
  - [What it commits to](#what-it-commits-to)
  - [What it will not do in v0.1](#what-it-will-not-do-in-v01)
  - [Done means](#done-means)

## What it is

`filingstrawl` answers questions about public company filings and shows where each answer came from. You ask in plain language; it returns the passages that answer the question, each with a citation to the filing, the section and the place in it.

The work is the retrieval engine underneath, not the chat on top. It fetches filings from SEC EDGAR, splits them into chunks, indexes them, ranks the chunks against a question, collapses near-duplicate boilerplate and measures how good the result is. A thin agent, built on [`loomcore`](https://github.com/kangaliaisaac/loomcore), asks the engine and writes the answer from the passages it gets back. [spec.md](spec.md) is the contract.

## Who it is for

- **An analyst** who wants to ask a filing a question and check the answer against the text, without trusting a summary.
- **Another program** that needs the public fetch-and-retrieve step as a library: ask for passages, get passages with citations.

## What it commits to

- **Every answer is checkable.** A passage comes with its filing, form type, filing date, section and character span, so a reader can open the source and see the same words.
- **Retrieval is measured before it is built.** A labelled question set and the metrics (recall@k, precision) are written first, and a change that makes them worse by more than the spec's tolerance fails CI.
- **Amendments and late notices are first-class.** The `/A` amendments (restatements) and the NT 10-K and NT 10-Q late-filing notices are fetched, indexed and findable as their own kinds of document.
- **Near-duplicates collapse.** Boilerplate repeated across years and companies is returned once, with the filings it appears in.
- **No repeated indexing.** Each document is recorded by a hash of its bytes, so one already indexed is not indexed again.
- **Public data only.** The corpus is what EDGAR publishes. No licensed data and no keys in the repo; the fetcher follows the SEC's access rules.
- **Functional core, imperative shell.** Ranking, chunking and scoring are pure; network, disk and clock sit at thin edges and are passed in.

## Also in v0.1.0: an MCP server

Other programs can reach the engine without importing it: an MCP server exposes `search`, `get_passage` and `list_filings` as read-only tools over Streamable HTTP, behind bearer-token auth. It adds no retrieval of its own; the passages, citations and eval numbers are the engine's. It answers questions of its callers; it does not hold their data, write anything, or run the agent.

## What it will not do in v0.1

- Give investment advice, or compute financial figures. It finds passages; it does not analyse them.
- Be a hosted service or a UI. v0.1 is a library with a thin agent and an MCP server (spec section 11); the deployment comes after v0.1. The index is files, in v0.1 and in the deployed container. No database.
- Cover every filing type. In scope:
  - periodic financials (10-K, 10-Q, 20-F, their amendments and the NT late notices)
  - material events (8-K, 6-K)
  - registration and offerings (S-1, S-3, S-4, 424B, 425)
  - ownership and insiders (Forms 3, 4, 5, 13D, 13G, 13F, 144)
  - governance and M&A (proxies, SC 13E3, tender offers)

  The spec has the exact list. For v0.1 the minimum is 10-K, 10-Q, 8-K, their amendments, the NT 10-K and NT 10-Q notices, S-1 with its amendments, and DEF 14A proxy statements; the rest follow if time allows. A question about anything else gets an honest "not in the corpus".
- Chase the best possible ranking. It aims for a measured, explained baseline, with the numbers in the README.

## Done means

A natural-language question returns ranked passages with correct citations; near-duplicate boilerplate is collapsed; and recall@k and precision are reported on a held-out question set and tracked in CI. Along the way:

- the spec and the labelled question set exist before the engine;
- ingestion works for one real company in each of the 11 sectors, for the minimum types above, including amendments and late notices;
- the `README` carries an example that a test runs, so the text cannot drift from the code;
- a short write-up says what makes retrieval good and how it was measured.
