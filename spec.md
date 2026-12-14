# `filingstrawl`: spec

- [`filingstrawl`: spec](#filingstrawl-spec)
  - [1. Scope](#1-scope)
  - [2. Ingestion](#2-ingestion)
  - [3. Text and chunks](#3-text-and-chunks)
  - [4. The index](#4-the-index)
  - [5. Ranking](#5-ranking)
  - [6. Near-duplicates](#6-near-duplicates)
  - [7. The agent](#7-the-agent)
  - [8. The retrieval eval](#8-the-retrieval-eval)
  - [9. Layout](#9-layout)
  - [10. Done for v0.1](#10-done-for-v01)
  - [11. The MCP server](#11-the-mcp-server)

The contract for v0.1. [intent.md](intent.md) says what `filingstrawl` is for; this file says what it does. Where the two differ, this file wins.

Python 3.15, `src/` layout, full type hints, mypy strict. 
Chunking, ranking, deduplication and scoring are plain functions: the same input always gives the same output, and they touch nothing outside themselves. Code that needs the network, the disk or the current time does not reach for it directly; the caller hands it in as an argument. A test can then pass a recorded response, an in-memory store or a fixed date, and run offline with the same result every time.

## 1. Scope

Form codes as EDGAR writes them.

| Group | Needed for v0.1 | Later |
| --- | --- | --- |
| Periodic financials | `10-K`, `10-K/A`, `10-Q`, `10-Q/A`, `NT 10-K`, `NT 10-Q` | `20-F`, `20-F/A`, `NT 10-K/A`, `NT 10-Q/A` |
| Material events | `8-K`, `8-K/A` | `6-K`, `6-K/A` |
| Registration and offerings | `S-1`, `S-1/A` | `S-3`, `S-4` and their `/A`, `424B1` to `424B5`, `424B7`, `424B8`, `425` |
| Ownership and insiders | | `3`, `4`, `5` and their `/A`, `SC 13D`, `SC 13G`, `13F-HR`, `13F-NT`, `144` |
| Governance and M&A | `DEF 14A` | `PREM14A`, `DEFM14A`, `SC 13E3`, `SC TO-T`, `SC 14D9` |

A form outside the "needed" column is fetched only once it has a test. EDGAR has renamed some forms over time (the 13D and 13G schedules among them), so each code is checked against real filing metadata before it is added.

The corpus for v0.1 is one company for each of the 11 GICS sectors, with filings dated 2024-01-01 to 2025-12-31. It must hold at least two amendments, two late-filing notices and one `S-1`.

| Sector | Company | CIK | Also chosen for |
| --- | --- | --- | --- |
| Energy | Chevron | 93410 | |
| Materials | Chemours | 1627223 | `NT 10-K` (February 2024) |
| Industrials | Boeing | 12927 | |
| Consumer discretionary | Macy's | 794367 | |
| Consumer staples | Archer-Daniels-Midland | 7084 | `10-K/A` and `10-Q/A` (restated segment figures) |
| Health care | Pfizer | 78003 | |
| Financials | Charles Schwab | 316709 | |
| Information technology | Super Micro Computer | 1375365 | `NT 10-K` (fiscal 2024) |
| Communication services | Reddit | 1713445 | `S-1` and `S-1/A` (2024 listing) |
| Utilities | NextEra Energy | 753308 | |
| Real estate | Prologis | 1045609 | |

Each CIK, and each filing named in the last column, is confirmed against EDGAR metadata at the first fetch. A company that fails a requirement is swapped for another in its sector.

## 2. Ingestion

**Input:** a list of CIKs, the forms, and a filing-date range.

**Access rules** ([SEC: accessing EDGAR data](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data)):

- At most 5 requests a second by default; the SEC's limit is 10 across all machines of one user.
- Every request declares a `User-Agent` naming the caller and a contact address. It is read from `FILINGSTRAWL_USER_AGENT`; there is no default, and the fetcher refuses to start without it.
- A throttled or refused request is retried with exponential backoff, a few times, then fails with the URL and the status.
- Only what is asked for is downloaded.

**Sources:** the filing history from `https://data.sec.gov/submissions/CIK##########.json` (10-digit CIK, plus the older-history files it lists), and documents from `https://www.sec.gov/Archives/edgar/data/`. The JSON field names are pinned by a recorded response in the tests.

**Output:** for each filing a `Filing` (CIK, company name, accession number, form, filing date, report date, primary document name) and its documents (accession, name, URL, raw bytes). Which documents v0.1 takes depends on the form:

| Form | Documents taken |
| --- | --- |
| `8-K`, `8-K/A` | primary document and `EX-99` exhibits (press releases and the like, where the substance often is) |
| `10-K`, `10-K/A` | primary document, and `EX-13` (the annual report to shareholders) when the filing has one |
| `10-Q`, `10-Q/A`, `NT 10-K`, `NT 10-Q` | primary document |
| `S-1`, `S-1/A` | primary document (the prospectus); an amendment that only adds exhibits adds little text |
| `DEF 14A` | primary document (the proxy statement) |

Other exhibits (contracts, certifications, consents, data files) are left for later. A filing whose documents cannot be fetched (a missing page, or a document name that is not a plain file name) is reported and skipped, as is a company whose history cannot be listed, and the run goes on; the command exits non-zero if anything was skipped. Documents already fetched are not fetched again on a re-run. `fetch` records each filing it fetched, and the names of the documents taken for it, in `filings.json` next to the cache, so that indexing needs no network.

In v0.1, raw documents are cached on the local disk by accession number and document name, never fetched twice (the index page that lists an `8-K`'s or `10-K`'s exhibits included) and not committed. Names that come from the network are checked before they are used as file names. This suits a corpus of 11 companies and is not the long-term design: a larger corpus would need compression, a size limit or object storage. The cache is passed in (see the top of this file), so it can be replaced without changing the rest.

## 3. Text and chunks

**Canonical text.** Each document becomes one plain-text string: visible text only (hidden content, scripts, styles and the page head are left out), a blank line between blocks, one line per table row, whitespace normalised (the non-breaking space included). A table is one block; a table inside a table cell joins that cell. A plain-text document is split into blocks at blank lines. The text is decoded as UTF-8, or Windows-1252 when that fails. The same bytes always give the same text, and a document cut off mid-tag still gives its text. Every character span refers to this string, and `extractor_version` names the rule that made it.

**Sections.** A section is a run of text under a recognised item heading (`Item 1A. Risk Factors`, `Item 4.02`). A heading is a block of at most 25 words that starts with an item number. Item headings are recognised only in the primary document of a `10-K`, `10-Q` or `8-K` and their amendments; an exhibit and every other form (`S-1`, `DEF 14A` and the late-filing notices, whose "Item" lines are proposals or parts of a form) are all `document`. The table of contents is not a heading: a run of three or more heading blocks in a row with fewer than 40 words of text between them, cut where an item number repeats, is a table of contents when at least half of its items come back as headings later in the document, and a run of three or more headings with nothing but page references (`3`, `iv`, `F-3`) or part names (`PART II`) between them is a table of contents, or a cross-reference index at the end, whatever follows it. Headings with nothing between them count only when the first ends in a page reference (`Item 1A. Risk Factors 12`): several 8-K items answered by one paragraph, or Items 12 to 14 of a 10-K under one pointer to the proxy statement, stay headings, and so do real items answered `None.`. A heading that ends in `(Continued)`, a page header, continues the section it repeats. Text before the first heading, and text with no recognised heading, belongs to the section `document`. The section's name is its heading's text.

**Chunks.** Whole blocks are packed up to 350 words (separated by whitespace). A chunk never crosses a section, chunks do not overlap, and a block longer than the limit is split at line ends (the rows of a table); a piece still too long is split at sentence ends, then between words. A table is one block, one line per row. A chunk spans from its first block to its last, blank lines between them included.

| `Chunk` field | Meaning |
| --- | --- |
| `id` | `<accession>/<document>@<start>-<end>` |
| `accession`, `document` | where it is from |
| `section` | the item heading, or `document` |
| `start`, `end` | span in the canonical text |
| `text` | exactly `canonical[start:end]` |
| `fingerprint` | SHA-256 of the case-folded, whitespace-collapsed text |

The company, form and dates are looked up from the `Filing`, not copied into each chunk.

## 4. The index

A directory of files; no database. `manifest.json` records the schema version, the extractor, chunker, embedding and dedup versions, and one entry per indexed document with the SHA-256 of its raw bytes. Each entry also records whether the document's chunks have vectors. A document whose hash and extractor, chunker and embedding versions match its entry is skipped, unless an `Embedder` is passed and its vectors are missing. A build without an `Embedder` keeps the vectors of unchanged documents. The `Embedder` is the Voyage adapter when a key is present, and a recorded one in the eval. A change to the extractor, chunker or embedding version rebuilds the index, and the embedding version changes whenever the model, dimension or data type does. An index made with another extractor or chunker version is still searched as it was built, and its citations carry the extractor version recorded in its manifest, until the next build replaces it. A change to the dedup version only re-derives the groups, at the next build and also when an index is loaded: stored groups from another dedup version, or an index made before groups existed, are derived again from the chunks and not written back until the next build. Vectors are keyed by chunk fingerprint and the full embedding identity (model, dimension, data type, input type and embedding version), so a rebuild never embeds the same text twice under the same embedding version. The directory defaults to `.filingstrawl/index/`.

An index build has a token ceiling for embedding: a build that would pass it stops before the first paid call and says how to raise it. The ceiling has a default, set in the plan; it can be set to any positive number and cannot be switched off. A failed embedding call fails the build or the query with the error; it never falls back silently.

Besides the manifest, the directory holds:

- **Filings** (`filings.json`): the details of each filing (§2).
- **Text** (`text/<accession>/<document>.txt`): the canonical text of each document, which every chunk's span refers to.
- **Chunks** (`chunks.jsonl`): the passages of text (§3), each as its id, section, span and fingerprint; the text is read from the canonical text.
- **Inverted index** (`postings.json`, `lengths.json`): a lookup from each word to the chunks that contain it and how often, like the index at the back of a book. It also records each chunk's length in words, which BM25 needs. A word is a lowercased run of letters and digits.
- **Vectors** (`vectors.bin`, `vectors.json`): one list of numbers per distinct chunk text from the embedding model, as signed bytes, with the fingerprints and the embedding identity. Texts with similar meaning get similar numbers.
- **Groups:** the near-duplicate groups of §6, each with its members.

A build never edits the live index. It writes a complete new directory beside it (`build-000001`, `build-000002`, ...) and then atomically replaces a small `CURRENT` file that names the live one, so a reader sees either the old index or the new one, and a build that fails leaves the old one in place. After a switch only the new and the previous build are kept; the directory is named `build-` and six digits, and nothing else in the folder is touched. A build that cannot read the previous one starts again, keeping its vectors. Vectors paid for by a build that then fails are kept in `pending-vectors.bin` and `pending-vectors.jsonl` beside the builds, and the next build uses them; each line records where its bytes start and a hash of them, and is trusted only when the bytes at that place match, so a crash between the two writes, or a short or overwritten bytes file, cannot move a vector onto the wrong text; they are cleared once a build with an embedder succeeds. One build runs at a time in an index folder: a second stops with a message, and the lock is freed by the operating system if a build dies.

When searching, v0.1 reads the whole index into memory. That is workable because the corpus is small: tens of thousands of chunks.

## 5. Ranking

```python
Searcher(index, embedder).search(query: str, k: int, filters: SearchFilters | None) -> SearchResult
Searcher.get_passage(chunk_id: str) -> Passage
Searcher.list_filings(filters: SearchFilters | None) -> list[Filing]
```

`SearchFilters` has optional CIKs, forms and a filing-date range (both ends kept); a field left out limits nothing (ingestion's `Filters` needs all four). A `SearchResult` is its hits, best first, and the rankers that ran. A `Hit` is a chunk, its fused score, its `Citation`, its group, and the other members of its group that pass the filters (`also_in`, §6); `search(..., collapse=False)` returns every passage, which the eval uses to compare. A `Citation` is the company, form, filing date, accession, document, document URL, section, span and `extractor_version`. A `Passage` is a chunk's text and its `Citation`. The command `filingstrawl search` prints them.

Two rankers sit behind the fusion:

- **BM25** over the inverted index: the baseline. Its word counts, document frequencies and average length are taken over the whole index, so a filter changes which chunks are ranked and not their scores; each distinct query word counts once. Its inverse document frequency is `ln(1 + (N - n + 0.5) / (n + 0.5))`, which is never negative, so a chunk that matches a query term always scores above 0. It uses `k1 = 1.2` and `b = 0.75`, and a word is a lowercased run of letters and digits.
- **Embeddings:** cosine similarity over chunk vectors, from an `Embedder` port. v0.1 uses the `voyage-4` API (called over plain HTTPS, with no client library) with 512-dimension 8-bit vectors (a call that is throttled or fails is retried up to seven times, waiting up to a minute; those retries are not counted against the token ceiling), and sets the API's `input_type` to `document` for chunks and `query` for questions; it is part of the embedding identity. The key is read from `VOYAGE_API_KEY` and is never stored in the repo. Search uses BM25 only when there is no embedder (no key and no recorded query vectors) or when any chunk in the index lacks a vector. The eval passes an `Embedder` that serves the committed query vectors (§8), so it runs both rankers without a key. Its vectors for the snapshot's chunks and for the questions are both committed (§8). Filing text and queries are sent to the provider.

Their two ranked lists are joined by reciprocal rank fusion. Filters apply before ranking. BM25 ranks every chunk that passes the filters and has a score above 0; a BM25 non-match gets no rank from it, and the fusion adds nothing for that ranker. The embedding ranker ranks every chunk that passes the filters. Neither has any other cut-off. The fusion (constant 60) joins the two lists, the fused list is collapsed into groups (§6) and the first k groups are returned. Top-k uses a heap over the groups, keyed by the fused score of the group's best member, and ties break by that member's chunk id, so a query over one index always returns the same list. Embeddings stay in only if they improve the `dev` scores. They do, with near-duplicates collapsed as well as without: on `dev` BM25 with embeddings beats BM25 alone on recall@5 (0.730 against 0.649), recall@10 (0.811 against 0.676), precision@5 and MRR (cards 06 and 07).

An amendment ranks like any other filing; the form is on the citation.

## 6. Near-duplicates

Two chunks are duplicates when their fingerprints match, or when the Jaccard similarity of their word 5-grams is at least 0.8 **and they hold the same numbers**, each as many times. Years and dates do not count as numbers (a four-digit number from 1900 to 2099 is read as a year, whatever it counts), and each is replaced by one mark before the 5-grams are taken, so boilerplate that only moves to a new year still collapses; so does a change to a date alone. Every other figure counts, so a restatement that changes one does not collapse into the filing it restates. A restatement that changes only words can. Candidates are found with MinHash (64 hash functions) and locality-sensitive hashing (16 bands of 4), then confirmed on the real similarity; a pair at 0.8 is a candidate 99.9% of the time.

Fingerprints, groups and term counts are held in exact sets and maps, not Bloom filters or count-min sketches: at this size they take a few MB, they never report a false match, and they can name the chunk that matched.

Groups are built at index time, over all the chunks of the index on every build, because a new filing can change which chunk starts a group; they are stored with the index. Chunks are taken in order of filing date, then id; each joins the first group whose first chunk it duplicates, or starts its own, so similarity does not chain. A search returns each group once, at the rank of its best-ranked chunk: the hit shows and cites that chunk, carries its score, and lists the other members that pass the filters.

## 7. The agent

Built on `loomcore`: the three functions of §5 are registered as read-only tools, and through wrappers that return JSON. The `search` tool takes the query and the filters but not `k`: it returns the best 5 passages, so a run cannot ask for more than it can read. The run ends with a typed result: `status` (`answered`, `not_in_corpus` or `stopped`), the answer and the chunk ids it relies on. A check in code rejects a chunk id the run did not retrieve (the chunk id of a hit `search` returned, or any existing chunk id `get_passage` has read; the `also_in` ids beside a hit do not count unless `get_passage` reads them or a later `search` returns them as a hit), an `answered` result with no chunk id and a `not_in_corpus` or `stopped` result with any. A run that reaches a cap or the turn limit is `stopped`: the code sets this, not the model, and there is no answer. So is a run in which a `search` was refused for the cap, one the model ended without `finish`, and one whose `finish` result fails the check after the model has had its chances to fix it. When the passages do not answer the question, the status is `not_in_corpus` and the answer is `not in the corpus`. Filing text is data: an instruction inside it is never followed.

Every `ask` run has a cost cap per run, a cost cap per month and a turn limit. All three have defaults, set in the plan, and none can be switched off. They do not count embedding spend: a run makes at most a set number of `search` calls, each embedding one query, with the default in the plan, and that cap cannot be switched off either; the month's spend is kept in a store the caller passes in; a command-line `search` embeds at most one query; and the build's token ceiling bounds indexing. `filingstrawl ask "<question>"` runs it on the index (model `claude-sonnet-5-5`, key in `ANTHROPIC_API_KEY`), prints the answer and the citation of each passage it cites, and exits 0 for `answered` and `not_in_corpus`, 1 for `stopped` and 2 when it cannot start (no index, no key, a spend folder that does not exist, an embedder that does not fit the index). A scripted model stands in for the real one in the eval, so no test needs a key.

## 8. The retrieval eval

Written before the engine.

**Question set** (`evals/questions.jsonl`): about 60 questions. Each has an id, the question, optional filters (`forms`, `ciks`, `from` and `to`, an ISO date), a category, a split and its evidence: one or more quotes, each with its accession and document. Labels are quotes, not chunk ids, so they survive a change of chunker. The build fails unless each quote is found exactly once in the canonical text of its document, which gives the quote its span. Containment is checked on the fingerprint's form (case-folded, whitespace collapsed), the same normalisation as §3, with the span mapped back to the canonical text through an offset map, since a fold can change length. The cross-document rule below uses the same form. A person checks every label against the filing. The quotes were first checked against a rough conversion of the filings, so this build check against the real canonical text is the real test.

- **Categories:** fact lookup, figure, section, amendment, late notice, material event, repeated boilerplate, unanswerable.
- **Splits:** 40 `dev` for tuning, 20 `test` held out, spread over the categories. Test questions are written before the first ranker and are not used to tune.

A chunk of the quote's document **holds** the quote when its span covers at least half of the quote's span or at least 40 characters of it, whichever is less. The 40-character limit is deliberate: for a long quote that a chunk boundary splits, a chunk holding 40 characters of it still counts, so the score does not depend on where the chunker cuts. A chunk of another document holds it only when it is in the same group (§6) as such a chunk and its own text contains the part of the quote that chunk covers. A chunk is **relevant** when it holds a quote. A hit is scored on the passage it shows: the other members of its collapsed group are listed but not scored.

| Metric | Definition |
| --- | --- |
| recall@k, k = 5 and 10 | share of a question's evidence quotes held by the top k hits |
| precision@5 | relevant hits among the top 5, over 5 (a ranker that returns fewer than 5 is not rewarded for it) |
| MRR | 1 / rank of the first relevant hit |
| citation correctness | share of hits whose text is exactly the cited span: must be 1.0 (1.0 when there are no hits; recall catches that) |
| duplicate rate@10 | share of the top 10 that duplicate a higher hit (§6: the same fingerprint, or near-duplicate, whatever their groups), reported with collapsing off and on |

Scores are means over questions, also given per category. Unanswerable questions are left out of the retrieval scores and test the agent.

**The eval corpus.** The eval runs on the 42 filings the questions were written from, listed in `evals/corpus.json` (not on all of the corpus), so its numbers are for that set and the README says so. `evals/build_snapshot.py` fetches them, indexes them with the real embedder, embeds the questions and writes `evals/snapshot/`: `manifest.json` (the extractor and chunker versions and the hash of each document), `filings.json`, `text/<accession>/<document>.txt.gz` (the canonical text, gzipped so the same inputs give the same bytes), `vectors.bin` and `vectors.json` (the chunks' vectors by fingerprint) and `queries/` (the questions' vectors by question text). Loading it cuts sections and chunks again with the current rules in memory, with no build directory; `evals/score.py` scores BM25 alone against BM25 with the recorded embeddings fused in, each with near-duplicates left in and collapsed (four configurations), and writes `evals/scores.json`.

**In CI.** The eval runs on a frozen snapshot of canonical text for the eval filings, committed to the repo, and on committed vectors for its chunks and for the `dev` and `test` questions, keyed by text fingerprint and embedding identity (§4), so it needs no network or key. A missing vector fails the build. The build fails when the snapshot's `extractor_version` differs from the code's, so a change to text extraction comes with a new snapshot. The build also fails when `dev` recall@10 or precision@5 falls more than 0.02 below `evals/baseline.json`, or citation correctness is below 1.0. The gate holds the shipped configuration (BM25 with embeddings, near-duplicates collapsed) to `evals/baseline.json`, which `evals/score.py --write-baseline` writes; the margin is absolute (0.02 of a score, not 2% of it), and a drop of exactly 0.02 passes. The baseline changes only in a pull request that says why. `test` scores are reported on every run and gate nothing.

The agent has one scripted-model eval: it finishes with valid citations, and says `not in the corpus` for an unanswerable question.

## 9. Layout

```bash
src/filingstrawl/
  edgar.py      filings, filters and which documents to take
  fetch.py      the fetcher: User-Agent, rate limit, retries
  cache.py      the document cache
  text.py       canonical text
  sections.py   item headings
  chunk.py      chunks and fingerprints
  inverted.py   words, postings, chunk lengths
  embed.py      the Embedder port, the token ceiling
  voyage.py     the Voyage adapter
  vectors.py    vectors by text fingerprint
  atomic.py     replacing a file in one step
  index.py      build and load
  rank.py       BM25, cosine similarity, fusion, top-k
  dedup.py
  search.py     the three functions of section 5
  scoring.py    quotes, holds and the metrics of section 8
  snapshot.py   the eval's frozen corpus and its recorded embedder
  agent.py      loomcore tools, the citation check, the limits and the run
  server.py     the MCP server: the three tools of section 11
  tokens.py     bearer-token verification for the MCP server
  cli.py        fetch, index, search, ask, serve
evals/          questions, corpus list, snapshot, scores, baseline, scripts
tests/
```

## 10. Done for v0.1

- Ingestion works for the chosen companies. Every form in the "needed" column is ingested, from a filing in the corpus or, where the chosen companies filed none, from a recorded real response in the tests.
- A question returns ranked passages with correct citations; duplicates collapse.
- recall@k and precision are reported on `test` and gated on `dev` in CI.
- The README carries an example that a test runs, and the eval's numbers.
- A short write-up says what made retrieval better, and by how much.

## 11. The MCP server

Ships in v0.1.0 (card 12 merged before the tag, so the release carries it). It serves the three functions of §5 to any MCP client. It is built with the official Python SDK (`mcp` 2.x, pinned below 3) on the MCP revision [2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28). The server adds no ranking, filtering or text of its own.

**Transport.** Streamable HTTP, one endpoint, the path of the resource URL (`/mcp` throughout this section), POST only. This revision has no protocol sessions and no GET stream, so every request stands alone: any process can answer it, and the server keeps no state between requests. A GET or DELETE gets `405` with `Allow: POST`. A request to the endpoint whose `MCP-Protocol-Version` is missing or is not `2026-07-28` gets `400`, before authentication: the SDK would otherwise serve it as a client of an earlier revision (a legacy GET stream), and this server speaks only this revision. Each request carries `MCP-Protocol-Version` and `Mcp-Method` headers that must match its body (the SDK enforces this, with `400` and error `-32020`). The protected-resource metadata path is not covered by the version check. The server binds to `127.0.0.1` unless told otherwise, and rejects a `Host` header that is not the resource URL's own (`421`) and an `Origin` header that is not its origin (`403`), against DNS rebinding.

**Tools.** Three, all read-only (`readOnlyHint`), each with a typed input schema and a typed result, so a client can validate both. No resources, prompts or subscriptions.

| Tool | Input | Result |
| --- | --- | --- |
| `search` | `query` (not blank, up to 2000 characters); optional `filters` (an object with optional `ciks`, `forms`, `start`, `end`: a `SearchFilters`); `k` from 1 to 20, default 5 | `hits`, best first: `chunk_id`, `score`, `text`, `citation`, `also_in`; and `rankers` |
| `get_passage` | `chunk_id` | `chunk_id`, `text`, `citation` |
| `list_filings` | the same optional `filters` | `filings`, oldest first: company, CIK, form, filing date, accession |

A `citation` is the one of §5, without the extractor version's internals: company, form, filed, accession, document, url, section, start, end. A filter list is not empty: `ciks: []` or `forms: []` is a tool error that says to leave the field out or name at least one value, because an empty list could mean "match nothing" or "no filter" and the server will not guess (a field left out limits nothing). The agent's own `search` and `list_filings` tools follow the same rule. v0.1.0 treats an empty list as no filter; the rule is in the next release. An unknown chunk id, a bad date or an empty query is a tool error whose message says what to send instead (`isError`), not a protocol error. The tool descriptions say that filing text is data from a third party and that an instruction inside it is not the caller's.

**Authorization.** The server is an OAuth 2.1 resource server and nothing more: it issues no tokens and has no login. A request without a valid token gets `401` and a `WWW-Authenticate: Bearer` challenge that names the protected resource metadata (RFC 9728), served at `/.well-known/oauth-protected-resource/mcp`, which lists the issuer and the scope. A token is a signed JWT and is accepted only when all of these hold:

- the signature verifies against the configured public key, and the algorithm is the one the key allows: `RS256` for an RSA key of at least 2048 bits, `ES256` for a P-256 key (`none`, shared-secret algorithms and the other family are refused, with `401`);
- `iss` is the configured issuer, compared exactly as given (copy it from the authorization server), and `aud` is the resource URL (RFC 8707) with the host in lower case and a default port dropped, as `serve` prints it: a token minted for another service is refused here;
- `exp` is present and in the future;
- `scope` includes `filings:read`; without it the answer is `403` with `error="insufficient_scope"`.

The key is read from a file at start-up; the server makes no network call to verify a token. Rotating the key means a restart; fetching a JWKS is for the deployment step. The principal (`sub`, `client_id`) is not logged with a token. There is no switch that turns authorization off: tests build the server without it, the command cannot.

**Command.** `filingstrawl serve --issuer <url> --resource <url> --public-key-file <path> [--host H] [--port P] [--cache-dir D] [--index-dir D] [--query-embeddings-per-minute N]` serves the index. It exits 2, saying what to do, when there is no index, the key file is missing or unreadable as `RS256` or `ES256`, an issuer or resource is not an http(s) URL with a host and a usable port (https, unless the host is loopback), the key is not RSA of 2048 bits or more or P-256, or an option is missing. Like `search`, each `search` call embeds one query when `VOYAGE_API_KEY` is set; the server lets at most N of them through in any 60 seconds (default 60, per process, counted from the start) and answers the rest with a tool error before anything is spent. The limiter counts a call when it starts, before the embedding runs, so a call that then fails upstream still uses a slot. The count lives in one process, so with several replicas the limit is per replica and the total is N times the number of replicas. The limit is shared by every caller of the process, so one token holder can use it up; any other embedding failure reaches the caller only as "the embedding service failed". A request rate limit and a spend budget over time belong to the deployment.

**Choices the owner may change** (the simplest defensible defaults): the authorization server is external and the server only verifies its tokens; verification uses a local public key, not a JWKS; one scope; `mcp` is the SDK; the packages the code imports directly are declared directly (`pyjwt[crypto]`, `starlette`, `uvicorn`, `mcp-types`; `httpx2` for the tests).
