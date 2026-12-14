# filingstrawl: plan

[intent.md](intent.md) says what `filingstrawl` is for; [spec.md](spec.md) is the contract. This plan breaks the work into mergeable steps, one per card, in dependency order. Each step is one session's work, ends with the gates green, and takes its features from [feature_list.json](feature_list.json). Within a card, build one feature at a time; each ends with the gates green, and a feature's `passes` flips to `true` only when its acceptance test is green. The plan names the steps; it does not restate the spec.

Before any step: `./init.sh` syncs the environment, runs the gates and prints the next unfinished feature.

## How each step ends

1. Each feature's tests are written with the code and pass, offline, with recorded responses or scripted fakes.
2. `ruff check`, `ruff format --check`, `mypy` (strict) and `pytest` are clean.
3. The spec is unchanged, or changed in the same PR with a reason.
4. One pull request from `ikangalia/card-<number>/<topic>`, reviewed before the push until it has no high or medium findings; the owner reviews and merges.

## Steps

| Card | Step | Spec | Features | Mergeable when |
|---|---|---|---|---|
| 03 | Plan (this step) | n/a | none | `plan.md` and `feature_list.json` exist and the open spec findings are fixed |
| 04 | Ingestion from EDGAR | 1, 2 | f01 to f05 | filings and documents for the corpus are fetched within the SEC's rules, cached on disk, and the corpus meets its requirements |
| 05 | Index | 3, 4, 5 | f06 to f11 | a document becomes canonical text, sections and chunks; an index builds, is replaced atomically and skips unchanged documents |
| 06 | Rank | 4, 5, 8 | f12 to f17 | the eval scorer and its frozen snapshot exist first, so the `dev` scores run offline; `search`, `get_passage` and `list_filings` work with BM25, embeddings and fusion, and the same query always returns the same list |
| 07 | Dedup | 3, 5, 6 | f18 to f20 | near-duplicate chunks collapse into groups at index time and search returns each group once |
| 08 | Retrieval eval in CI and the thin agent | 7, 8 | f21 to f23 | the eval gates `dev` in CI against the committed baseline with no network and reports `test`; the agent answers with valid citations or says `not in the corpus` |
| 09 | Review | all | f24 | the README example runs as a test and shows the eval's numbers; spec and code agree |
| 10 | Ship and write-up | 10 | f25 | `v0.1.0` is tagged and the write-up says what made retrieval better and by how much |
| 12 | MCP server | 11 | f26 to f28 | an MCP client lists and calls `search`, `get_passage` and `list_filings` over Streamable HTTP; a request without a valid token is refused; `filingstrawl serve` starts only with auth configured |

Card 12 merged before card 10's tag, so `v0.1.0` carries the MCP server; it was built in the ship, secure and integrate phase (week 1).

Later cards follow the release.

## Order and why

Ingestion comes first because everything reads its documents. The index needs canonical text and chunks, so it comes second; it also fixes the chunk schema the rest relies on. Ranking needs the index. The eval scorer is the first feature of card 06, before any ranker, because the spec writes the test questions before the first ranker and the choice to keep embeddings depends on the `dev` scores. Dedup comes after ranking so its effect can be seen with collapsing off and on (spec section 8). The frozen snapshot and committed vectors are the second feature of card 06, so the `dev` scores that decide on embeddings run offline and can be repeated. Groups do not exist yet at that point, so card 07 re-records those scores with collapsing on and confirms the decision. The CI baseline gate and the agent come last, once the engine's numbers exist. The agent is thin and last on purpose: the engine and its eval are the work.

## The MCP server (card 12)

Order: the tools first (`server.py`, tested through the SDK's in-memory client with no auth, so the tool contract is proven alone); then token verification (`tokens.py`, tested with throw-away keys and over the ASGI app, so each refusal is a status code); then `serve`, which joins them with the host and origin checks and is tested end to end over the app with a real client. Each step ends with the gates green. The tools reuse `Searcher` and `SearchFilters` as they are; the wire models live in `server.py` and the agent's JSON stays where it is (two uses so far: not yet worth a shared module).

## Choices to keep

- Raw documents are cached under `.filingstrawl/`, which `.gitignore` excludes wherever it is created. The cache is passed in, so a test uses an in-memory one.
- The index is a directory of files; no database. The whole index is read into memory when searching. The index lives in `.filingstrawl/index/`. An index build stops at 15,000,000 embedding tokens unless the ceiling is set to another positive number; it cannot be switched off. The corpus is roughly 10 million real tokens (about 25,000 chunks of about 400 tokens), but the build counts them pessimistically (three characters a token, where Voyage's own rule of thumb is five), which puts a full build near 17 million, over the default. The first full build therefore stops and says so; run it with `--max-tokens 25000000` (Voyage's pricing page lists the first 200 million tokens of an account as free for `voyage-4`, then $0.06 per million, so the whole corpus costs next to nothing). Card 06 calibrates the estimate against a recorded response and decides whether embedding spend gets a dollar bound.
- `loomcore` is a git dependency pinned to `v0.1.0` (no PyPI release). It is used only in the agent step, and the engine does not import it.
- The Voyage API sits behind the `Embedder` port, introduced with the index in card 05 together with a fake for tests; core code never imports the API. Embeddings stay in only if they improve the `dev` scores. If they do not, the repo ships BM25 only and says so.
- Agent defaults (spec section 7), none switchable off: cost cap per run $0.50, cost cap per month $10, turn limit 12, at most 6 `search` calls per run. They change only in a PR that says why.
- The `test` split is never used to tune. Its scores are reported on every run and gate nothing.
- No feature is added that the spec does not name. The forms and the ranking ideas marked "later" stay out of v0.1.
- Spec findings found during a step are fixed in that step's PR, with the reason.
