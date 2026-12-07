# filingstrawl: plan

[intent.md](intent.md) says what `filingstrawl` is for; [spec.md](spec.md) is the contract. This plan breaks the work into mergeable steps, one per card, in dependency order. Each step is one session's work, ends with the gates green, and takes its features from [feature_list.json](feature_list.json): flip a feature's `passes` to `true` only when its acceptance test is green. The plan names the steps; it does not restate the spec.

Before any step: `./init.sh` syncs the environment, runs the gates and prints the next unfinished feature.

## How each step ends

1. The feature's tests are written with the code and pass, offline, with recorded responses or scripted fakes.
2. `ruff check`, `ruff format --check`, `mypy` (strict) and `pytest` are clean.
3. The spec is unchanged, or changed in the same PR with a reason.
4. One pull request from `ikangalia/card-<number>/<topic>`, reviewed once before the push; the owner reviews and merges.

## Steps

| Card | Step | Spec | Features | Mergeable when |
|---|---|---|---|---|
| 03 | Plan (this step) | n/a | none | `plan.md` and `feature_list.json` exist and the open spec findings are fixed |
| 04 | Ingestion from EDGAR | 2 | f01 to f05 | filings and documents for the corpus are fetched within the SEC's rules, cached on disk, and the corpus meets its requirements |
| 05 | Index | 3, 4 | f06 to f10 | a document becomes canonical text, sections and chunks; an index builds, is replaced atomically and skips unchanged documents |
| 06 | Rank | 5 | f11 to f14 | `search`, `get_passage` and `list_filings` work with BM25, embeddings and fusion, and the same query always returns the same list |
| 07 | Dedup | 6 | f15 to f17 | near-duplicate chunks collapse into groups at index time and search returns each group once |
| 08 | Retrieval eval in CI and the thin agent | 7, 8 | f18 to f22 | the eval scores `dev` and `test`, gates `dev` in CI with no network; the agent answers with valid citations or says `not in the corpus` |
| 09 | Review | all | f23 | the README example runs as a test and shows the eval's numbers; spec and code agree |
| 10 | Ship and write-up | 10 | f24 | `v0.1.0` is tagged and the write-up says what made retrieval better and by how much |

Card 11 (README visuals) and the Claude Agent SDK reference build are separate cards and follow the release.

## Order and why

Ingestion comes first because everything reads its documents. The index needs canonical text and chunks, so it comes second; it also fixes the chunk schema the rest relies on. Ranking needs the index. Dedup comes after ranking so its effect on the eval can be seen with collapsing off and on (spec section 8). The eval gate and the agent come after the engine, but the scorer and the questions already exist (card 02), so each earlier step can be checked by hand against `dev` before the CI gate is built. The agent is thin and last on purpose: the engine and its eval are the work.

## Choices to keep

- Raw documents are cached under `.filingstrawl/` in the working directory, which `.gitignore` excludes. The cache is passed in, so a test uses an in-memory one.
- The index is a directory of files; no database. The whole index is read into memory when searching.
- `loomcore` is a git dependency pinned to `v0.1.0` (no PyPI release). It is used only in the agent step, and the engine does not import it.
- The Voyage API sits behind the `Embedder` port; core code never imports it. Embeddings stay in only if they improve the `dev` scores. If they do not, the repo ships BM25 only and says so.
- Agent defaults, set when the agent is built (card 08), none switchable off: the cost cap per run and per month, the turn limit and the `search`-call cap per run.
- The `test` split is never used to tune. Its scores are reported on every run and gate nothing.
- No feature is added that the spec does not name. The forms and the ranking ideas marked "later" stay out of v0.1.
- Spec findings found during a step are fixed in that step's PR, with the reason.
