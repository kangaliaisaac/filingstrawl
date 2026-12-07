# filingstrawl

A Python retrieval engine over public SEC filings: fetch, chunk, index, rank, collapse near-duplicates, measure. Read `intent.md` (what and why) and `spec.md` (the contract) first, then `plan.md` and `feature_list.json` for what to build next.

## Commands

```
uv sync                          # create .venv from the lock file
uv run --no-sync ruff check .    # lint
uv run --no-sync ruff format --check .
uv run --no-sync mypy src tests  # strict
uv run --no-sync pytest
./init.sh                        # sync, run all gates, print the next unfinished feature
```

Needs `uv`, `gitleaks`, `jq` and `pre-commit` on the PATH; run `pre-commit install` once.

## Rules

- Python 3.15, `src/` layout, full type hints, mypy strict. Interfaces are `Protocol`s; data is frozen dataclasses or pydantic models at the boundaries.
- Functional core, imperative shell. Chunking, ranking, deduplication and scoring are pure functions. Code that needs the network, the disk, the clock or a model key takes it as an argument, so tests run offline with recorded responses.
- No premature abstraction: write it concretely, abstract on the third repetition. Standard library first; a dependency needs a reason in the PR.
- Size limits (the linter enforces most): about 30 statements per function, at most 5 arguments, complexity at most 8, at most 4 returns, line length 88. One responsibility per module.
- Errors are values in the core, exceptions at the edge. Raise specific exceptions that say what to do; never a bare `except`.
- Comments say why, not what. Docstrings on public API only.
- Every behaviour has a test, written with the code. The retrieval eval runs in CI like a test.
- The spec is the contract. If the code needs to differ, change the spec in the same PR and say why.
- Build one feature at a time, each ending with the gates green; a card is one PR and ends mergeable. Take the next unfinished entry in `feature_list.json`; flip its `passes` to true only when its acceptance test is green.
- Public data only. Never commit secrets, API keys, tokens, personal data or licensed data. Commits use the GitHub noreply address.
- The SEC fetcher sends a `User-Agent` read from `FILINGSTRAWL_USER_AGENT` and refuses to start without it. Keep requests to at most 5 a second.
- Branches are named `ikangalia/card-<number>/<topic>`. The owner reviews and merges every PR.
