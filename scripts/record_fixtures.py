"""Record the real EDGAR responses that the tests replay.

Run once from the repo root, with FILINGSTRAWL_USER_AGENT set to your name and a
contact address:  uv run python scripts/record_fixtures.py
If no company in the corpus filed a 10-K with an EX-13, add the argument `ex13` to
record one from another company (spec section 10 allows a recorded real response).

It writes tests/fixtures/: a trimmed submissions response and one older-history file,
the corpus listing for the spec's 11 companies, and filing index pages. The recordings
hold only public EDGAR data; the User-Agent is sent to the SEC and stored nowhere.
"""

import json
import os
import sys
from datetime import date
from pathlib import Path

from filingstrawl.edgar import (
    NEEDED_FORMS,
    Filing,
    Filters,
    document_url,
    index_name,
    parse_index,
    submissions_url,
)
from filingstrawl.fetch import (
    Fetcher,
    SystemClock,
    list_filings,
    urllib_transport,
    user_agent_from_env,
)

CIKS = [
    93410,
    1627223,
    12927,
    794367,
    7084,
    78003,
    316709,
    1375365,
    1713445,
    753308,
    1045609,
]
CORPUS = Filters(frozenset(CIKS), NEEDED_FORMS, date(2024, 1, 1), date(2025, 12, 31))
# Companies that have attached the annual report to shareholders (EX-13) to a 10-K.
EX13_CANDIDATES = [
    80424,
    315189,
    40987,
    48465,
    200406,
    18230,
    55785,
    89800,
    32604,
    79879,
]
EX13_FILTERS = Filters(
    frozenset(), frozenset({"10-K"}), date(2010, 1, 1), date(2025, 12, 31)
)
OUT = Path("tests/fixtures")
KEPT_ROWS = 8


def trimmed(block: dict[str, list[str]]) -> dict[str, list[str]]:
    """The first rows of a history block whose form v0.1 takes, all keys kept."""
    keep = [i for i, form in enumerate(block["form"]) if form in NEEDED_FORMS]
    return {key: [values[i] for i in keep[:KEPT_ROWS]] for key, values in block.items()}


def record_history(fetcher: Fetcher) -> None:
    """A company with an older-history file: its trimmed response and one such file."""
    for cik in CIKS:
        history = fetcher.get_json(submissions_url(cik))
        older = history["filings"]["files"]
        if not older:
            continue
        recent = {**history["filings"], "recent": trimmed(history["filings"]["recent"])}
        recent["files"] = older[:1]
        first = fetcher.get_json("https://data.sec.gov/submissions/" + older[0]["name"])
        (OUT / "submissions.json").write_text(
            json.dumps(
                {"cik": history["cik"], "name": history["name"], "filings": recent},
                indent=1,
            )
        )
        (OUT / "submissions_older.json").write_text(
            json.dumps(trimmed(first), indent=1)
        )
        print("history recorded for", history["name"], older[0])
        return
    sys.exit("no company in the corpus has an older-history file")


def record_index_pages(fetcher: Fetcher, corpus: list[Filing]) -> None:
    """One 8-K index with an EX-99, a 10-K index with an EX-13, one without."""
    found: dict[str, str] = {}
    for filing in corpus:
        wanted = {"8-K": "EX-99", "10-K": "EX-13"}.get(filing.form)
        if wanted is None:
            continue
        page = fetcher.get(document_url(filing, index_name(filing)))
        has_exhibit = any(
            r.kind.startswith(wanted)
            for r in parse_index(page.decode("utf-8", "replace"))
        )
        role = f"{filing.form}-{wanted}" if has_exhibit else f"{filing.form}-plain"
        if role not in found:
            found[role] = filing.accession
            (OUT / f"index_{role}.htm").write_bytes(page)
    (OUT / "index_pages.json").write_text(json.dumps(found, indent=1))
    print("index pages recorded:", found)
    for role in ("8-K-EX-99", "10-K-EX-13", "10-K-plain"):
        if role not in found:
            print("MISSING", role, "- run the recorder again with the argument ex13")


def filing_row(f: Filing) -> dict[str, object]:
    return {
        "cik": f.cik,
        "company": f.company,
        "accession": f.accession,
        "form": f.form,
        "filed": f.filed.isoformat(),
        "report": f.report.isoformat() if f.report else "",
        "primary_document": f.primary_document,
    }


def record_ex13_fallback(fetcher: Fetcher) -> None:
    """The first 10-K of the candidate companies whose index page lists an EX-13."""
    for cik in EX13_CANDIDATES:
        filters = Filters(
            frozenset({cik}), EX13_FILTERS.forms, EX13_FILTERS.start, EX13_FILTERS.end
        )
        tenks = list_filings(fetcher.get_json, cik, filters)
        print(cik, len(tenks), "10-Ks to check")
        for filing in tenks:
            page = fetcher.get(document_url(filing, index_name(filing)))
            if any(
                r.kind.startswith("EX-13")
                for r in parse_index(page.decode("utf-8", "replace"))
            ):
                (OUT / "index_10-K-EX-13.htm").write_bytes(page)
                (OUT / "ex13_filing.json").write_text(
                    json.dumps(filing_row(filing), indent=1)
                )
                pages = json.loads((OUT / "index_pages.json").read_text())
                pages["10-K-EX-13"] = filing.accession
                (OUT / "index_pages.json").write_text(json.dumps(pages, indent=1))
                print("EX-13 recorded for", filing.company, filing.accession)
                return
    print("no EX-13 found among", EX13_CANDIDATES)


def main() -> None:
    fetcher = Fetcher(user_agent_from_env(os.environ), urllib_transport, SystemClock())
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["ex13"]:
        record_ex13_fallback(fetcher)
        return
    corpus = [f for cik in CIKS for f in list_filings(fetcher.get_json, cik, CORPUS)]
    corpus.sort(key=lambda f: (f.cik, f.filed, f.accession))
    (OUT / "corpus.json").write_text(
        json.dumps([filing_row(f) for f in corpus], indent=1)
    )
    print(len(corpus), "filings in the corpus")
    record_history(fetcher)
    record_index_pages(fetcher, corpus)


if __name__ == "__main__":
    main()
