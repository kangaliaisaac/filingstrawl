"""The command line: `filingstrawl fetch`."""

import argparse
import os
import sys
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import TextIO

from filingstrawl.cache import DiskCache, DocumentCache, UnsafeNameError
from filingstrawl.edgar import Filters, InvalidFiltersError
from filingstrawl.fetch import (
    Clock,
    EdgarError,
    Fetcher,
    MissingUserAgentError,
    SystemClock,
    Transport,
    fetch_documents,
    list_filings,
    urllib_transport,
    user_agent_from_env,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="filingstrawl")
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="download filings from SEC EDGAR")
    fetch.add_argument("--cik", type=int, action="append", required=True)
    fetch.add_argument("--form", action="append", required=True)
    fetch.add_argument("--from", dest="start", type=date.fromisoformat, required=True)
    fetch.add_argument("--to", dest="end", type=date.fromisoformat, required=True)
    fetch.add_argument("--cache-dir", type=Path, default=Path(".filingstrawl"))
    return parser


def _report(message: str) -> None:
    sys.stderr.write(f"filingstrawl: {message}\n")


def _fetch_company(
    fetcher: Fetcher, cache: DocumentCache, cik: int, filters: Filters, out: TextIO
) -> int:
    """Fetch one company's filings; a filing that fails is reported and skipped.

    Returns how many were skipped, so one odd filing never blocks the rest of a
    corpus run.
    """
    try:
        filings = list_filings(fetcher.get_json, cik, filters)
    except EdgarError as error:
        _report(f"skipped company {cik}: {error}")
        return 1
    skipped = 0
    for filing in filings:
        try:
            documents = fetch_documents(fetcher, cache, filing)
        except (EdgarError, UnsafeNameError) as error:
            _report(f"skipped {filing.accession} {filing.form}: {error}")
            skipped += 1
            continue
        names = ", ".join(document.name for document in documents)
        out.write(f"{filing.accession} {filing.form} {filing.filed}: {names}\n")
    return skipped


def run(
    argv: Sequence[str],
    environ: Mapping[str, str],
    transport: Transport,
    clock: Clock,
    out: TextIO,
) -> int:
    """Run one command with its edges passed in; returns the exit status.

    0 when everything asked for was fetched, 1 when something was skipped, 2 when
    the command could not start (no User-Agent, filters that select nothing).
    """
    args = _parser().parse_args(argv)
    try:
        filters = Filters(
            frozenset(args.cik), frozenset(args.form), args.start, args.end
        )
        fetcher = Fetcher(user_agent_from_env(environ), transport, clock)
    except (MissingUserAgentError, InvalidFiltersError) as error:
        _report(str(error))
        return 2
    cache = DiskCache(args.cache_dir)
    skipped = sum(
        _fetch_company(fetcher, cache, cik, filters, out)
        for cik in sorted(filters.ciks)
    )
    if skipped:
        _report(
            f"{skipped} skipped; run again to retry them (fetched documents are cached)"
        )
    return 1 if skipped else 0


def main() -> None:
    sys.exit(run(sys.argv[1:], os.environ, urllib_transport, SystemClock(), sys.stdout))
