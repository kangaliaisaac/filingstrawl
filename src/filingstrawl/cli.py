"""The command line: `filingstrawl fetch`."""

import argparse
import os
import sys
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import TextIO

from filingstrawl.cache import DiskCache, UnsafeNameError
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


def run(
    argv: Sequence[str],
    environ: Mapping[str, str],
    transport: Transport,
    clock: Clock,
    out: TextIO,
) -> int:
    """Run one command with its edges passed in; returns the exit status."""
    args = _parser().parse_args(argv)
    try:
        filters = Filters(
            frozenset(args.cik), frozenset(args.form), args.start, args.end
        )
        fetcher = Fetcher(user_agent_from_env(environ), transport, clock)
        cache = DiskCache(args.cache_dir)
        for cik in sorted(filters.ciks):
            for filing in list_filings(fetcher.get_json, cik, filters):
                documents = fetch_documents(fetcher, cache, filing)
                names = ", ".join(document.name for document in documents)
                out.write(f"{filing.accession} {filing.form} {filing.filed}: {names}\n")
    except (MissingUserAgentError, InvalidFiltersError) as error:
        sys.stderr.write(f"filingstrawl: {error}\n")
        return 2
    except (EdgarError, UnsafeNameError) as error:
        sys.stderr.write(f"filingstrawl: {error}\n")
        return 1
    return 0


def main() -> None:
    sys.exit(run(sys.argv[1:], os.environ, urllib_transport, SystemClock(), sys.stdout))
