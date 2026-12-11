"""The command line: `filingstrawl fetch`, `index` and `search`."""

import argparse
import os
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import TextIO

from filingstrawl.cache import CorruptFilingLogError, DiskCache, UnsafeNameError
from filingstrawl.edgar import Filters, InvalidFiltersError, MalformedHistoryError
from filingstrawl.embed import (
    DEFAULT_MAX_TOKENS,
    Embedder,
    EmbeddingError,
    TokenCeilingError,
)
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
from filingstrawl.index import (
    BuildInProgressError,
    MissingDocumentError,
    build_index,
    load_index,
)
from filingstrawl.search import Searcher, SearchFilters
from filingstrawl.voyage import VoyageEmbedder, urllib_post


def _positive(text: str) -> int:
    number = int(text)
    if number < 1:
        msg = f"{text} is not a positive number"
        raise argparse.ArgumentTypeError(msg)
    return number


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="filingstrawl")
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="download filings from SEC EDGAR")
    fetch.add_argument("--cik", type=int, action="append", required=True)
    fetch.add_argument("--form", action="append", required=True)
    fetch.add_argument("--from", dest="start", type=date.fromisoformat, required=True)
    fetch.add_argument("--to", dest="end", type=date.fromisoformat, required=True)
    fetch.add_argument("--cache-dir", type=Path, default=Path(".filingstrawl"))
    index = commands.add_parser("index", help="build the index from fetched filings")
    index.add_argument("--cache-dir", type=Path, default=Path(".filingstrawl"))
    index.add_argument("--index-dir", type=Path, help="default: <cache-dir>/index")
    index.add_argument("--max-tokens", type=_positive, default=DEFAULT_MAX_TOKENS)
    search = commands.add_parser("search", help="find passages in the index")
    search.add_argument("question")
    search.add_argument("--k", type=_positive, default=5)
    search.add_argument("--cik", type=int, action="append")
    search.add_argument("--form", action="append")
    search.add_argument("--from", dest="start", type=date.fromisoformat)
    search.add_argument("--to", dest="end", type=date.fromisoformat)
    search.add_argument("--cache-dir", type=Path, default=Path(".filingstrawl"))
    search.add_argument("--index-dir", type=Path, help="default: <cache-dir>/index")
    return parser


def _report(message: str) -> None:
    sys.stderr.write(f"filingstrawl: {message}\n")


def _fetch_company(
    fetcher: Fetcher, cache: DiskCache, cik: int, filters: Filters, out: TextIO
) -> tuple[int, int]:
    """Fetch one company's filings; what fails is reported and skipped.

    Returns (companies skipped, filings skipped), so one odd filing or company never
    blocks the rest of a corpus run.
    """
    try:
        filings = list_filings(fetcher.get_json, cik, filters)
    except (EdgarError, MalformedHistoryError) as error:
        _report(f"skipped company {cik}: {error}")
        return 1, 0
    if not filings:
        _report(f"company {cik}: no filings match those forms and dates")
    skipped = 0
    for filing in filings:
        try:
            documents = fetch_documents(fetcher, cache, filing)
        except (EdgarError, UnsafeNameError) as error:
            _report(f"skipped {filing.accession} {filing.form}: {error}")
            skipped += 1
            continue
        names = ", ".join(document.name for document in documents)
        cache.log.record(filing, [document.name for document in documents])
        out.write(f"{filing.accession} {filing.form} {filing.filed}: {names}\n")
    return 0, skipped


def _fetch(
    args: argparse.Namespace,
    environ: Mapping[str, str],
    transport: Transport,
    clock: Clock,
    out: TextIO,
) -> int:
    try:
        filters = Filters(
            frozenset(args.cik), frozenset(args.form), args.start, args.end
        )
        fetcher = Fetcher(user_agent_from_env(environ), transport, clock)
    except (MissingUserAgentError, InvalidFiltersError) as error:
        _report(str(error))
        return 2
    cache = DiskCache(args.cache_dir)
    results = [
        _fetch_company(fetcher, cache, cik, filters, out)
        for cik in sorted(filters.ciks)
    ]
    companies, filings = (sum(counts) for counts in zip(*results, strict=True))
    if companies or filings:
        _report(
            f"skipped companies: {companies}, filings: {filings}. "
            "A re-run fetches only what is missing; "
            "a document name that is not plain is refused every time."
        )
    return 1 if companies or filings else 0


def embedder_from_env(environ: Mapping[str, str]) -> Embedder | None:
    """Voyage when a key is set; without one there is no embedder and no vectors."""
    key = environ.get("VOYAGE_API_KEY", "").strip()
    return VoyageEmbedder(key, urllib_post, time.sleep) if key else None


def _index(args: argparse.Namespace, environ: Mapping[str, str], out: TextIO) -> int:
    cache = DiskCache(args.cache_dir)
    root = args.index_dir or args.cache_dir / "index"
    records = cache.log.records()
    if not records:
        listed = args.cache_dir / "filings.json"
        _report(f"no fetched filings are recorded in {listed}; run fetch first")
        return 1
    embedder = embedder_from_env(environ)
    try:
        report = build_index(root, records, cache, embedder, args.max_tokens)
    except (
        TokenCeilingError,
        EmbeddingError,
        MissingDocumentError,
        BuildInProgressError,
    ) as error:
        _report(str(error))
        return 1
    documents = report.index.manifest.documents
    with_vectors = sum(d.has_vectors for d in documents)
    out.write(
        f"indexed {len(documents)} documents ({report.reused} reused), "
        f"{len(report.index.chunks)} chunks, vectors for {with_vectors} documents\n"
    )
    if embedder is None and not with_vectors:
        out.write(
            "no vectors: VOYAGE_API_KEY is not set, so search uses keywords only\n"
        )
    return 0


def _search(args: argparse.Namespace, environ: Mapping[str, str], out: TextIO) -> int:
    root = args.index_dir or args.cache_dir / "index"
    index = load_index(root)
    if index is None:
        _report(f"no index in {root}; run `filingstrawl index` first")
        return 1
    filters = SearchFilters(
        ciks=frozenset(args.cik) if args.cik else None,
        forms=frozenset(args.form) if args.form else None,
        start=args.start,
        end=args.end,
    )
    try:
        result = Searcher(index, embedder_from_env(environ)).search(
            args.question, args.k, filters
        )
    except EmbeddingError as error:
        _report(str(error))
        return 1
    for rank, hit in enumerate(result.hits, start=1):
        c = hit.citation
        headline = f"{c.company}, {c.form} filed {c.filed}, {c.section}"
        out.write(f"{rank}. [{hit.score:.4f}] {headline}\n")
        out.write(f"   {c.accession} {c.document}, characters {c.start} to {c.end}\n")
        out.write(f"   {c.url}\n   {' '.join(hit.chunk.text.split())[:300]}\n")
        if hit.also_in:
            out.write(f"   also in: {', '.join(hit.also_in)}\n")
    out.write(f"rankers: {', '.join(result.rankers)}\n")
    return 0


def run(
    argv: Sequence[str],
    environ: Mapping[str, str],
    transport: Transport,
    clock: Clock,
    out: TextIO,
) -> int:
    """Run one command with its edges passed in; returns the exit status.

    0 when everything asked for was done, 1 when something was skipped or failed,
    2 when the command could not start (no User-Agent, filters that select nothing).
    """
    args = _parser().parse_args(argv)
    try:
        if args.command == "index":
            return _index(args, environ, out)
        if args.command == "search":
            return _search(args, environ, out)
        return _fetch(args, environ, transport, clock, out)
    except (CorruptFilingLogError, OSError) as error:
        _report(str(error))
        return 1


def main() -> None:
    sys.exit(run(sys.argv[1:], os.environ, urllib_transport, SystemClock(), sys.stdout))
