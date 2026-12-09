"""Build the eval's frozen snapshot: run it once, and again only when the extractor,
the chunker or the list of eval filings changes.

It fetches the filings listed in evals/corpus.json from SEC EDGAR, indexes them with
the real Voyage embedder, embeds the questions of evals/questions.jsonl, and writes
evals/snapshot/ (about 6 MB). Run it from the repo root, in a normal terminal, with
both of these set (the key is sent to Voyage and stored nowhere):

    export FILINGSTRAWL_USER_AGENT="Your Name your@email.com"
    export VOYAGE_API_KEY="..."
    uv run python evals/build_snapshot.py

About 4 million tokens are embedded, inside Voyage's free allowance for voyage-4.
"""

import json
import os
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

from filingstrawl.cache import DiskCache, UnsafeNameError
from filingstrawl.edgar import Filing
from filingstrawl.fetch import (
    EdgarError,
    Fetcher,
    SystemClock,
    fetch_documents,
    urllib_transport,
    user_agent_from_env,
)
from filingstrawl.scoring import load_questions
from filingstrawl.snapshot import make_snapshot
from filingstrawl.voyage import VoyageEmbedder, urllib_post

HERE = Path(__file__).parent


def filings() -> list[Filing]:
    rows = json.loads((HERE / "corpus.json").read_text())
    return [
        Filing(
            cik=row["cik"],
            company=row["company"],
            accession=row["accession"],
            form=row["form"],
            filed=date.fromisoformat(row["filed"]),
            report=date.fromisoformat(row["report"]) if row["report"] else None,
            primary_document=row["primary_document"],
        )
        for row in rows
    ]


def main() -> None:
    fetcher = Fetcher(user_agent_from_env(os.environ), urllib_transport, SystemClock())
    voyage = VoyageEmbedder(
        os.environ.get("VOYAGE_API_KEY", ""), urllib_post, time.sleep
    )
    questions = [q.text for q in load_questions(HERE / "questions.jsonl")]
    with tempfile.TemporaryDirectory() as work:
        cache = DiskCache(Path(work))
        for number, filing in enumerate(filings(), start=1):
            try:
                documents = fetch_documents(fetcher, cache, filing)
            except (EdgarError, UnsafeNameError) as error:
                sys.exit(f"stopped: {error}\nthe snapshot needs every filing")
            cache.log.record(filing, [d.name for d in documents])
            print(f"{number:2} {filing.accession} {filing.form}: {len(documents)} docs")
        index = make_snapshot(
            HERE / "snapshot", cache.log.records(), cache, voyage, questions
        )
    print(
        f"snapshot written: {len(index.chunks)} chunks, "
        f"{len(index.vectors.vectors)} vectors, {len(questions)} questions"
    )


if __name__ == "__main__":
    main()
