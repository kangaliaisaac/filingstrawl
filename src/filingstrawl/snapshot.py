"""The eval's frozen corpus: canonical text and real vectors, committed to the repo.

CI runs the retrieval eval on this, so it needs no network and no key. The text is
stored (gzipped, with a fixed timestamp so it is reproducible), the vectors are kept
by text fingerprint and by question, and the sections and chunks are cut again with
the current rules when it is loaded; a chunk the vectors do not cover fails the load.
"""

import gzip
import hashlib
import json
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from filingstrawl import vectors
from filingstrawl.atomic import write_atomically
from filingstrawl.cache import (
    DocumentCache,
    FilingRecord,
    record_from_json,
    record_to_json,
)
from filingstrawl.chunk import CHUNKER_VERSION, Chunk, fingerprint
from filingstrawl.embed import (
    Embedder,
    EmbeddingError,
    EmbeddingIdentity,
    InputType,
)
from filingstrawl.index import Index, build_index, index_from_texts
from filingstrawl.scoring import Question, QuestionScore, Shown, evaluate
from filingstrawl.search import Searcher, SearchFilters
from filingstrawl.text import EXTRACTOR_VERSION
from filingstrawl.vectors import VectorStore

DEFAULT_K = 10  # the eval looks at the top ten hits (recall@10)
SCHEMA_VERSION = 1
QUERIES = "queries"


class SnapshotError(RuntimeError):
    """The snapshot cannot be used as it is; the message says how to make a new one."""


class RecordedEmbedder:
    """Serves the committed vectors: a question by text, a passage by fingerprint.

    It is the eval's embedder: no network, no key, and an error for anything that was
    not recorded.
    """

    def __init__(self, chunks: VectorStore, queries: VectorStore) -> None:
        self._chunks = chunks
        self._queries = queries

    def identity(self, input_type: InputType) -> EmbeddingIdentity:
        store = self._queries if input_type == "query" else self._chunks
        if store.identity is None:
            msg = f"the snapshot has no {input_type} vectors"
            raise EmbeddingError(msg)
        return store.identity

    def count_tokens(self, texts: Sequence[str]) -> int:
        return 0  # nothing is sent anywhere

    def embed(self, texts: Sequence[str], input_type: InputType) -> list[bytes]:
        store = self._queries if input_type == "query" else self._chunks
        found = []
        for text in texts:
            key = text if input_type == "query" else fingerprint(text)
            vector = store.vectors.get(key)
            if vector is None:
                msg = f"no recorded {input_type} vector for {text[:40]!r}"
                raise EmbeddingError(msg)
            found.append(vector)
        return found


@dataclass(frozen=True)
class Snapshot:
    index: Index
    embedder: RecordedEmbedder
    texts: Mapping[tuple[str, str], str]


def _text_path(directory: Path, accession: str, name: str) -> Path:
    return directory / "text" / accession / f"{name}.txt.gz"


def save_snapshot(
    directory: Path,
    records: Sequence[FilingRecord],
    texts: Mapping[tuple[str, str], str],
    chunk_vectors: VectorStore,
    query_vectors: VectorStore,
) -> None:
    """Write the snapshot; the same inputs always give the same bytes."""
    scratch = Path(tempfile.mkdtemp(dir=directory.parent, prefix=".snapshot-"))
    try:
        documents = []
        for (accession, name), text in sorted(texts.items()):
            data = text.encode()
            write_atomically(
                _text_path(scratch, accession, name), gzip.compress(data, 9, mtime=0)
            )
            documents.append(
                {
                    "accession": accession,
                    "name": name,
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "extractor_version": EXTRACTOR_VERSION,
            "chunker_version": CHUNKER_VERSION,
            "documents": documents,
        }
        (scratch / "manifest.json").write_text(json.dumps(manifest, indent=1))
        (scratch / "filings.json").write_text(
            json.dumps([record_to_json(r) for r in records], indent=1)
        )
        vectors.save(chunk_vectors, scratch)
        (scratch / QUERIES).mkdir()
        vectors.save(query_vectors, scratch / QUERIES)
        shutil.rmtree(directory, ignore_errors=True)
        scratch.rename(directory)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _read_texts(
    directory: Path, manifest: Mapping[str, object]
) -> dict[tuple[str, str], str]:
    texts = {}
    for item in manifest["documents"]:  # type: ignore[attr-defined]
        data = gzip.decompress(
            _text_path(directory, item["accession"], item["name"]).read_bytes()
        )
        if hashlib.sha256(data).hexdigest() != item["sha256"]:
            msg = f"{item['accession']} {item['name']} does not match its recorded hash"
            raise SnapshotError(msg)
        texts[(item["accession"], item["name"])] = data.decode()
    return texts


def load_snapshot(directory: Path) -> Snapshot:
    """The snapshot as an in-memory index and the embedder that serves its vectors.

    Fails when the text was made by another extractor version, when a document is not
    what was recorded, or when a chunk has no vector.
    """
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["schema_version"] != SCHEMA_VERSION:
        msg = f"snapshot schema {manifest['schema_version']} is not {SCHEMA_VERSION}"
        raise SnapshotError(msg)
    if manifest["extractor_version"] != EXTRACTOR_VERSION:
        made_by = manifest["extractor_version"]
        msg = (
            f"the snapshot's text was made by extractor {made_by}, the code is "
            f"{EXTRACTOR_VERSION}: make a new snapshot (evals/build_snapshot.py)"
        )
        raise SnapshotError(msg)
    texts = _read_texts(directory, manifest)
    records = [
        record_from_json(i)
        for i in json.loads((directory / "filings.json").read_text())
    ]
    chunk_vectors = vectors.load(directory)
    index = index_from_texts(directory, records, texts, chunk_vectors)
    missing = sum(c.fingerprint not in chunk_vectors.vectors for c in index.chunks)
    if missing:
        msg = (
            f"{missing} of {len(index.chunks)} chunks have no vector in the snapshot "
            "(the chunker or the sections changed): make a new snapshot"
        )
        raise SnapshotError(msg)
    queries = vectors.load(directory / QUERIES)
    return Snapshot(index, RecordedEmbedder(chunk_vectors, queries), texts)


def make_snapshot(
    directory: Path,
    records: Sequence[FilingRecord],
    cache: DocumentCache,
    embedder: Embedder,
    questions: Sequence[str],
) -> Index:
    """Index the fetched eval filings with the real embedder, embed the questions, and
    write the snapshot. Nothing is written if embedding fails or passes the default
    token ceiling."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        index = build_index(Path(work) / "index", records, cache, embedder).index
        answers = embedder.embed(list(questions), "query")
        if len(answers) != len(questions):
            msg = f"{len(answers)} vectors came back for {len(questions)} questions"
            raise EmbeddingError(msg)
        queries = VectorStore(
            embedder.identity("query"), dict(zip(questions, answers, strict=True))
        )
        save_snapshot(directory, records, index.texts, index.vectors, queries)
    return index


def evaluate_snapshot(
    snap: Snapshot,
    questions: Sequence[Question],
    *,
    embeddings: bool,
    collapse: bool = True,
) -> list[QuestionScore]:
    """Score the questions on the snapshot, with BM25 only or with embeddings fused in,
    and with near-duplicate passages collapsed or not.

    The embeddings run on the recorded vectors, so this needs no network and no key.
    """
    searcher = Searcher(snap.index, snap.embedder if embeddings else None)

    def search(question: Question) -> list[Shown]:
        filters = SearchFilters.from_json(question.filters)
        result = searcher.search(question.text, DEFAULT_K, filters, collapse=collapse)
        return [
            _shown(hit.chunk, hit.citation.start, hit.citation.end, hit.group)
            for hit in result.hits
        ]

    index = snap.index
    everything = [
        _shown(c, c.start, c.end, index.groups.group_of[p])
        for p, c in enumerate(index.chunks)
    ]
    return evaluate(questions, snap.texts, search, everything)


def _shown(chunk: Chunk, start: int, end: int, group: int) -> Shown:
    """A passage as the eval scores it: its text and the span a citation gives."""
    return Shown(
        chunk.accession,
        chunk.document,
        chunk.text,
        start,
        end,
        chunk.fingerprint,
        group,
    )
