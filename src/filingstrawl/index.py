"""Building and loading the index: a directory of files, switched in atomically.

`<root>/CURRENT` names the live build directory. A build writes a complete new
directory beside the live one and only then replaces `CURRENT`, so a reader sees the
old index or the new one, and a build that fails leaves the old one in place.
"""

import fcntl
import hashlib
import json
import re
import shutil
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from filingstrawl import vectors
from filingstrawl.atomic import write_atomically
from filingstrawl.cache import DocumentCache, FilingRecord
from filingstrawl.chunk import CHUNKER_VERSION, Chunk, chunk_document
from filingstrawl.dedup import DEDUP_VERSION, Groups, build_groups
from filingstrawl.edgar import Filing, filing_from_json, filing_to_json
from filingstrawl.embed import (
    DEFAULT_MAX_TOKENS,
    Embedder,
    EmbeddingIdentity,
)
from filingstrawl.inverted import InvertedIndex, build_inverted
from filingstrawl.sections import find_sections
from filingstrawl.text import EXTRACTOR_VERSION, extract_text
from filingstrawl.vectors import (
    EMPTY,
    PendingVectors,
    VectorStore,
    fill_missing,
    keep_only,
)

SCHEMA_VERSION = 1
CURRENT = "CURRENT"
LOCK = ".lock"
BUILD = re.compile(r"build-(\d{6})")  # a finished build directory
SCRATCH = re.compile(r"\.build-.*\.part")  # one that is being written, or was cut off


class BuildInProgressError(RuntimeError):
    """Another build is writing to this index folder; two at once would clash."""


class MissingDocumentError(RuntimeError):
    """A filing was recorded as fetched but one of its documents is not in the cache."""


@dataclass(frozen=True)
class ManifestDocument:
    accession: str
    name: str
    sha256: str
    chunks: int
    has_vectors: bool


@dataclass(frozen=True)
class Manifest:
    schema_version: int
    extractor_version: str
    chunker_version: str
    embedding: EmbeddingIdentity | None
    dedup_version: str | None  # card 07: groups of near-duplicates
    documents: tuple[ManifestDocument, ...]


@dataclass(frozen=True)
class Index:
    directory: Path
    manifest: Manifest
    filings: dict[str, Filing]  # by accession
    texts: dict[tuple[str, str], str]  # canonical text by (accession, document)
    chunks: list[Chunk]
    inverted: InvertedIndex
    vectors: VectorStore
    groups: Groups


@dataclass(frozen=True)
class BuildReport:
    index: Index
    reused: int  # documents taken from the previous build without extracting again
    embedded: int  # vectors that had to be computed


@dataclass(frozen=True)
class _Document:
    record: FilingRecord
    name: str
    sha256: str
    text: str
    chunks: list[Chunk]


@contextmanager
def _one_build_at_a_time(root: Path) -> Iterator[None]:
    """Lock the folder for a whole build; the OS frees the lock if the build dies."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / LOCK).open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            msg = f"another build is running in {root}; wait for it to finish"
            raise BuildInProgressError(msg) from error
        except OSError as error:
            msg = f"cannot lock {root} ({error}); use an index folder on a local disk"
            raise OSError(msg) from error
        yield


def _current(root: Path) -> Path | None:
    pointer = root / CURRENT
    return root / pointer.read_text().strip() if pointer.is_file() else None


def _manifest_to_json(manifest: Manifest) -> str:
    return json.dumps(asdict(manifest), indent=1)


def _manifest_from_json(text: str) -> Manifest:
    data = json.loads(text)
    embedding = data["embedding"]
    return Manifest(
        schema_version=data["schema_version"],
        extractor_version=data["extractor_version"],
        chunker_version=data["chunker_version"],
        embedding=EmbeddingIdentity(**embedding) if embedding else None,
        dedup_version=data["dedup_version"],
        documents=tuple(ManifestDocument(**d) for d in data["documents"]),
    )


def load_index(root: Path) -> Index | None:
    """The live index, or None when nothing has been built yet."""
    directory = _current(root)
    if directory is None:
        return None
    manifest = _manifest_from_json((directory / "manifest.json").read_text())
    filings = {
        item["accession"]: filing_from_json(item)
        for item in json.loads((directory / "filings.json").read_text())
    }
    texts = {
        (d.accession, d.name): (
            directory / "text" / d.accession / f"{d.name}.txt"
        ).read_text()
        for d in manifest.documents
    }
    chunks = []
    for line in (directory / "chunks.jsonl").read_text().splitlines():
        row = json.loads(line)
        text = texts[(row["accession"], row["document"])][row["start"] : row["end"]]
        chunks.append(Chunk(text=text, **row))
    postings = {
        term: dict(pairs)
        for term, pairs in json.loads((directory / "postings.json").read_text()).items()
    }
    lengths = json.loads((directory / "lengths.json").read_text())
    stored = directory / "groups.json"  # an index made before card 07 has none
    # groups made by other rules than this code's are derived again, not trusted
    current = stored.is_file() and manifest.dedup_version == DEDUP_VERSION
    groups = (
        Groups.from_json(stored.read_text())
        if current
        else build_groups(chunks, filings)
    )
    return Index(
        directory, manifest, filings, texts, chunks,
        InvertedIndex(postings, lengths), vectors.load(directory), groups,
    )  # fmt: skip


@dataclass(frozen=True)
class _Kept:
    """A document of the previous build, ready to be taken as it is."""

    sha256: str
    text: str
    chunks: list[Chunk]


def _kept(previous: Index | None) -> dict[tuple[str, str], _Kept]:
    """The previous build's documents, unless the rules that made them have changed."""
    if previous is None:
        return {}
    manifest = previous.manifest
    if (
        manifest.schema_version != SCHEMA_VERSION
        or manifest.extractor_version != EXTRACTOR_VERSION
        or manifest.chunker_version != CHUNKER_VERSION
    ):
        return {}
    chunks: dict[tuple[str, str], list[Chunk]] = {}
    for chunk in previous.chunks:
        chunks.setdefault((chunk.accession, chunk.document), []).append(chunk)
    return {
        (d.accession, d.name): _Kept(
            d.sha256,
            previous.texts[(d.accession, d.name)],
            chunks.get((d.accession, d.name), []),
        )
        for d in manifest.documents
    }


def _document(
    record: FilingRecord, name: str, data: bytes, kept: dict[tuple[str, str], _Kept]
) -> tuple[_Document, bool]:
    """One document, taken from the previous build when its bytes are unchanged."""
    filing = record.filing
    digest = hashlib.sha256(data).hexdigest()
    old = kept.get((filing.accession, name))
    if old and old.sha256 == digest:
        return _Document(record, name, digest, old.text, old.chunks), True
    return _extracted(record, name, extract_text(data, name), digest), False


def _extracted(record: FilingRecord, name: str, text: str, digest: str) -> _Document:
    """A document's sections and chunks, from its canonical text."""
    filing = record.filing
    primary = name == filing.primary_document
    sections = find_sections(text, filing.form, is_primary=primary)
    chunks = chunk_document(filing.accession, name, text, sections)
    return _Document(record, name, digest, text, chunks)


def _documents(
    records: Sequence[FilingRecord], cache: DocumentCache, previous: Index | None
) -> tuple[list[_Document], int]:
    """Every document of every filing, with how many came from the previous build."""
    kept = _kept(previous)
    taken = []
    for record in records:
        for name in record.documents:
            data = cache.get(record.filing.accession, name)
            if data is None:
                msg = f"{record.filing.accession} {name} is not in the document cache"
                raise MissingDocumentError(msg + "; fetch it again")
            taken.append(_document(record, name, data, kept))
    return [d for d, _ in taken], sum(reused for _, reused in taken)


def _previous(root: Path) -> tuple[Index | None, VectorStore]:
    """The live index and its vectors; whatever cannot be read counts as not there.

    The previous build is only a cache of work already done, so a build that cannot
    read it (an older layout, a cut-off file) starts again. Its vectors are read on
    their own, because those cost money to compute.
    """
    directory = _current(root)
    if directory is None or not directory.is_dir():
        return None, EMPTY
    try:
        store = vectors.load(directory)
    except FileNotFoundError, KeyError, ValueError, TypeError:
        store = EMPTY  # missing, cut off or in another layout; anything else is raised
    try:
        return load_index(root), store
    except FileNotFoundError, KeyError, ValueError, TypeError:
        return None, store


def _vectors_for(
    chunks: list[Chunk],
    start: VectorStore,
    embedder: Embedder | None,
    max_tokens: int,
    pending: PendingVectors,
) -> VectorStore:
    """The vectors for these chunks: filled in when there is an embedder, else kept."""
    if embedder:
        texts = {c.fingerprint: c.text for c in chunks}
        return fill_missing(start, texts, embedder, max_tokens, pending)
    return keep_only(start, {c.fingerprint for c in chunks})


def _assemble(
    directory: Path, documents: Sequence[_Document], store: VectorStore
) -> Index:
    """The index of these documents and vectors: what a build and a snapshot share."""
    chunks = [c for d in documents for c in d.chunks]
    manifest = Manifest(
        schema_version=SCHEMA_VERSION,
        extractor_version=EXTRACTOR_VERSION,
        chunker_version=CHUNKER_VERSION,
        embedding=store.identity,
        dedup_version=DEDUP_VERSION,
        documents=tuple(_listed(d, store) for d in documents),
    )
    filings = {d.record.filing.accession: d.record.filing for d in documents}
    return Index(
        directory,
        manifest,
        filings,
        {(d.record.filing.accession, d.name): d.text for d in documents},
        chunks,
        build_inverted([c.text for c in chunks]),
        store,
        build_groups(chunks, filings),
    )


def index_from_texts(
    directory: Path,
    records: Sequence[FilingRecord],
    texts: Mapping[tuple[str, str], str],
    store: VectorStore,
) -> Index:
    """An index in memory from canonical texts and vectors already made (the eval's
    frozen snapshot): sections and chunks are cut again with the current rules, and a
    chunk whose text has no vector shows up as one the caller can refuse."""
    documents = [
        _extracted(
            record,
            name,
            texts[(record.filing.accession, name)],
            hashlib.sha256(texts[(record.filing.accession, name)].encode()).hexdigest(),
        )
        for record in records
        for name in record.documents
    ]
    return _assemble(directory, documents, store)


def _listed(document: _Document, store: VectorStore) -> ManifestDocument:
    chunks = document.chunks
    has_vectors = bool(chunks) and all(c.fingerprint in store.vectors for c in chunks)
    return ManifestDocument(
        document.record.filing.accession,
        document.name,
        document.sha256,
        len(chunks),
        has_vectors,
    )


def _write(directory: Path, index: Index) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "manifest.json").write_text(_manifest_to_json(index.manifest))
    (directory / "filings.json").write_text(
        json.dumps([filing_to_json(f) for f in index.filings.values()], indent=1)
    )
    for (accession, name), text in index.texts.items():
        target = directory / "text" / accession / f"{name}.txt"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    rows = ({k: v for k, v in asdict(c).items() if k != "text"} for c in index.chunks)
    (directory / "chunks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    postings = {t: sorted(p.items()) for t, p in index.inverted.postings.items()}
    (directory / "postings.json").write_text(json.dumps(postings))
    (directory / "lengths.json").write_text(json.dumps(index.inverted.lengths))
    (directory / "groups.json").write_text(index.groups.to_json())
    vectors.save(index.vectors, directory)


def _next_name(root: Path) -> str:
    found = [BUILD.fullmatch(p.name) for p in root.iterdir()] if root.is_dir() else []
    numbers = [int(match.group(1)) for match in found if match]
    return f"build-{max(numbers, default=0) + 1:06d}"


def _prune(root: Path, keep: set[str]) -> None:
    """Remove old builds and cut-off scratch directories, and nothing else."""
    for path in root.iterdir():
        ours = BUILD.fullmatch(path.name) or SCRATCH.fullmatch(path.name)
        if path.is_dir() and ours and path.name not in keep:
            shutil.rmtree(path, ignore_errors=True)


def build_index(
    root: Path,
    records: Sequence[FilingRecord],
    cache: DocumentCache,
    embedder: Embedder | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> BuildReport:
    """Build a new index from the fetched filings and switch it in.

    With an embedder, chunks without a vector get one (never past `max_tokens`);
    without one, the vectors of unchanged text are kept. One build runs at a time.
    """
    with _one_build_at_a_time(root):
        return _build(root, records, cache, embedder, max_tokens)


def _build(
    root: Path,
    records: Sequence[FilingRecord],
    cache: DocumentCache,
    embedder: Embedder | None,
    max_tokens: int,
) -> BuildReport:
    previous, start = _previous(root)
    documents, reused = _documents(records, cache, previous)
    chunks = [c for d in documents for c in d.chunks]
    pending = PendingVectors(root)
    recovered = set(pending.load(embedder.identity("document"))) if embedder else set()
    store = _vectors_for(chunks, start, embedder, max_tokens, pending)
    root.mkdir(parents=True, exist_ok=True)
    name = _next_name(root)
    index = _assemble(root / name, documents, store)
    scratch = Path(tempfile.mkdtemp(dir=root, prefix=".build-", suffix=".part"))
    try:
        _write(scratch, index)
        scratch.rename(index.directory)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)  # nothing left if it was renamed
    live = _current(root)
    write_atomically(root / CURRENT, name.encode())
    if embedder:  # a build without one never looked at the pending vectors
        pending.clear()
    _prune(root, {name, *([live.name] if live else [])})
    known = set(start.vectors) if start.identity == store.identity else set()
    return BuildReport(index, reused, len(set(store.vectors) - known - recovered))
