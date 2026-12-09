"""Vectors, kept by the fingerprint of the text they came from."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

from filingstrawl.embed import (
    Embedder,
    EmbeddingError,
    EmbeddingIdentity,
    check_ceiling,
)

BATCH = 64
VECTORS = "vectors.bin"
KEYS = "vectors.json"


@dataclass(frozen=True)
class VectorStore:
    """The vectors of one embedding identity, by text fingerprint."""

    identity: EmbeddingIdentity | None
    vectors: dict[str, bytes]


EMPTY = VectorStore(None, {})


def keep_only(store: VectorStore, fingerprints: set[str]) -> VectorStore:
    """The same store without the vectors of texts that are no longer indexed."""
    return VectorStore(
        store.identity, {k: v for k, v in store.vectors.items() if k in fingerprints}
    )


def _digest(data: bytes) -> str:
    """A short fingerprint of a batch's bytes: a line only counts if its bytes match."""
    return hashlib.sha256(data).hexdigest()[:16]


class PendingVectors:
    """Vectors that were paid for but are not in a finished index yet.

    A full build is hundreds of paid calls; if call 300 fails, the first 299 are kept
    here, appended as they arrive, and the next build starts from them. Each line of
    the index file says where its bytes start, so bytes without a line (a crash
    between the two writes) and a torn line never shift a later vector onto the wrong
    text: a line that cannot be trusted is skipped and the rest still counts.
    """

    def __init__(self, directory: Path) -> None:
        self._blob = directory / "pending-vectors.bin"
        self._lines = directory / "pending-vectors.jsonl"
        self._loaded: tuple[EmbeddingIdentity, dict[str, bytes]] | None = None

    def append(
        self, identity: EmbeddingIdentity, fingerprints: list[str], vectors: list[bytes]
    ) -> None:
        self._blob.parent.mkdir(parents=True, exist_ok=True)
        self._loaded = None
        if not self._blob.exists():
            # Lines without their bytes would point into the new bytes: never keep them.
            self._lines.unlink(missing_ok=True)
        start = self._blob.stat().st_size if self._blob.exists() else 0
        with self._blob.open("ab") as blob:
            blob.write(b"".join(vectors))
        entry = {
            "identity": asdict(identity),
            "fingerprints": fingerprints,
            "offset": start,
            "sha256": _digest(b"".join(vectors)),
        }
        with self._lines.open("ab") as lines:
            if lines.tell() and not self._ends_with_newline():
                lines.write(b"\n")  # a torn line must not swallow this one
            lines.write(json.dumps(entry).encode() + b"\n")

    def _ends_with_newline(self) -> bool:
        with self._lines.open("rb") as lines:
            lines.seek(-1, 2)
            return lines.read(1) == b"\n"

    def load(self, identity: EmbeddingIdentity) -> dict[str, bytes]:
        """The pending vectors of this identity that are whole and where they say."""
        if self._loaded and self._loaded[0] == identity:
            return dict(self._loaded[1])
        if not self._lines.is_file() or not self._blob.is_file():
            return {}
        blob, found = self._blob.read_bytes(), {}
        for line in self._lines.read_bytes().splitlines():
            try:
                entry = json.loads(line)
                known = EmbeddingIdentity(**entry["identity"])
                fingerprints, offset = entry["fingerprints"], entry["offset"]
                width = known.dimension
                size = len(fingerprints) * width
                whole = _digest(blob[offset : offset + size]) == entry["sha256"]
            except ValueError, KeyError, TypeError:
                continue
            if known == identity and whole:
                for i, fingerprint in enumerate(fingerprints):
                    start = offset + i * width
                    found[fingerprint] = blob[start : start + width]
        self._loaded = (identity, found)
        return dict(found)

    def clear(self) -> None:
        """Lines go first: bytes without lines are harmless, lines without bytes not."""
        self._loaded = None
        self._lines.unlink(missing_ok=True)
        self._blob.unlink(missing_ok=True)


def _embed(
    todo: Mapping[str, str],
    embedder: Embedder,
    identity: EmbeddingIdentity,
    pending: PendingVectors | None,
) -> dict[str, bytes]:
    """Embed in batches; each answer is checked and kept as soon as it arrives."""
    fingerprints = list(todo)
    new: dict[str, bytes] = {}
    for start in range(0, len(fingerprints), BATCH):
        batch = fingerprints[start : start + BATCH]
        answer = embedder.embed([todo[f] for f in batch], "document")
        if len(answer) != len(batch) or any(
            len(v) != identity.dimension for v in answer
        ):
            width = identity.dimension
            msg = f"the embedder did not return {len(batch)} vectors of {width} bytes"
            raise EmbeddingError(msg)
        if pending:
            pending.append(identity, batch, answer)
        new.update(zip(batch, answer, strict=True))
    return new


def fill_missing(
    store: VectorStore,
    texts: Mapping[str, str],
    embedder: Embedder,
    max_tokens: int,
    pending: PendingVectors | None = None,
) -> VectorStore:
    """A store with a vector for each text (by fingerprint), embedding only what is new.

    Vectors of another embedding identity are not reusable and are dropped; vectors
    paid for by a build that then failed (`pending`) are. The token count is checked
    against the ceiling before the first call that costs money.
    """
    identity = embedder.identity("document")
    kept = dict(store.vectors) if store.identity == identity else {}
    kept |= pending.load(identity) if pending else {}
    todo = {f: text for f, text in texts.items() if f not in kept}
    new: dict[str, bytes] = {}
    if todo:
        check_ceiling(embedder.count_tokens(list(todo.values())), max_tokens)
        new = _embed(todo, embedder, identity, pending)
    return VectorStore(identity, {f: kept[f] if f in kept else new[f] for f in texts})


def save(store: VectorStore, directory: Path) -> None:
    keys = list(store.vectors)
    (directory / VECTORS).write_bytes(b"".join(store.vectors[k] for k in keys))
    identity = asdict(store.identity) if store.identity else None
    (directory / KEYS).write_text(
        json.dumps({"identity": identity, "fingerprints": keys})
    )


def load(directory: Path) -> VectorStore:
    meta = json.loads((directory / KEYS).read_text())
    if meta["identity"] is None:
        return EMPTY
    identity = EmbeddingIdentity(**meta["identity"])
    blob = (directory / VECTORS).read_bytes()
    width = identity.dimension
    if len(blob) != width * len(meta["fingerprints"]):
        msg = f"{directory / VECTORS} does not hold {len(meta['fingerprints'])} vectors"
        raise ValueError(msg)
    vectors = {
        fingerprint: blob[i * width : (i + 1) * width]
        for i, fingerprint in enumerate(meta["fingerprints"])
    }
    return VectorStore(identity, vectors)
