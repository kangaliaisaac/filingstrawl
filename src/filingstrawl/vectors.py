"""Vectors, kept by the fingerprint of the text they came from."""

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


def _embed(todo: Mapping[str, str], embedder: Embedder, width: int) -> dict[str, bytes]:
    """Embed the texts in batches, checking that each answer is a whole vector."""
    fingerprints = list(todo)
    new: dict[str, bytes] = {}
    for start in range(0, len(fingerprints), BATCH):
        batch = fingerprints[start : start + BATCH]
        answer = embedder.embed([todo[f] for f in batch], "document")
        if len(answer) != len(batch) or any(len(v) != width for v in answer):
            msg = f"the embedder did not return {len(batch)} vectors of {width} bytes"
            raise EmbeddingError(msg)
        new.update(zip(batch, answer, strict=True))
    return new


def fill_missing(
    store: VectorStore, texts: Mapping[str, str], embedder: Embedder, max_tokens: int
) -> VectorStore:
    """A store with a vector for each text (by fingerprint), embedding only what is new.

    Vectors of another embedding identity are not reusable and are dropped. The token
    count is checked against the ceiling before the first call that costs money.
    """
    identity = embedder.identity("document")
    kept = store.vectors if store.identity == identity else {}
    todo = {f: text for f, text in texts.items() if f not in kept}
    new: dict[str, bytes] = {}
    if todo:
        check_ceiling(embedder.count_tokens(list(todo.values())), max_tokens)
        new = _embed(todo, embedder, identity.dimension)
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
    vectors = {
        fingerprint: blob[i * width : (i + 1) * width]
        for i, fingerprint in enumerate(meta["fingerprints"])
    }
    return VectorStore(identity, vectors)
