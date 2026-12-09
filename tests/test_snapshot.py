import gzip
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from fakes import BODY, FakeEmbedder, World, html

from filingstrawl.chunk import fingerprint
from filingstrawl.embed import EmbeddingError, TokenCeilingError
from filingstrawl.index import build_index, index_from_texts
from filingstrawl.scoring import Evidence, Question
from filingstrawl.search import Searcher
from filingstrawl.snapshot import (
    SnapshotError,
    evaluate_snapshot,
    load_snapshot,
    make_snapshot,
)
from filingstrawl.vectors import EMPTY, VectorStore

QUESTIONS = ["Why was the report late?", "Who resigned?"]


@pytest.fixture
def world() -> World:
    return World()


def make(directory: Path, world: World, embedder: FakeEmbedder | None = None) -> None:
    make_snapshot(
        directory, world.records, world.cache, embedder or FakeEmbedder(), QUESTIONS
    )


def hashes(directory: Path) -> dict[str, str]:
    return {
        str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


def test_a_snapshot_loads_as_the_index_that_was_built(
    tmp_path: Path, world: World
) -> None:
    built = build_index(
        tmp_path / "built", world.records, world.cache, FakeEmbedder()
    ).index
    make(tmp_path / "snap", world)

    snap = load_snapshot(tmp_path / "snap")

    assert snap.index.chunks == built.chunks
    assert snap.index.inverted == built.inverted
    assert snap.index.vectors == built.vectors
    assert snap.index.filings == built.filings
    assert snap.texts == built.texts


def test_the_snapshot_layout_is_text_filings_and_vectors(
    tmp_path: Path, world: World
) -> None:
    make(tmp_path / "snap", world)
    snap = tmp_path / "snap"
    for name in (
        "manifest.json",
        "filings.json",
        "vectors.bin",
        "vectors.json",
        "queries/vectors.bin",
    ):
        assert (snap / name).is_file()
    assert (snap / "text" / "0000007084-24-000002" / "ex99.htm.txt.gz").is_file()
    manifest = json.loads((snap / "manifest.json").read_text())
    assert manifest["extractor_version"] == "1"
    assert {d["name"] for d in manifest["documents"]} == {"main.htm", "ex99.htm"}


def test_the_same_inputs_always_give_the_same_bytes_whatever_the_time(
    tmp_path: Path, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("time.time", lambda: 1_000_000_000.0)
    make(tmp_path / "one", world)
    monkeypatch.setattr("time.time", lambda: 1_700_000_000.0)  # a different day
    make(tmp_path / "two", world)
    assert hashes(tmp_path / "one") == hashes(tmp_path / "two")


def test_the_recorded_embedder_serves_questions_and_passages_and_nothing_else(
    tmp_path: Path, world: World
) -> None:
    fake = FakeEmbedder()
    make(tmp_path / "snap", world, fake)
    snap = load_snapshot(tmp_path / "snap")
    recorded = snap.embedder
    chunk = snap.index.chunks[0]

    assert recorded.embed(QUESTIONS, "query") == fake.embed(QUESTIONS, "query")
    assert recorded.embed([chunk.text], "document") == [
        snap.index.vectors.vectors[chunk.fingerprint]
    ]
    assert recorded.identity("query") == fake.identity("query")
    assert recorded.identity("document") == fake.identity("document")
    assert recorded.count_tokens(["anything at all"]) == 0
    with pytest.raises(
        EmbeddingError, match="no recorded query vector for 'Something else"
    ):
        recorded.embed(["Something else entirely"], "query")
    with pytest.raises(EmbeddingError, match="no recorded document vector"):
        recorded.embed(["a passage nobody indexed"], "document")


def test_a_snapshot_from_another_extractor_version_fails_with_how_to_fix_it(
    tmp_path: Path, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    make(tmp_path / "snap", world)
    monkeypatch.setattr("filingstrawl.snapshot.EXTRACTOR_VERSION", "2")
    with pytest.raises(
        SnapshotError, match=r"extractor 1, the code is 2.*make a new snapshot"
    ):
        load_snapshot(tmp_path / "snap")


def test_a_chunk_without_a_vector_fails_the_load(tmp_path: Path, world: World) -> None:
    make(tmp_path / "snap", world)
    snap = tmp_path / "snap"
    gone = json.loads((snap / "vectors.json").read_text())
    gone["fingerprints"].pop()  # one chunk's vector is lost...
    (snap / "vectors.json").write_text(json.dumps(gone))
    blob = (snap / "vectors.bin").read_bytes()
    (snap / "vectors.bin").write_bytes(
        blob[: -len(blob) // len(gone["fingerprints"] + [0])]
    )
    with pytest.raises(SnapshotError, match=r"\d+ of \d+ chunks have no vector"):
        load_snapshot(snap)


def test_text_that_is_not_what_was_recorded_fails_the_load(
    tmp_path: Path, world: World
) -> None:
    make(tmp_path / "snap", world)
    path = tmp_path / "snap" / "text" / "0000007084-24-000002" / "ex99.htm.txt.gz"
    path.write_bytes(gzip.compress(b"someone edited this", mtime=0))
    with pytest.raises(SnapshotError, match="does not match its recorded hash"):
        load_snapshot(tmp_path / "snap")


def test_a_changed_chunker_leaves_chunks_without_vectors(
    tmp_path: Path, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    make(tmp_path / "snap", world)
    monkeypatch.setattr("filingstrawl.chunk.MAX_WORDS", 20)
    with pytest.raises(SnapshotError, match="chunks have no vector"):
        load_snapshot(tmp_path / "snap")


def test_nothing_is_written_when_embedding_fails_or_passes_the_ceiling(
    tmp_path: Path, world: World
) -> None:
    with pytest.raises(EmbeddingError):
        make(tmp_path / "snap", world, FakeEmbedder(broken=True))
    assert not (tmp_path / "snap").exists()

    class Costly(FakeEmbedder):
        def count_tokens(self, texts: Sequence[str]) -> int:
            return 20_000_000  # over the default ceiling of 15,000,000

    with pytest.raises(TokenCeilingError):
        make(tmp_path / "snap", world, Costly())
    assert not (tmp_path / "snap").exists()
    assert not list(tmp_path.glob(".snapshot-*"))


def test_an_old_snapshot_is_replaced_whole(tmp_path: Path, world: World) -> None:
    make(tmp_path / "snap", world)
    world.add("0000007084-24-000009", html("Item 8.01 Other Events", "new " + BODY))
    make(tmp_path / "snap", world)
    assert (tmp_path / "snap" / "text" / "0000007084-24-000009").is_dir()
    assert not list(tmp_path.glob(".snapshot-*"))


def test_an_index_from_texts_is_the_index_a_build_makes(
    tmp_path: Path, world: World
) -> None:
    built = build_index(
        tmp_path / "b", world.records, world.cache, FakeEmbedder()
    ).index
    again = index_from_texts(tmp_path, world.records, built.texts, built.vectors)
    assert again.chunks == built.chunks
    assert again.inverted == built.inverted
    listed = [
        (d.accession, d.name, d.chunks, d.has_vectors) for d in again.manifest.documents
    ]
    assert listed == [
        (d.accession, d.name, d.chunks, d.has_vectors) for d in built.manifest.documents
    ]


def test_texts_with_no_vectors_give_an_index_whose_chunks_say_so(
    tmp_path: Path, world: World
) -> None:
    built = build_index(tmp_path / "b", world.records, world.cache).index
    bare = index_from_texts(tmp_path, world.records, built.texts, EMPTY)
    assert not any(d.has_vectors for d in bare.manifest.documents)
    assert all(c.fingerprint not in bare.vectors.vectors for c in bare.chunks)
    assert isinstance(bare.vectors, VectorStore)
    assert fingerprint(bare.chunks[0].text) == bare.chunks[0].fingerprint


def test_the_recorded_embedder_runs_both_rankers_with_no_network_and_no_key(
    tmp_path: Path, world: World
) -> None:
    make(tmp_path / "snap", world)
    snap = load_snapshot(tmp_path / "snap")

    result = Searcher(snap.index, snap.embedder).search(QUESTIONS[0], 3)

    assert result.rankers == ("bm25", "embeddings")
    assert len(result.hits) == 3


def test_the_questions_of_a_snapshot_are_scored_with_and_without_embeddings(
    tmp_path: Path, world: World
) -> None:
    asked = ["Item 2.02 Results", "Who resigned?"]
    make_snapshot(tmp_path / "snap", world.records, world.cache, FakeEmbedder(), asked)
    snap = load_snapshot(tmp_path / "snap")
    evidence = Evidence("Item 2.02 Results", "0000007084-24-000001", "main.htm")
    questions = [
        Question("q1", "Item 2.02 Results", "section", "dev", (evidence,), {}),
        Question("q2", "Who resigned?", "unanswerable", "dev", (), {}),
    ]

    plain = evaluate_snapshot(snap, questions, embeddings=False)
    fused = evaluate_snapshot(snap, questions, embeddings=True)

    assert [s.id for s in plain] == ["q1"]  # the unanswerable question is left out
    for scores in (plain, fused):
        assert scores[0].metrics.recall_5 == 1.0
        assert scores[0].metrics.citation_correctness == 1.0
