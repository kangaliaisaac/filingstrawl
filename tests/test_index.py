import errno
import fcntl
import os
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest
from fakes import BODY, FakeEmbedder, World, filing, html

from filingstrawl import dedup
from filingstrawl import index as index_module
from filingstrawl.cache import FilingRecord
from filingstrawl.chunk import Chunk
from filingstrawl.dedup import Groups
from filingstrawl.edgar import Filing
from filingstrawl.embed import EmbeddingError, TokenCeilingError
from filingstrawl.index import (
    BuildInProgressError,
    MissingDocumentError,
    build_index,
    load_index,
)
from filingstrawl.text import extract_text


@pytest.fixture
def world() -> World:
    return World()


def test_a_build_writes_a_directory_and_switches_to_it(
    tmp_path: Path, world: World
) -> None:
    report = build_index(tmp_path, world.records, world.cache)

    assert (tmp_path / "CURRENT").read_text() == "build-000001"
    built = tmp_path / "build-000001"
    for name in (
        "manifest.json",
        "filings.json",
        "chunks.jsonl",
        "postings.json",
        "vectors.json",
    ):
        assert (built / name).is_file()
    assert (built / "text" / "0000007084-24-000002" / "ex99.htm.txt").is_file()
    assert report.index.directory == built
    assert {d.name for d in report.index.manifest.documents} == {"main.htm", "ex99.htm"}


def test_the_index_loads_back_exactly_as_built(tmp_path: Path, world: World) -> None:
    built = build_index(tmp_path, world.records, world.cache, FakeEmbedder()).index
    loaded = load_index(tmp_path)
    assert loaded == built
    assert all(
        c.text == built.texts[(c.accession, c.document)][c.start : c.end]
        for c in loaded.chunks
    )
    assert load_index(tmp_path / "nowhere") is None


def test_sections_come_from_the_primary_document_of_the_form(
    tmp_path: Path, world: World
) -> None:
    chunks = build_index(tmp_path, world.records, world.cache).index.chunks
    by_doc = {(c.accession, c.document): c.section for c in chunks}
    assert "Item 2.02 Results" in {c.section for c in chunks}
    assert by_doc[("0000007084-24-000002", "ex99.htm")] == "document"  # an exhibit


def test_only_the_new_and_the_previous_build_are_kept(
    tmp_path: Path, world: World
) -> None:
    for _ in range(3):
        build_index(tmp_path, world.records, world.cache)
    assert sorted(p.name for p in tmp_path.glob("build-*")) == [
        "build-000002",
        "build-000003",
    ]
    assert (tmp_path / "CURRENT").read_text() == "build-000003"


def test_a_failed_build_leaves_the_old_index_in_place(
    tmp_path: Path, world: World
) -> None:
    build_index(tmp_path, world.records, world.cache, FakeEmbedder())
    world.add(
        "0000007084-24-000003", html("Item 8.01 Other Events", "something new " + BODY)
    )

    with pytest.raises(EmbeddingError, match="down"):
        build_index(tmp_path, world.records, world.cache, FakeEmbedder(broken=True))

    assert (tmp_path / "CURRENT").read_text() == "build-000001"
    assert listing(tmp_path) == ["CURRENT", "build-000001"]
    assert len(load_index(tmp_path).manifest.documents) == 3  # type: ignore[union-attr]  # the old index


def test_a_document_missing_from_the_cache_is_an_error_and_nothing_is_switched(
    tmp_path: Path, world: World
) -> None:
    world.records.append(FilingRecord(filing("0000007084-24-000009"), ("main.htm",)))
    with pytest.raises(MissingDocumentError, match=r"0000007084-24-000009 main\.htm"):
        build_index(tmp_path, world.records, world.cache)
    assert not (tmp_path / "CURRENT").exists()


def listing(root: Path) -> list[str]:
    """What is in the index folder, without the lock file."""
    return sorted(p.name for p in root.iterdir() if p.name != ".lock")


class Extractions:
    """Counts the documents that are really extracted."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.count = 0
        real = extract_text

        def counting(data: bytes, name: str) -> str:
            self.count += 1
            return real(data, name)

        monkeypatch.setattr("filingstrawl.index.extract_text", counting)


def test_unchanged_documents_are_not_extracted_again(
    tmp_path: Path, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    extractions = Extractions(monkeypatch)
    first = build_index(tmp_path, world.records, world.cache)
    assert (extractions.count, first.reused) == (3, 0)

    second = build_index(tmp_path, world.records, world.cache)
    assert (extractions.count, second.reused) == (3, 3)
    assert second.index.chunks == first.index.chunks

    world.add(
        "0000007084-24-000001", html("Cover", "Item 2.02 Results", BODY, "and a change")
    )
    third = build_index(tmp_path, world.records, world.cache)
    assert (extractions.count, third.reused) == (4, 2)  # only the changed document


def test_the_groups_are_stored_with_the_index_and_the_manifest_names_their_version(
    tmp_path: Path, world: World
) -> None:
    world.add("0000007084-24-000003", html("Cover", "Item 2.02 Results", BODY))
    built = build_index(tmp_path, world.records, world.cache).index

    assert built.manifest.dedup_version == dedup.DEDUP_VERSION
    assert (built.directory / "groups.json").is_file()
    assert any(len(group) > 1 for group in built.groups.members)  # the repeated body
    assert load_index(tmp_path) == built


def test_an_index_made_before_groups_existed_gets_its_groups_when_loaded(
    tmp_path: Path, world: World
) -> None:
    built = build_index(tmp_path, world.records, world.cache).index
    (built.directory / "groups.json").unlink()
    manifest = built.directory / "manifest.json"
    # what card 05 wrote: the version slot was there and empty
    manifest.write_text(
        manifest.read_text().replace('"dedup_version": "1"', '"dedup_version": null')
    )

    loaded = load_index(tmp_path)

    assert loaded is not None
    assert loaded.groups == built.groups
    assert loaded.manifest.dedup_version is None


def test_groups_made_by_an_older_dedup_version_are_derived_again_when_loaded(
    tmp_path: Path, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    build_index(tmp_path, world.records, world.cache)
    derived: list[int] = []
    real = dedup.build_groups

    def spy(chunks: Sequence[Chunk], filings: Mapping[str, Filing]) -> Groups:
        derived.append(1)
        return real(chunks, filings)

    monkeypatch.setattr(index_module, "build_groups", spy)
    assert load_index(tmp_path) is not None
    assert derived == []  # the stored groups match this code's version

    monkeypatch.setattr(index_module, "DEDUP_VERSION", "2")
    assert load_index(tmp_path) is not None
    assert derived == [1]


def test_a_new_dedup_version_derives_the_groups_again_and_nothing_else(
    tmp_path: Path, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    extractions = Extractions(monkeypatch)
    embedder = FakeEmbedder()
    first = build_index(tmp_path, world.records, world.cache, embedder)
    embedded, extracted = len(embedder.embedded), extractions.count

    monkeypatch.setattr(index_module, "DEDUP_VERSION", "2")
    second = build_index(tmp_path, world.records, world.cache, embedder)

    assert second.index.manifest.dedup_version == "2"
    assert second.index.chunks == first.index.chunks
    assert (second.reused, extractions.count) == (3, extracted)
    assert len(embedder.embedded) == embedded


def test_an_older_filing_added_later_starts_the_group_it_shares(
    tmp_path: Path, world: World
) -> None:
    world.add("0000007084-24-000003", html("Cover", "Item 2.02 Results", BODY))
    newer = build_index(tmp_path, world.records, world.cache).index
    start = newer.chunks[newer.groups.members[0][0]].accession

    older = filing("0000007084-25-000009")
    world.cache.put(
        older.accession, "main.htm", html("Cover", "Item 2.02 Results", BODY)
    )
    world.records.append(
        FilingRecord(replace(older, filed=date(2023, 1, 5)), ("main.htm",))
    )
    rebuilt = build_index(tmp_path, world.records, world.cache).index

    starts = {rebuilt.chunks[group[0]].accession for group in rebuilt.groups.members}
    assert start != older.accession
    assert older.accession in starts


def test_a_new_extractor_or_chunker_version_rebuilds_everything(
    tmp_path: Path, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    extractions = Extractions(monkeypatch)
    build_index(tmp_path, world.records, world.cache)
    monkeypatch.setattr(index_module, "EXTRACTOR_VERSION", "2")

    report = build_index(tmp_path, world.records, world.cache)

    assert (extractions.count, report.reused) == (6, 0)
    assert report.index.manifest.extractor_version == "2"

    monkeypatch.setattr(index_module, "CHUNKER_VERSION", "2")
    assert build_index(tmp_path, world.records, world.cache).reused == 0


def test_every_chunk_gets_a_vector_and_the_manifest_says_so(
    tmp_path: Path, world: World
) -> None:
    embedder = FakeEmbedder()
    report = build_index(tmp_path, world.records, world.cache, embedder)

    index = report.index
    assert all(c.fingerprint in index.vectors.vectors for c in index.chunks)
    assert all(d.has_vectors for d in index.manifest.documents)
    assert index.manifest.embedding == embedder.identity("document")
    assert report.embedded == len({c.fingerprint for c in index.chunks})
    assert load_index(tmp_path).vectors == index.vectors  # type: ignore[union-attr]


def test_a_rebuild_never_embeds_the_same_text_twice(
    tmp_path: Path, world: World
) -> None:
    embedder = FakeEmbedder()
    build_index(tmp_path, world.records, world.cache, embedder)
    first = list(embedder.embedded)

    again = build_index(tmp_path, world.records, world.cache, embedder)
    assert (embedder.embedded, again.embedded) == (first, 0)

    world.add(
        "0000007084-24-000001",
        html("Cover", "Item 2.02 Results", BODY, "a new paragraph"),
    )
    changed = build_index(tmp_path, world.records, world.cache, embedder)
    new = embedder.embedded[len(first) :]
    assert all("a new paragraph" in text or "word0" in text for text in new)
    assert len(new) == changed.embedded < len(first)


def test_identical_text_in_two_chunks_is_embedded_once(
    tmp_path: Path, world: World
) -> None:
    world.add("0000007084-24-000007", html("Item 2.02 Results", BODY))
    embedder = FakeEmbedder()
    build_index(tmp_path, world.records, world.cache, embedder)
    assert len(embedder.embedded) == len(set(embedder.embedded))


def test_a_build_without_an_embedder_keeps_the_vectors_of_unchanged_text(
    tmp_path: Path, world: World
) -> None:
    embedder = FakeEmbedder()
    build_index(tmp_path, world.records, world.cache, embedder)
    world.add(
        "0000007084-24-000001",
        html("Cover", "Item 2.02 Results", BODY, "brand new text"),
    )

    report = build_index(tmp_path, world.records, world.cache)  # no embedder

    manifest = report.index.manifest
    assert manifest.embedding == embedder.identity("document")
    by_name = {(d.accession, d.name): d.has_vectors for d in manifest.documents}
    assert by_name[("0000007084-24-000001", "main.htm")] is False  # has a new chunk
    assert by_name[("0000007084-24-000002", "main.htm")] is True
    assert by_name[("0000007084-24-000002", "ex99.htm")] is True
    assert report.embedded == 0


def test_a_build_without_any_embedder_has_no_vectors(
    tmp_path: Path, world: World
) -> None:
    index = build_index(tmp_path, world.records, world.cache).index
    assert index.vectors.identity is None
    assert index.vectors.vectors == {}
    assert not any(d.has_vectors for d in index.manifest.documents)


def test_a_new_embedding_version_embeds_everything_again(
    tmp_path: Path, world: World
) -> None:
    build_index(tmp_path, world.records, world.cache, FakeEmbedder(version="1"))
    second = FakeEmbedder(version="2")

    report = build_index(tmp_path, world.records, world.cache, second)

    assert len(second.embedded) == len({c.fingerprint for c in report.index.chunks})
    assert report.index.manifest.embedding == second.identity("document")


def test_the_ceiling_stops_the_build_before_the_first_embed_call(
    tmp_path: Path, world: World
) -> None:
    embedder = FakeEmbedder()
    with pytest.raises(TokenCeilingError, match="--max-tokens"):
        build_index(tmp_path, world.records, world.cache, embedder, max_tokens=10)
    assert embedder.calls == []
    assert embedder.counted
    assert not (tmp_path / "CURRENT").exists()
    assert listing(tmp_path) == []


def test_a_build_that_fails_while_writing_leaves_the_old_index_and_no_debris(
    tmp_path: Path, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    build_index(tmp_path, world.records, world.cache)
    real_write = index_module._write

    def half_written(directory: Path, index: index_module.Index) -> None:
        real_write(directory, index)
        msg = "disk full"
        raise OSError(msg)

    monkeypatch.setattr("filingstrawl.index._write", half_written)

    with pytest.raises(OSError, match="disk full"):
        build_index(tmp_path, world.records, world.cache)

    assert (tmp_path / "CURRENT").read_text() == "build-000001"
    assert listing(tmp_path) == ["CURRENT", "build-000001"]
    assert load_index(tmp_path) is not None


def test_pruning_and_numbering_touch_only_this_tools_directories(
    tmp_path: Path, world: World
) -> None:
    for name in ("build-scripts", "build-1.bak", "notes", ".build-keep"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "mine.txt").write_text("not the index's")

    for _ in range(3):
        build_index(tmp_path, world.records, world.cache)

    assert (tmp_path / "CURRENT").read_text() == "build-000003"
    assert (tmp_path / "build-scripts" / "mine.txt").exists()
    assert (tmp_path / "build-1.bak" / "mine.txt").exists()
    assert (tmp_path / "notes" / "mine.txt").exists()
    assert (tmp_path / ".build-keep" / "mine.txt").exists()
    assert not (tmp_path / "build-000001").exists()


def test_a_build_cut_off_while_writing_does_not_trouble_the_next(
    tmp_path: Path, world: World
) -> None:
    build_index(tmp_path, world.records, world.cache)
    cut_off = tmp_path / ".build-000002.part"  # what a killed build leaves behind
    (cut_off / "text" / "0000007084-24-000099").mkdir(parents=True)
    (cut_off / "text" / "0000007084-24-000099" / "stale.htm.txt").write_text("stale")
    (cut_off / "manifest.json").write_text("{")

    report = build_index(tmp_path, world.records, world.cache)

    assert not list((tmp_path / "build-000002").rglob("stale*"))  # nothing of it got in

    assert (tmp_path / "CURRENT").read_text() == "build-000002"
    assert report.reused == 3
    assert listing(tmp_path) == ["CURRENT", "build-000001", "build-000002"]


def test_a_previous_build_that_cannot_be_read_is_just_built_again(
    tmp_path: Path, world: World
) -> None:
    build_index(tmp_path, world.records, world.cache, FakeEmbedder())
    (tmp_path / "build-000001" / "manifest.json").write_text("{not json")
    embedder = FakeEmbedder()

    report = build_index(tmp_path, world.records, world.cache, embedder)

    assert report.reused == 0  # nothing could be taken from it
    assert embedder.calls == []  # but the paid vectors were still found
    assert all(d.has_vectors for d in report.index.manifest.documents)


def test_a_current_that_names_a_missing_build_is_built_over(
    tmp_path: Path, world: World
) -> None:
    (tmp_path / "CURRENT").write_text("build-000009")
    report = build_index(tmp_path, world.records, world.cache)
    assert (tmp_path / "CURRENT").read_text() == "build-000001"
    assert report.reused == 0


def test_vectors_paid_for_before_a_failure_are_not_paid_for_again(
    tmp_path: Path, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("filingstrawl.vectors.BATCH", 1)
    failing = FakeEmbedder(fail_on_call=3)
    with pytest.raises(EmbeddingError, match="down"):
        build_index(tmp_path, world.records, world.cache, failing)
    assert len(failing.embedded) == 3  # two answered, the third call failed
    assert not (tmp_path / "CURRENT").exists()

    healthy = FakeEmbedder()
    report = build_index(tmp_path, world.records, world.cache, healthy)

    every_text = {c.fingerprint: c.text for c in report.index.chunks}
    assert len(healthy.embedded) == len(every_text) - 2  # only what was still missing
    assert set(failing.embedded[:2]).isdisjoint(healthy.embedded)
    assert all(d.has_vectors for d in report.index.manifest.documents)
    assert not (tmp_path / "pending-vectors.bin").exists()  # cleared once it is built
    assert not (tmp_path / "pending-vectors.jsonl").exists()


def test_pending_vectors_of_another_embedding_version_are_not_reused(
    tmp_path: Path, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("filingstrawl.vectors.BATCH", 1)
    with pytest.raises(EmbeddingError):
        build_index(
            tmp_path,
            world.records,
            world.cache,
            FakeEmbedder(version="1", fail_on_call=3),
        )

    second = FakeEmbedder(version="2")
    report = build_index(tmp_path, world.records, world.cache, second)

    assert len(second.embedded) == len({c.fingerprint for c in report.index.chunks})


def test_a_build_without_an_embedder_leaves_the_paid_vectors_for_the_next_paid_build(
    tmp_path: Path, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("filingstrawl.vectors.BATCH", 1)
    failing = FakeEmbedder(fail_on_call=3)
    with pytest.raises(EmbeddingError):
        build_index(tmp_path, world.records, world.cache, failing)

    no_key = build_index(tmp_path, world.records, world.cache)  # VOYAGE_API_KEY not set
    assert not any(d.has_vectors for d in no_key.index.manifest.documents)
    assert (tmp_path / "pending-vectors.bin").exists()  # still there

    healthy = FakeEmbedder()
    report = build_index(tmp_path, world.records, world.cache, healthy)
    every = {c.fingerprint for c in report.index.chunks}
    assert (
        len(healthy.embedded) == len(every) - 2
    )  # the two paid ones were not paid again


def test_the_report_counts_recovered_vectors_as_recovered_not_new(
    tmp_path: Path, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("filingstrawl.vectors.BATCH", 1)
    with pytest.raises(EmbeddingError):
        build_index(tmp_path, world.records, world.cache, FakeEmbedder(fail_on_call=3))

    report = build_index(tmp_path, world.records, world.cache, FakeEmbedder())

    every = {c.fingerprint for c in report.index.chunks}
    assert report.embedded == len(every) - 2


def test_two_builds_cannot_run_at_once(tmp_path: Path, world: World) -> None:
    tmp_path.mkdir(exist_ok=True)
    with (tmp_path / ".lock").open("a") as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)  # another build holds it
        with pytest.raises(BuildInProgressError, match="another build is running"):
            build_index(tmp_path, world.records, world.cache)
        assert listing(tmp_path) == []  # it touched nothing

    assert build_index(tmp_path, world.records, world.cache).index.chunks  # now free


def test_a_lock_left_by_a_dead_build_does_not_block_the_next(
    tmp_path: Path, world: World
) -> None:
    (tmp_path / ".lock").write_text("a build that was killed")
    assert build_index(tmp_path, world.records, world.cache).index.chunks


def test_a_folder_that_cannot_be_locked_is_named_in_the_error(
    tmp_path: Path, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unsupported(*_: object) -> None:
        raise OSError(errno.ENOTSUP, "Operation not supported")

    monkeypatch.setattr("fcntl.flock", unsupported)
    with pytest.raises(OSError, match=r"cannot lock .*local disk"):
        build_index(tmp_path, world.records, world.cache)


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permissions")
def test_a_previous_build_that_cannot_be_opened_is_an_error_not_a_silent_rebuild(
    tmp_path: Path, world: World
) -> None:
    build_index(tmp_path, world.records, world.cache, FakeEmbedder())
    vectors_file = tmp_path / "build-000001" / "vectors.bin"
    vectors_file.chmod(0o000)
    try:
        with pytest.raises(PermissionError):
            build_index(tmp_path, world.records, world.cache, FakeEmbedder())
    finally:
        vectors_file.chmod(0o644)
