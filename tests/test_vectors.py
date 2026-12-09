from collections.abc import Sequence
from pathlib import Path

import pytest
from fakes import FakeEmbedder

from filingstrawl.embed import (
    DEFAULT_MAX_TOKENS,
    EmbeddingError,
    InputType,
    TokenCeilingError,
    check_ceiling,
)
from filingstrawl.vectors import (
    EMPTY,
    PendingVectors,
    VectorStore,
    fill_missing,
    keep_only,
    load,
    save,
)

TEXTS = {"fp1": "one two three", "fp2": "four five", "fp3": "six"}


def test_every_text_gets_a_vector_of_the_identity_width() -> None:
    embedder = FakeEmbedder(dimension=8)
    store = fill_missing(EMPTY, TEXTS, embedder, 1000)
    assert set(store.vectors) == set(TEXTS)
    assert all(len(v) == 8 for v in store.vectors.values())
    assert store.identity == embedder.identity("document")


def test_only_the_texts_without_a_vector_are_embedded() -> None:
    embedder = FakeEmbedder()
    store = fill_missing(EMPTY, {"fp1": TEXTS["fp1"]}, embedder, 1000)
    embedder.calls.clear()

    again = fill_missing(store, TEXTS, embedder, 1000)

    assert embedder.embedded == [TEXTS["fp2"], TEXTS["fp3"]]
    assert again.vectors["fp1"] == store.vectors["fp1"]


def test_vectors_of_another_identity_are_not_reused() -> None:
    old = fill_missing(EMPTY, TEXTS, FakeEmbedder(version="1"), 1000)
    embedder = FakeEmbedder(version="2")
    new = fill_missing(old, TEXTS, embedder, 1000)
    assert sorted(embedder.embedded) == sorted(TEXTS.values())
    assert new.identity == embedder.identity("document")


def test_the_ceiling_stops_before_the_first_embed_call() -> None:
    embedder = FakeEmbedder()
    with pytest.raises(
        TokenCeilingError, match=r"6 tokens.*ceiling of 5.*--max-tokens"
    ):
        fill_missing(EMPTY, TEXTS, embedder, 5)
    assert embedder.counted == [6]
    assert embedder.calls == []


def test_a_build_exactly_at_the_ceiling_goes_ahead() -> None:
    assert fill_missing(EMPTY, TEXTS, FakeEmbedder(), 6).vectors


def test_the_ceiling_must_be_positive_and_has_a_default() -> None:
    for bad in (0, -1):
        with pytest.raises(ValueError, match="positive"):
            check_ceiling(1, bad)
    assert DEFAULT_MAX_TOKENS == 15_000_000


def test_a_vector_of_the_wrong_width_is_an_error() -> None:
    class Short(FakeEmbedder):
        def embed(self, texts: Sequence[str], input_type: InputType) -> list[bytes]:
            return [b"xx" for _ in texts]

    with pytest.raises(EmbeddingError, match="8 bytes"):
        fill_missing(EMPTY, TEXTS, Short(), 1000)


def test_a_failing_embedder_is_an_error_not_a_fallback() -> None:
    with pytest.raises(EmbeddingError, match="down"):
        fill_missing(EMPTY, TEXTS, FakeEmbedder(broken=True), 1000)


def test_the_store_survives_a_round_trip_to_disk(tmp_path: Path) -> None:
    store = fill_missing(EMPTY, TEXTS, FakeEmbedder(), 1000)
    save(store, tmp_path)
    assert load(tmp_path) == store
    save(EMPTY, tmp_path)
    assert load(tmp_path) == EMPTY


def test_keeping_only_the_texts_still_indexed() -> None:
    store = fill_missing(EMPTY, TEXTS, FakeEmbedder(), 1000)
    kept = keep_only(store, {"fp1", "fp3", "gone"})
    assert set(kept.vectors) == {"fp1", "fp3"}
    assert kept.identity == store.identity
    assert isinstance(kept, VectorStore)


def test_a_vector_file_of_the_wrong_length_is_refused(tmp_path: Path) -> None:
    save(fill_missing(EMPTY, TEXTS, FakeEmbedder(), 1000), tmp_path)
    blob = (tmp_path / "vectors.bin").read_bytes()
    (tmp_path / "vectors.bin").write_bytes(blob[:-3])
    with pytest.raises(ValueError, match="does not hold 3 vectors"):
        load(tmp_path)


def test_pending_vectors_are_kept_per_identity_and_cleared(tmp_path: Path) -> None:
    embedder = FakeEmbedder()
    one, other = (
        embedder.identity("document"),
        FakeEmbedder(version="2").identity("document"),
    )
    pending = PendingVectors(tmp_path)
    assert pending.load(one) == {}

    pending.append(one, ["a", "b"], [b"A" * 8, b"B" * 8])
    pending.append(other, ["c"], [b"C" * 8])
    pending.append(one, ["d"], [b"D" * 8])

    assert pending.load(one) == {"a": b"A" * 8, "b": b"B" * 8, "d": b"D" * 8}
    assert pending.load(other) == {"c": b"C" * 8}
    pending.clear()
    assert pending.load(one) == {}


def test_a_cut_off_pending_file_gives_back_what_was_whole(tmp_path: Path) -> None:
    identity = FakeEmbedder().identity("document")
    pending = PendingVectors(tmp_path)
    pending.append(identity, ["a"], [b"A" * 8])
    pending.append(identity, ["b"], [b"B" * 8])
    blob = tmp_path / "pending-vectors.bin"
    blob.write_bytes(blob.read_bytes()[:-3])  # the last answer was cut off

    assert pending.load(identity) == {"a": b"A" * 8}


def test_stray_bytes_never_move_a_later_vector_onto_the_wrong_text(
    tmp_path: Path,
) -> None:
    identity = FakeEmbedder().identity("document")
    pending = PendingVectors(tmp_path)
    pending.append(identity, ["a"], [b"A" * 8])
    with (tmp_path / "pending-vectors.bin").open("ab") as blob:
        blob.write(b"STRAYBYT")  # bytes whose line was never written
    pending.append(identity, ["b"], [b"B" * 8])

    assert pending.load(identity) == {"a": b"A" * 8, "b": b"B" * 8}


def test_a_torn_line_is_skipped_and_the_next_append_is_not_swallowed(
    tmp_path: Path,
) -> None:
    identity = FakeEmbedder().identity("document")
    pending = PendingVectors(tmp_path)
    pending.append(identity, ["a"], [b"A" * 8])
    with (tmp_path / "pending-vectors.jsonl").open("ab") as lines:
        lines.write(b'{"identity": {"model": "fa')  # cut off, no newline
    pending.append(identity, ["b"], [b"B" * 8])
    pending.append(identity, ["c"], [b"C" * 8])

    assert pending.load(identity) == {"a": b"A" * 8, "b": b"B" * 8, "c": b"C" * 8}


def test_a_line_that_points_past_the_bytes_is_ignored(tmp_path: Path) -> None:
    identity = FakeEmbedder().identity("document")
    pending = PendingVectors(tmp_path)
    pending.append(identity, ["a"], [b"A" * 8])
    (tmp_path / "pending-vectors.bin").write_bytes(b"short")
    assert pending.load(identity) == {}


def test_lines_left_without_their_bytes_never_point_into_new_bytes(
    tmp_path: Path,
) -> None:
    identity = FakeEmbedder().identity("document")
    pending = PendingVectors(tmp_path)
    pending.append(identity, ["old1", "old2"], [b"1" * 8, b"2" * 8])
    (tmp_path / "pending-vectors.bin").unlink()  # the bytes are gone, the lines remain

    pending.append(identity, ["n1", "n2", "n3"], [b"A" * 8, b"B" * 8, b"C" * 8])

    assert pending.load(identity) == {"n1": b"A" * 8, "n2": b"B" * 8, "n3": b"C" * 8}


def test_clearing_removes_the_lines_before_the_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    identity = FakeEmbedder().identity("document")
    pending = PendingVectors(tmp_path)
    pending.append(identity, ["a"], [b"A" * 8])
    removed: list[str] = []
    real_unlink = Path.unlink

    def recording(self: Path, missing_ok: bool = False) -> None:
        removed.append(self.name)
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", recording)
    pending.clear()
    assert removed == ["pending-vectors.jsonl", "pending-vectors.bin"]


def test_the_pending_files_are_read_once_per_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    identity = FakeEmbedder().identity("document")
    pending = PendingVectors(tmp_path)
    pending.append(identity, ["a"], [b"A" * 8])
    reads: list[str] = []
    real_read = Path.read_bytes

    def counting(self: Path) -> bytes:
        reads.append(self.name)
        return real_read(self)

    monkeypatch.setattr(Path, "read_bytes", counting)
    pending.load(identity)
    pending.load(identity)
    assert reads.count("pending-vectors.bin") == 1

    pending.append(identity, ["b"], [b"B" * 8])  # new bytes: read again
    assert set(pending.load(identity)) == {"a", "b"}


def test_a_pending_file_whose_bytes_were_cut_short_never_lends_them_to_a_later_batch(
    tmp_path: Path,
) -> None:
    identity = FakeEmbedder().identity("document")
    pending = PendingVectors(tmp_path)
    pending.append(identity, ["a"], [b"A" * 8])
    (tmp_path / "pending-vectors.bin").write_bytes(b"short")  # shorter than "a" says

    pending.append(identity, ["b"], [b"B" * 8])

    assert pending.load(identity) == {"b": b"B" * 8}


def test_a_pending_line_whose_bytes_were_overwritten_is_ignored(tmp_path: Path) -> None:
    identity = FakeEmbedder().identity("document")
    pending = PendingVectors(tmp_path)
    pending.append(identity, ["a", "b"], [b"A" * 8, b"B" * 8])
    blob = tmp_path / "pending-vectors.bin"
    blob.write_bytes(b"X" + blob.read_bytes()[1:])  # same length, one byte changed

    assert PendingVectors(tmp_path).load(identity) == {}


def test_the_loaded_vectors_cannot_be_changed_through_the_result(
    tmp_path: Path,
) -> None:
    identity = FakeEmbedder().identity("document")
    pending = PendingVectors(tmp_path)
    pending.append(identity, ["a"], [b"A" * 8])
    pending.load(identity)  # the files are read and cached here
    pending.load(identity).clear()  # a caller changing what it was given
    assert pending.load(identity) == {"a": b"A" * 8}
