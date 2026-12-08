from pathlib import Path

import pytest

from filingstrawl.cache import DiskCache, MemoryCache, UnsafeNameError

ACCESSION = "0000093410-25-000130"


def test_a_stored_document_is_read_back(tmp_path: Path) -> None:
    for cache in (MemoryCache(), DiskCache(tmp_path)):
        assert cache.get(ACCESSION, "a.htm") is None
        cache.put(ACCESSION, "a.htm", b"text")
        assert cache.get(ACCESSION, "a.htm") == b"text"


def test_disk_cache_uses_one_folder_per_accession(tmp_path: Path) -> None:
    DiskCache(tmp_path).put(ACCESSION, "a.htm", b"text")
    assert (tmp_path / "documents" / ACCESSION / "a.htm").read_bytes() == b"text"
    assert not list(tmp_path.rglob("*.part"))


@pytest.mark.parametrize(
    ("accession", "name"),
    [
        (ACCESSION, "../x.htm"),
        (ACCESSION, "a/b.htm"),
        (ACCESSION, ".hidden.htm"),
        (ACCESSION, "file.exe"),
        ("../../etc", "a.htm"),
        ("0000093410-25-00013", "a.htm"),
    ],
)
def test_unsafe_names_are_refused_and_nothing_is_written(
    tmp_path: Path, accession: str, name: str
) -> None:
    with pytest.raises(UnsafeNameError):
        DiskCache(tmp_path).put(accession, name, b"x")
    assert not list(tmp_path.rglob("*"))
