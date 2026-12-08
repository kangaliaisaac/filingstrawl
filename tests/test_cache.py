from pathlib import Path

import pytest

from filingstrawl.cache import DiskCache, UnsafeNameError

ACCESSION = "0000093410-25-000130"


def test_a_stored_document_is_read_back(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path)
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
        (ACCESSION, "report.pdf"),
        (ACCESSION, ""),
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


def test_an_upper_case_extension_is_a_plain_document_name(tmp_path: Path) -> None:
    DiskCache(tmp_path).put(ACCESSION, "EX13.HTM", b"text")
    assert DiskCache(tmp_path).get(ACCESSION, "EX13.HTM") == b"text"


def test_a_link_where_the_temporary_file_would_be_is_not_followed(
    tmp_path: Path,
) -> None:
    target = tmp_path / "elsewhere.txt"
    target.write_bytes(b"keep")
    folder = tmp_path / "documents" / ACCESSION
    folder.mkdir(parents=True)
    (folder / "a.htm.part").symlink_to(target)

    DiskCache(tmp_path).put(ACCESSION, "a.htm", b"text")

    assert target.read_bytes() == b"keep"
    assert DiskCache(tmp_path).get(ACCESSION, "a.htm") == b"text"
