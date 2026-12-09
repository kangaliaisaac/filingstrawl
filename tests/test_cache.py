from pathlib import Path

import pytest
from fakes import recorded_filing

from filingstrawl.cache import (
    CorruptFilingLogError,
    DiskCache,
    FilingLog,
    FilingRecord,
    UnsafeNameError,
)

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


@pytest.mark.parametrize("name", ["../x.htm", "a/b.htm", "file.exe", ""])
def test_an_unsafe_name_is_refused_on_reading_too(tmp_path: Path, name: str) -> None:
    with pytest.raises(UnsafeNameError):
        DiskCache(tmp_path).get(ACCESSION, name)


def test_a_failed_write_leaves_no_temporary_file(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        DiskCache(tmp_path).put(ACCESSION, "a.htm", "text")  # type: ignore[arg-type]
    assert not list((tmp_path / "documents" / ACCESSION).iterdir())


def test_a_cached_document_is_readable_by_others(tmp_path: Path) -> None:
    DiskCache(tmp_path).put(ACCESSION, "a.htm", b"text")
    stored = tmp_path / "documents" / ACCESSION / "a.htm"
    assert stored.stat().st_mode & 0o777 == 0o644


def test_the_fetched_filings_are_listed_in_order_and_a_filing_is_recorded_once(
    tmp_path: Path,
) -> None:
    log = FilingLog(tmp_path)
    assert log.records() == []
    annual = recorded_filing("0000007084-24-000009")
    amended = recorded_filing("0000007084-24-000051")

    log.record(amended, ["adm-20231231.htm"])
    log.record(annual, ["adm-20231231.htm", "ex13.htm"])
    log.record(annual, ["adm-20231231.htm"])  # fetched again: replaces its record

    assert log.records() == [
        FilingRecord(annual, ("adm-20231231.htm",)),
        FilingRecord(amended, ("adm-20231231.htm",)),
    ]
    assert not list(tmp_path.glob("*.part"))


@pytest.mark.parametrize("content", ["not json", "{}", '[{"cik": 1}]', "[1]"])
def test_a_filing_log_that_cannot_be_read_says_how_to_rebuild_it(
    tmp_path: Path, content: str
) -> None:
    (tmp_path / "filings.json").write_text(content)
    with pytest.raises(CorruptFilingLogError, match="delete it and run fetch"):
        FilingLog(tmp_path).records()
