"""The text, section and chunk rules on real documents recorded from EDGAR."""

from datetime import date
from pathlib import Path

import pytest
from fakes import FIXTURES, MemoryCache, check_chunk_invariants

from filingstrawl.cache import FilingRecord
from filingstrawl.chunk import chunk_document
from filingstrawl.edgar import Filing
from filingstrawl.index import build_index
from filingstrawl.sections import DOCUMENT, find_sections
from filingstrawl.text import extract_text

DOCS = FIXTURES / "docs"
EIGHT_K = "0000007084-24-000034_adm-20241104.htm"
NT_10K = "0001193125-24-054362_d33594dnt10k.htm"
EIGHT_K_A = "0000093410-25-000130_cvx-20250728.htm"
FORMS = {EIGHT_K: "8-K", NT_10K: "NT 10-K", EIGHT_K_A: "8-K/A"}


def load(name: str) -> tuple[str, str]:
    text = extract_text((DOCS / name).read_bytes(), name)
    return text, FORMS[name]


@pytest.mark.parametrize("name", list(FORMS))
def test_the_text_is_what_a_reader_sees(name: str) -> None:
    text, _ = load(name)
    for leftover in ("us-gaap", "dei:", "ix:", "<", ">", "\xa0", "\n\n\n", "  "):
        assert leftover not in text
    assert text == text.strip()
    assert len(text.split()) > 800
    assert text == extract_text(
        (DOCS / name).read_bytes(), name
    )  # same bytes, same text


def test_an_8k_item_is_found_under_its_heading() -> None:
    text, form = load(EIGHT_K)
    sections = find_sections(text, form, is_primary=True)
    assert [s.label.split(":")[0] for s in sections] == [DOCUMENT, "Item 4.02"]
    item = text[sections[1].start : sections[1].end]
    assert "Non-Reliance on Previously Issued Financial Statements" in item
    assert "FORM 8-K" in text[sections[0].start : sections[0].end]  # the cover page


def test_an_8k_amendment_item_is_found_under_its_heading() -> None:
    text, form = load(EIGHT_K_A)
    sections = find_sections(text, form, is_primary=True)
    assert [s.label.split(" ")[:2] for s in sections[1:]] == [["Item", "5.02"]]


def test_a_late_filing_notice_is_one_document_section() -> None:
    text, form = load(NT_10K)
    sections = find_sections(text, form, is_primary=True)
    assert [s.label for s in sections] == [DOCUMENT]
    assert "NOTIFICATION OF LATE FILING" in text


@pytest.mark.parametrize("name", list(FORMS))
def test_the_chunks_keep_every_invariant(name: str) -> None:
    text, form = load(name)
    sections = find_sections(text, form, is_primary=True)
    chunks = chunk_document("0000000000-00-000000", name, text, sections)
    assert len(chunks) >= 3
    check_chunk_invariants(text, chunks, sections, "0000000000-00-000000", name)


def test_the_item_chunks_are_labelled_with_their_section() -> None:
    text, form = load(EIGHT_K)
    sections = find_sections(text, form, is_primary=True)
    chunks = chunk_document("0000007084-24-000034", EIGHT_K, text, sections)
    assert {c.section.split(":")[0] for c in chunks} == {DOCUMENT, "Item 4.02"}


def test_an_index_of_the_real_documents_finds_their_words(tmp_path: Path) -> None:
    cache, records, expected = MemoryCache(), [], 0
    for name, form in FORMS.items():
        accession = name.split("_")[0]
        cache.put(accession, name.split("_")[1], (DOCS / name).read_bytes())
        filing = Filing(
            7084,
            "A COMPANY",
            accession,
            form,
            date(2024, 11, 4),
            None,
            name.split("_")[1],
        )
        records.append(FilingRecord(filing, (name.split("_")[1],)))
        text, _ = load(name)
        sections = find_sections(text, form, is_primary=True)
        expected += len(chunk_document(accession, name, text, sections))

    index = build_index(tmp_path, records, cache).index

    assert len(index.chunks) == expected
    assert "reliance" in index.inverted.postings  # Item 4.02, Non-Reliance
    assert sum(index.inverted.lengths) > 2500
