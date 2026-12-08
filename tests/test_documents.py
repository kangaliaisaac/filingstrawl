import json
from datetime import date

from fakes import (
    FakeClock,
    MemoryCache,
    ScriptedTransport,
    filing_from_row,
    fixture_bytes,
    recorded_filing,
)

from filingstrawl.edgar import (
    Filing,
    IndexRow,
    documents_to_take,
    needs_index,
    parse_index,
)
from filingstrawl.fetch import Fetcher, fetch_documents

QUARTERLY = Filing(
    cik=93410,
    company="CHEVRON CORP",
    accession="0000093410-25-000050",
    form="10-Q",
    filed=date(2025, 5, 2),
    report=date(2025, 3, 31),
    primary_document="cvx-20250331.htm",
)
PRIMARY_URL = (
    "https://www.sec.gov/Archives/edgar/data/93410/000009341025000050/cvx-20250331.htm"
)


def test_a_document_is_fetched_once_and_then_read_from_the_cache() -> None:
    transport = ScriptedTransport({PRIMARY_URL: [(200, b"<html>10-Q</html>")]})
    fetcher = Fetcher("Test Reader reader@example.com", transport, FakeClock())
    cache = MemoryCache()

    first = fetch_documents(fetcher, cache, QUARTERLY)
    second = fetch_documents(fetcher, cache, QUARTERLY)

    assert first == second
    assert first[0].data == b"<html>10-Q</html>"
    assert first[0].url == PRIMARY_URL
    assert len(transport.calls) == 1


def test_a_filing_with_only_a_primary_document_needs_no_index_page() -> None:
    transport = ScriptedTransport({PRIMARY_URL: [(200, b"x")]})
    fetcher = Fetcher("Test Reader reader@example.com", transport, FakeClock())

    fetch_documents(fetcher, MemoryCache(), QUARTERLY)

    assert [url for url, _ in transport.calls] == [PRIMARY_URL]


def test_an_8k_takes_its_primary_document_and_the_ex99_exhibit_only() -> None:
    filing = recorded_filing("0001193125-24-011608")
    rows = parse_index(fixture_bytes("index_8-K-EX-99.htm").decode())
    assert needs_index(filing.form)
    assert documents_to_take(filing, rows) == ["d737314d8k.htm", "d737314dex991.htm"]


def test_a_10k_without_an_ex13_takes_the_primary_document_alone() -> None:
    filing = recorded_filing("0000007084-24-000009")
    rows = parse_index(fixture_bytes("index_10-K-plain.htm").decode())
    assert any(
        row.kind == "EX-21" for row in rows
    )  # other exhibits exist and are skipped
    assert documents_to_take(filing, rows) == ["adm-20231231.htm"]


def test_forms_other_than_8k_and_10k_take_the_primary_document_alone() -> None:
    assert not needs_index("10-Q")
    assert not needs_index("S-1")
    assert not needs_index("DEF 14A")
    assert documents_to_take(QUARTERLY, []) == ["cvx-20250331.htm"]


def test_an_8k_fetch_asks_for_the_index_page_then_only_the_documents_it_takes() -> None:
    filing = recorded_filing("0001193125-24-011608")
    base = "https://www.sec.gov/Archives/edgar/data/7084/000119312524011608/"
    transport = ScriptedTransport(
        {
            base + "0001193125-24-011608-index.htm": [
                (200, fixture_bytes("index_8-K-EX-99.htm"))
            ],
            base + "d737314d8k.htm": [(200, b"the 8-K")],
            base + "d737314dex991.htm": [(200, b"the press release")],
        }
    )
    fetcher = Fetcher("Test Reader reader@example.com", transport, FakeClock())
    cache = MemoryCache()

    documents = fetch_documents(fetcher, cache, filing)

    assert [d.name for d in documents] == ["d737314d8k.htm", "d737314dex991.htm"]
    assert [d.data for d in documents] == [b"the 8-K", b"the press release"]
    assert len(transport.calls) == 3
    fetch_documents(fetcher, cache, filing)
    assert len(transport.calls) == 3  # the index page is cached too


def test_a_10k_with_an_ex13_takes_it_and_no_look_alike_exhibit() -> None:
    # Procter & Gamble's 2011 10-K: the corpus companies filed none with an EX-13,
    # so this is a recorded real response from another company (spec section 10).
    filing = filing_from_row(json.loads(fixture_bytes("ex13_filing.json")))
    rows = parse_index(fixture_bytes("index_10-K-EX-13.htm").decode())
    kinds = {row.kind for row in rows}
    assert {"EX-10.13", "EX-99.1", "EX-21"} <= kinds  # look-alikes are on the page
    assert documents_to_take(filing, rows) == ["fy1110k.htm", "exhibit13.htm"]


def test_an_8k_without_an_ex99_takes_its_primary_document_alone() -> None:
    filing = recorded_filing("0001193125-24-072814")
    rows = parse_index(fixture_bytes("index_8-K-plain.htm").decode())
    assert documents_to_take(filing, rows) == [filing.primary_document]


def test_only_the_wanted_exhibit_type_and_its_numbered_parts_are_taken() -> None:
    filing = recorded_filing("0000007084-24-000009")
    rows = [
        IndexRow("a.htm", "EX-13"),
        IndexRow("b.htm", "EX-13.1"),
        IndexRow("c.htm", "EX-130"),
        IndexRow("d.htm", "EX-131"),
        IndexRow("e.htm", "EX-13A"),
    ]
    assert documents_to_take(filing, rows) == [
        filing.primary_document,
        "a.htm",
        "b.htm",
    ]
