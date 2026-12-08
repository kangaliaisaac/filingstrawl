from datetime import date

from fakes import FakeClock, ScriptedTransport

from filingstrawl.cache import MemoryCache
from filingstrawl.edgar import Filing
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
