import json
from collections import Counter
from datetime import date

from fakes import fixture_bytes

from filingstrawl.edgar import NEEDED_FORMS

# Kept apart from scripts/record_fixtures.py so a wrong list there fails here.
CIKS = {
    93410,
    1627223,
    12927,
    794367,
    7084,
    78003,
    316709,
    1375365,
    1713445,
    753308,
    1045609,
}
ROWS = json.loads(fixture_bytes("corpus.json"))
FORMS = Counter(row["form"] for row in ROWS)


def has(cik: int, form: str, month: str) -> bool:
    return any(
        r["cik"] == cik and r["form"] == form and r["filed"].startswith(month)
        for r in ROWS
    )


def test_every_company_of_the_spec_is_in_the_recorded_listing() -> None:
    assert {r["cik"] for r in ROWS} == CIKS


def test_the_listing_stays_within_the_spec_forms_and_dates() -> None:
    assert set(FORMS) <= NEEDED_FORMS
    assert all(
        date(2024, 1, 1) <= date.fromisoformat(r["filed"]) <= date(2025, 12, 31)
        for r in ROWS
    )


def test_the_corpus_has_amendments_late_notices_and_an_s1() -> None:
    amendments = sum(n for form, n in FORMS.items() if form.endswith("/A"))
    assert amendments >= 2
    assert FORMS["NT 10-K"] + FORMS["NT 10-Q"] >= 2
    assert FORMS["S-1"] >= 1


def test_the_filings_the_spec_names_are_in_the_listing() -> None:
    assert has(1627223, "NT 10-K", "2024-02")  # Chemours
    assert has(1375365, "NT 10-K", "2024-08")  # Super Micro Computer, fiscal 2024
    assert has(7084, "10-K/A", "2024")  # Archer-Daniels-Midland
    assert has(7084, "10-Q/A", "2024")
    assert has(1713445, "S-1", "2024")  # Reddit
    assert has(1713445, "S-1/A", "2024")


def test_every_form_the_spec_needs_is_filed_by_at_least_one_company() -> None:
    assert set(FORMS) >= NEEDED_FORMS
