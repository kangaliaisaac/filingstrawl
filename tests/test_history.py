import json
from collections.abc import Mapping
from datetime import date
from typing import Any, cast

import pytest
from fakes import fixture_bytes

from filingstrawl.edgar import (
    NEEDED_FORMS,
    Filing,
    Filters,
    InvalidFiltersError,
    MalformedHistoryError,
    UnsupportedFormError,
    parse_filings,
    submissions_url,
)
from filingstrawl.fetch import list_filings

CHEVRON = 93410
OLDER_URL = "https://data.sec.gov/submissions/CIK0000093410-submissions-001.json"
EVER = (date(1990, 1, 1), date(2030, 12, 31))


class RecordedGetter:
    """Serves the recorded submissions response and its older-history file."""

    def __init__(self, older: bytes | None = None) -> None:
        self.urls: list[str] = []
        self._pages = {
            submissions_url(CHEVRON): fixture_bytes("submissions.json"),
            OLDER_URL: older or fixture_bytes("submissions_older.json"),
        }

    def __call__(self, url: str) -> Mapping[str, Any]:
        self.urls.append(url)
        result: Mapping[str, Any] = json.loads(self._pages[url])
        return result


def filters(forms: frozenset[str], dates: tuple[date, date]) -> Filters:
    return Filters(frozenset({CHEVRON}), forms, *dates)


def test_the_recording_pins_the_field_names_the_parser_reads() -> None:
    history = json.loads(fixture_bytes("submissions.json"))
    older = json.loads(fixture_bytes("submissions_older.json"))
    names = {"form", "filingDate", "reportDate", "accessionNumber", "primaryDocument"}
    assert names <= set(history["filings"]["recent"])
    assert names <= set(older)
    assert {"name", "filingFrom", "filingTo"} <= set(history["filings"]["files"][0])
    assert history["name"] == "CHEVRON CORP"


def test_filings_come_from_the_recent_block_and_the_older_file() -> None:
    found = list_filings(RecordedGetter(), CHEVRON, filters(NEEDED_FORMS, EVER))
    assert len(found) == 16
    assert found[0] == Filing(
        cik=CHEVRON,
        company="CHEVRON CORP",
        accession="0000093410-26-000200",
        form="10-Q",
        filed=date(2026, 11, 5),
        report=date(2026, 9, 30),
        primary_document="cvx-20260930.htm",
    )
    assert "0000093410-19-000008" in {f.accession for f in found}


def test_the_form_filter_keeps_only_those_forms() -> None:
    found = list_filings(RecordedGetter(), CHEVRON, filters(frozenset({"10-K"}), EVER))
    assert [f.accession for f in found] == ["0000093410-19-000008"]


def test_the_date_range_keeps_both_ends_and_skips_an_older_file_out_of_range() -> None:
    getter = RecordedGetter()
    found = list_filings(
        getter,
        CHEVRON,
        filters(NEEDED_FORMS, (date(2026, 7, 31), date(2026, 10, 5))),
    )
    assert [f.filed for f in found] == [
        date(2026, 10, 5),
        date(2026, 8, 6),
        date(2026, 7, 31),
    ]
    assert OLDER_URL not in getter.urls


def test_an_empty_report_date_is_none() -> None:
    block = {
        "form": ["10-K"],
        "filingDate": ["2025-02-01"],
        "reportDate": [""],
        "accessionNumber": ["0000093410-25-000001"],
        "primaryDocument": ["a.htm"],
    }
    (filing,) = parse_filings(
        block, CHEVRON, "CHEVRON CORP", filters(NEEDED_FORMS, EVER)
    )
    assert filing.report is None


def test_a_form_outside_the_v01_list_is_refused() -> None:
    with pytest.raises(UnsupportedFormError, match="20-F"):
        filters(frozenset({"20-F"}), EVER)


def test_a_date_range_that_ends_before_it_starts_is_refused() -> None:
    with pytest.raises(InvalidFiltersError, match="2025-01-01 is after 2024-01-01"):
        filters(NEEDED_FORMS, (date(2025, 1, 1), date(2024, 1, 1)))


def history_with(**changes: object) -> dict[str, Any]:
    history: dict[str, Any] = json.loads(fixture_bytes("submissions.json"))
    history["filings"]["recent"].update(changes)
    return history


@pytest.mark.parametrize(
    "history",
    [
        [],
        None,
        {"filings": {"recent": {}, "files": []}},
        {"name": "X", "filings": []},
        {"name": "X", "filings": {"recent": {}, "files": [{"name": "a.json"}]}},
        history_with(form=None),
        history_with(form=["10-K"]),  # the other columns are longer
        history_with(filingDate=[None] * 8),
        history_with(filingDate=["not a date"] * 8),
        {
            **json.loads(fixture_bytes("submissions.json")),
            "filings": {
                **json.loads(fixture_bytes("submissions.json"))["filings"],
                "files": [
                    {"name": "a.json", "filingFrom": "x", "filingTo": "2019-01-01"}
                ],
            },
        },
    ],
)
def test_a_history_of_the_wrong_shape_is_refused_with_a_named_error(
    history: object,
) -> None:
    def serve(_url: str) -> Mapping[str, Any]:
        return cast("Mapping[str, Any]", history)

    with pytest.raises(MalformedHistoryError, match="unexpected response"):
        list_filings(serve, CHEVRON, filters(NEEDED_FORMS, EVER))


def test_an_older_history_file_of_the_wrong_shape_is_refused() -> None:
    older = json.loads(fixture_bytes("submissions_older.json"))
    older["form"] = older["form"][:3]
    with pytest.raises(MalformedHistoryError, match="differ in length"):
        list_filings(
            RecordedGetter(json.dumps(older).encode()),
            CHEVRON,
            filters(NEEDED_FORMS, EVER),
        )


def test_a_malformed_older_file_date_is_refused_whatever_the_date_range() -> None:
    history = json.loads(fixture_bytes("submissions.json"))
    history["filings"]["files"][0]["filingFrom"] = "x"

    def serve(_url: str) -> Mapping[str, Any]:
        return cast("Mapping[str, Any]", history)

    corpus = (date(2024, 1, 1), date(2025, 12, 31))  # after the file's 2019 range
    with pytest.raises(MalformedHistoryError, match="'x' is not a date"):
        list_filings(serve, CHEVRON, filters(NEEDED_FORMS, corpus))
