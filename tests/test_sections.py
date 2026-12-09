import itertools

import pytest

from filingstrawl.sections import DOCUMENT, Section, find_sections

BODY = " ".join(["words"] * 50)  # more than the text allowed between contents lines


def doc(*blocks: str) -> str:
    return "\n\n".join(blocks)


def labels(text: str, form: str = "10-K", *, primary: bool = True) -> list[str]:
    return [s.label for s in find_sections(text, form, is_primary=primary)]


def test_an_8k_has_a_section_per_item_and_a_document_section_before_them() -> None:
    text = doc(
        "Cover page", "Item 2.02 Results of Operations", BODY, "Item 9.01 Exhibits", "x"
    )
    sections = find_sections(text, "8-K", is_primary=True)
    assert [s.label for s in sections] == [
        "document",
        "Item 2.02 Results of Operations",
        "Item 9.01 Exhibits",
    ]
    assert text[sections[1].start :].startswith("Item 2.02")


def test_the_sections_cover_the_text_without_a_gap() -> None:
    text = doc("cover", "Item 1. Business", BODY, "Item 1A. Risk Factors", BODY)
    sections = find_sections(text, "10-K", is_primary=True)
    assert sections[0].start == 0
    assert sections[-1].end == len(text)
    assert all(a.end == b.start for a, b in itertools.pairwise(sections))


@pytest.mark.parametrize("form", ["S-1", "S-1/A", "DEF 14A", "NT 10-K", "NT 10-Q"])
def test_forms_without_item_structure_are_one_document_section(form: str) -> None:
    text = doc("Item 1: Elect directors", BODY, "Item 2: Ratify the auditor", BODY)
    assert find_sections(text, form, is_primary=True) == [
        Section("document", 0, len(text))
    ]


def test_an_exhibit_is_one_document_section_even_of_an_8k() -> None:
    text = doc("Item 5.02 Departure of Directors", BODY)
    assert labels(text, "8-K", primary=False) == ["document"]


ITEMS = ["1", "1A", "1B", "2", "3", "4"]


def contents(items: list[str]) -> list[str]:
    return [f"Item {n}. Heading {n}\n3" for n in items]


def body(items: list[str]) -> list[str]:
    return [b for n in items for b in (f"Item {n}. Heading {n}", BODY)]


def test_a_table_of_contents_is_not_a_heading() -> None:
    text = doc("Cover", *contents(ITEMS), BODY, *body(ITEMS))
    assert labels(text) == [DOCUMENT, *(f"Item {n}. Heading {n}" for n in ITEMS)]
    first = find_sections(text, "10-K", is_primary=True)[1]
    assert text[first.start :].startswith(
        "Item 1. Heading 1\n\n"
    )  # the body's, not the list's


def test_the_first_real_heading_right_after_the_contents_survives() -> None:
    text = doc(
        "Cover", *contents(ITEMS), "PART I", *body(ITEMS)
    )  # under 40 words between
    sections = find_sections(text, "10-K", is_primary=True)
    assert [s.label for s in sections][:2] == [DOCUMENT, "Item 1. Heading 1"]
    assert text[sections[1].start :].startswith("Item 1. Heading 1\n\n" + BODY[:10])


def test_a_ten_q_contents_list_that_repeats_item_numbers_is_still_a_contents_list() -> (
    None
):
    part_one, part_two = ["1", "2", "3", "4"], ["1", "1A", "2", "3", "4", "5", "6"]
    text = doc(
        "Cover", *contents(part_one), *contents(part_two), BODY,
        "PART I", *body(part_one), "PART II", *body(part_two),
    )  # fmt: skip
    expected = [*(f"Item {n}. Heading {n}" for n in part_one + part_two)]
    assert labels(text, "10-Q") == [DOCUMENT, *expected]


def test_short_real_items_in_a_row_are_headings_when_nothing_repeats_them() -> None:
    # Items 10 to 14 of a 10-K each just point to the proxy statement.
    pointer = "Incorporated by reference to the definitive proxy statement."
    late = ["10", "11", "12", "13", "14"]
    text = doc(
        "Cover", *contents(ITEMS), BODY, *body(ITEMS),
        *(b for n in late for b in (f"Item {n}. Heading {n}", pointer)),
    )  # fmt: skip
    assert labels(text)[-5:] == [f"Item {n}. Heading {n}" for n in late]


def test_a_few_short_headings_in_a_row_are_headings() -> None:
    text = doc(
        "Item 1B. Heading 1B",
        "None.",
        "Item 1C. Heading 1C",
        "None.",
        "Item 2. Heading 2",
        BODY,
    )
    assert labels(text) == [
        "Item 1B. Heading 1B",
        "Item 1C. Heading 1C",
        "Item 2. Heading 2",
    ]


def test_the_contents_rows_of_a_table_block_are_not_headings_either() -> None:
    table = "\n".join(
        f"Item {n}. Heading of the item and where to find it 3"
        for n in ("1", "1A", "1B", "2", "3", "4")
    )
    text = doc(table, "Item 1. Business", BODY)
    assert labels(text) == ["document", "Item 1. Business"]


def test_a_continued_page_header_continues_its_section() -> None:
    text = doc(
        "Item 1. BUSINESS",
        BODY,
        "Item 1. BUSINESS (Continued)",
        BODY,
        "Item 2. PROPERTIES",
        BODY,
    )
    sections = find_sections(text, "10-K/A", is_primary=True)
    assert [s.label for s in sections] == ["Item 1. BUSINESS", "Item 2. PROPERTIES"]
    assert "(Continued)" in text[sections[0].start : sections[0].end]


def test_a_cross_reference_is_not_a_heading() -> None:
    text = doc(
        "Refer to Item 1A. Risk Factors for more.",
        "Item 1A. " + BODY,
        "Items 1 and 2. Business",
    )
    assert labels(text) == ["document"]


@pytest.mark.parametrize(
    ("line", "is_heading"),
    [
        ("Item 1A. Risk Factors", True),
        ("ITEM 2. PROPERTIES", True),
        ("Item 4.02: Non-Reliance", True),
        ("Item 5.02", True),
        ("item 10 Directors", True),
        ("Item 1B", True),
        ("Itemized deductions", False),
        ("Item A. Other", False),
        ("Item 1D. Other", False),
        ("Item 123", False),
    ],
)
def test_which_lines_are_item_headings(line: str, is_heading: bool) -> None:
    assert (labels(doc(line, BODY)) != ["document"]) is is_heading


def test_no_headings_is_one_document_section_and_no_text_is_none() -> None:
    assert labels(doc("a", "b")) == ["document"]
    assert find_sections("", "10-K", is_primary=True) == []
