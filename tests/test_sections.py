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


def test_a_contents_list_is_one_whatever_follows_it() -> None:
    # The body's headings are not at the start of a block ("PART I - Item 1 ..."), so
    # nothing repeats the items later; the dense list must not become sections.
    body_without_headings = [
        b for n in ITEMS for b in (f"PART I - Item {n}. Heading {n}", BODY)
    ]
    text = doc("Cover", *contents(ITEMS), "PART I", *body_without_headings)
    assert labels(text) == [DOCUMENT]


def test_a_cross_reference_index_at_the_end_is_not_sections() -> None:
    index = [f"Item {n}. Heading {n}\n{page}" for page, n in enumerate(ITEMS, start=7)]
    text = doc("Cover", *contents(ITEMS), BODY, *body(ITEMS), "Form 10-K index", *index)
    found = labels(text)
    assert found == [DOCUMENT, *(f"Item {n}. Heading {n}" for n in ITEMS)]
    last = find_sections(text, "10-K", is_primary=True)[-1]
    assert text[last.start : last.end].endswith(f"Item 4. Heading 4\n{len(ITEMS) + 6}")


def test_short_real_items_stay_headings_even_when_an_index_repeats_them_later() -> None:
    pointer = "Incorporated by reference to the definitive proxy statement."
    late = ["10", "11", "12", "13", "14"]
    index = [f"Item {n}. Heading {n}\n{p}" for p, n in enumerate(late, start=90)]
    text = doc(
        *body(ITEMS),
        *(b for n in late for b in (f"Item {n}. Heading {n}", pointer)),
        "Form 10-K index", *index,
    )  # fmt: skip
    assert labels(text)[-5:] == [f"Item {n}. Heading {n}" for n in late]


def test_real_items_answered_none_stay_headings_however_many_follow_each_other() -> (
    None
):
    # Part II of a small company's 10-Q: seven items in a row, most of them "None."
    answers = [
        ("1", "None."),
        ("1A", "Not applicable."),
        ("2", "None."),
        ("3", "None."),
        ("4", "Not applicable."),
        ("5", "None."),
        ("6", "Exhibits"),
    ]
    part_two = [b for n, a in answers for b in (f"Item {n}. Part two {n}", a)]
    text = doc(*body(["1", "2", "3", "4"]), "PART II", *part_two)
    assert labels(text, "10-Q")[-7:] == [f"Item {n}. Part two {n}" for n, _ in answers]


def test_a_paragraph_style_cross_reference_index_is_not_sections() -> None:
    rows = [
        b
        for n, p in [("1", "3"), ("2", "5"), ("3", "9"), ("4", "9")]
        for b in (f"Item {n}. Part one {n}", p)
    ]
    rows += [
        b
        for n, p in [("1", "40"), ("1A", "41"), ("2", "42")]
        for b in (f"Item {n}. Part two {n}", p)
    ]
    text = doc("Cover", *body(["1", "2", "3", "4"]), "Form 10-Q index", *rows)
    assert labels(text, "10-Q") == [
        DOCUMENT,
        *(f"Item {n}. Heading {n}" for n in ["1", "2", "3", "4"]),
    ]


def index_after_the_body(page: str) -> str:
    """A body of real items, then a cross-reference index that nothing repeats."""
    rows = [b for n in ITEMS for b in (f"Item {n}. Index {n}", page)]
    return doc("Cover", *body(ITEMS), "Form 10-K index", *rows)


@pytest.mark.parametrize(
    "page",
    [
        "3",
        "47",
        "iv",
        "xii",
        "F-3",
        "Page 3",
        "Pages 12-14",
        "F-1 - F-45",
        "Business.....3",
        "3-4",
        "1\u201335",
        "PART II",
        "Part II \u2014 OTHER INFORMATION",
    ],
)
def test_what_counts_as_a_page_reference_between_index_rows(page: str) -> None:
    found = labels(index_after_the_body(page))
    assert found == [DOCUMENT, *(f"Item {n}. Heading {n}" for n in ITEMS)]


@pytest.mark.parametrize(
    "answer",
    [
        "None.",
        "Not applicable.",
        "civil",
        "2023",
        "ill",
        "x1",
        "Part II, Item 7 of this report",
        "Part II. Item 5 Market for the registrant",
        "Part III: Items 10 to 14 are incorporated by reference to the proxy statement",
    ],
)
def test_what_does_not_count_as_a_page_reference(answer: str) -> None:
    found = labels(index_after_the_body(answer))
    assert found[-6:] == [f"Item {n}. Index {n}" for n in ITEMS]  # kept as headings


def test_headings_stacked_above_one_paragraph_stay_headings() -> None:
    eight_k = doc(
        "Cover",
        "Item 1.01 Entry into a Material Definitive Agreement.",
        "Item 2.03 Creation of a Direct Financial Obligation.",
        "Item 3.02 Unregistered Sales of Equity Securities.",
        BODY,
    )
    assert labels(eight_k, "8-K") == [
        DOCUMENT,
        "Item 1.01 Entry into a Material Definitive Agreement.",
        "Item 2.03 Creation of a Direct Financial Obligation.",
        "Item 3.02 Unregistered Sales of Equity Securities.",
    ]
    stacked = [
        "Item 12. Security Ownership of Certain Beneficial Owners",
        "Item 13. Certain Relationships and Related Transactions",
        "Item 14. Principal Accountant Fees and Services",
    ]
    ten_k = doc(
        *body(ITEMS), *stacked, "Incorporated by reference to the proxy statement."
    )
    assert labels(ten_k)[-3:] == stacked


def test_stacked_headings_that_end_in_a_page_number_are_a_contents_list() -> None:
    rows = [f"Item {n}. Heading {n} {page}" for page, n in enumerate(ITEMS, start=7)]
    text = doc("Cover", *body(ITEMS), "Form 10-K index", *rows)
    assert labels(text) == [DOCUMENT, *(f"Item {n}. Heading {n}" for n in ITEMS)]
