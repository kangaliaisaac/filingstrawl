import pytest

from filingstrawl.text import EXTRACTOR_VERSION, decode, extract_text


def text(html: str, name: str = "a.htm") -> str:
    return extract_text(html.encode(), name)


def test_blocks_are_separated_by_a_blank_line() -> None:
    assert text("<div>One</div><p>Two</p><h2>Three</h2>") == "One\n\nTwo\n\nThree"


def test_inline_tags_join_into_one_block() -> None:
    html = '<p>Item <span>1A.</span> <b>Risk</b> <a href="#x">Factors</a></p>'
    assert text(html) == "Item 1A. Risk Factors"


@pytest.mark.parametrize(
    "html",
    [
        '<div style="display:none"><ix:header>fact</ix:header></div>',
        '<div style="display: none">fact</div>',
        '<div style="DISPLAY:NONE"><span>fact</span></div>',
        "<script>fact()</script>",
        "<style>.fact{}</style>",
        "<head><title>fact</title></head>",
        "<ix:header>fact</ix:header>",
    ],
)
def test_hidden_content_is_left_out(html: str) -> None:
    assert text(f"{html}<p>shown</p>") == "shown"


def test_hidden_content_ends_with_its_own_element() -> None:
    assert text('<div style="display:none">a</div><div>b</div>c') == "b\n\nc"


def test_a_table_is_one_block_with_one_line_per_row() -> None:
    html = (
        "<p>before</p><table>"
        "<tr><td>Item 1.</td><td>Business</td><td>3</td></tr>"
        "<tr><td>Item 2.</td><td></td><td>Properties</td><td>5</td></tr>"
        "</table><p>after</p>"
    )
    assert text(html) == "before\n\nItem 1. Business 3\nItem 2. Properties 5\n\nafter"


def test_blocks_inside_a_cell_do_not_split_the_row() -> None:
    html = "<table><tr><td><div>A</div><div>B</div></td><td><p>C</p></td></tr></table>"
    assert text(html) == "A B C"


def test_a_nested_table_joins_the_outer_cell() -> None:
    html = (
        "<table><tr><td>outer</td><td>"
        "<table><tr><td>in1</td><td>in2</td></tr><tr><td>in3</td></tr></table>"
        "</td></tr></table>"
    )
    assert text(html) == "outer in1 in2 in3"


def test_whitespace_and_non_breaking_spaces_are_collapsed() -> None:
    assert text("<p>a&nbsp;&nbsp; b\n\t c\xa0d</p>") == "a b c d"


def test_a_line_break_is_a_space() -> None:
    assert text("<p>one<br>two<br/>three</p>") == "one two three"


def test_empty_blocks_leave_no_trace() -> None:
    assert text("<div> </div><p>&nbsp;</p><div>x</div><table></table>") == "x"


def test_a_document_cut_off_mid_tag_still_gives_its_text() -> None:
    cut = "<div><p>complete</p><table><tr><td>cell one</td><td>cell tw"
    assert text(cut) == "complete\n\ncell one cell tw"


def test_the_same_bytes_always_give_the_same_text() -> None:
    html = "<div>A</div><table><tr><td>b</td><td>c</td></tr></table><p>d&amp;e</p>"
    assert text(html) == text(html)
    assert text(html) == "A\n\nb c\n\nd&e"


def test_plain_text_documents_are_split_into_paragraphs() -> None:
    raw = b"first  line\ncontinues\n\n\n  second paragraph  \n"
    assert extract_text(raw, "a.txt") == "first line continues\n\nsecond paragraph"


def test_windows_1252_is_the_fallback_encoding() -> None:
    assert decode("café".encode()) == "café"
    assert decode(b"caf\xe9") == "café"
    assert text("<p>x</p>") == "x"
    assert extract_text(b"<p>caf\xe9</p>", "a.htm") == "café"


def test_the_extractor_version_names_the_rules() -> None:
    assert EXTRACTOR_VERSION == "1"
