import itertools
import random

from filingstrawl.chunk import MAX_WORDS, Chunk, chunk_document, fingerprint
from filingstrawl.sections import DOCUMENT, Section, find_sections

ACCESSION = "0000093410-25-000009"
NAME = "a.htm"


def words(n: int, tag: str = "w") -> str:
    return " ".join(f"{tag}{i}" for i in range(n))


def doc(*blocks: str) -> str:
    return "\n\n".join(blocks)


def chunks_of(text: str, sections: list[Section] | None = None) -> list[Chunk]:
    sections = sections or [Section(DOCUMENT, 0, len(text))]
    return chunk_document(ACCESSION, NAME, text, sections)


def check_invariants(text: str, chunks: list[Chunk], sections: list[Section]) -> None:
    for chunk in chunks:
        assert chunk.text == text[chunk.start : chunk.end]
        assert 0 < len(chunk.text.split()) <= MAX_WORDS
        assert chunk.id == f"{ACCESSION}/{NAME}@{chunk.start}-{chunk.end}"
        assert chunk.fingerprint == fingerprint(chunk.text)
        home = [s for s in sections if s.label == chunk.section]
        assert any(s.start <= chunk.start and chunk.end <= s.end for s in home)
    for before, after in itertools.pairwise(chunks):
        assert before.end <= after.start  # no overlap, in order
    # nothing is lost: the same words, in the same order
    assert " ".join(c.text for c in chunks).split() == text.split()


def test_small_blocks_are_packed_whole_up_to_the_limit() -> None:
    text = doc(words(150, "a"), words(150, "b"), words(100, "c"), words(250, "d"))
    chunks = chunks_of(text)
    # a and b fit (300); c would make 400, so it starts a chunk, and d fills it to 350
    assert [len(c.text.split()) for c in chunks] == [300, 350]
    assert chunks[0].text == doc(words(150, "a"), words(150, "b"))
    assert chunks[1].text == doc(words(100, "c"), words(250, "d"))
    check_invariants(text, chunks, [Section(DOCUMENT, 0, len(text))])


def test_a_chunk_spans_the_blank_lines_between_its_blocks() -> None:
    text = doc("first block", "second block")
    (chunk,) = chunks_of(text)
    assert chunk.text == "first block\n\nsecond block"
    assert (chunk.start, chunk.end) == (0, len(text))


def test_a_chunk_never_crosses_a_section() -> None:
    text = doc("Item 1. One", "a few words", "Item 2. Two", "a few more words")
    sections = [
        Section("Item 1. One", 0, text.index("Item 2")),
        Section("Item 2. Two", text.index("Item 2"), len(text)),
    ]
    chunks = chunks_of(text, sections)
    assert [c.section for c in chunks] == ["Item 1. One", "Item 2. Two"]
    check_invariants(text, chunks, sections)


def test_a_long_block_is_cut_at_sentence_ends() -> None:
    sentences = [f"{words(30, f's{i}_')}." for i in range(20)]  # 600 words
    text = doc("intro", " ".join(sentences))
    chunks = chunks_of(text)
    assert chunks[0].text == "intro"
    assert all(c.text.endswith(".") for c in chunks[1:])
    assert [len(c.text.split()) for c in chunks] == [1, 330, 270]
    check_invariants(text, chunks, [Section(DOCUMENT, 0, len(text))])


def test_a_long_table_is_cut_at_row_ends() -> None:
    rows = [f"row{i} " + words(4, f"r{i}_") for i in range(100)]  # 500 words
    text = "\n".join(rows)
    chunks = chunks_of(text)
    assert len(chunks) == 2
    for chunk in chunks:
        assert set(chunk.text.split("\n")) <= set(rows)  # whole rows only
    check_invariants(text, chunks, [Section(DOCUMENT, 0, len(text))])


def test_a_line_with_no_sentence_end_is_cut_between_words() -> None:
    text = words(800)
    chunks = chunks_of(text)
    assert [len(c.text.split()) for c in chunks] == [350, 350, 100]
    check_invariants(text, chunks, [Section(DOCUMENT, 0, len(text))])


def test_a_sentence_longer_than_the_limit_is_cut_at_lines_then_words() -> None:
    long_sentence = "\n".join([words(200, "x"), words(200, "y"), words(500, "z")]) + "."
    text = doc("before.", long_sentence, "after.")
    chunks = chunks_of(text)
    check_invariants(text, chunks, [Section(DOCUMENT, 0, len(text))])
    assert len(chunks) >= 4


def test_the_fingerprint_ignores_case_and_whitespace_only() -> None:
    assert fingerprint("Net  Sales\n up") == fingerprint("net sales up")
    assert fingerprint("net sales up") != fingerprint("net sales down")
    assert len(fingerprint("x")) == 64


def test_no_text_is_no_chunks() -> None:
    assert chunks_of("", []) == []


def test_random_documents_keep_every_invariant() -> None:
    rng = random.Random(7)
    for _ in range(40):
        blocks = []
        for _ in range(rng.randint(1, 12)):
            size = rng.choice([3, 40, 200, 349, 350, 351, 700, 1200])
            tokens = [
                f"t{rng.randint(0, 99)}{'.' if rng.random() < 0.08 else ''}"
                for _ in range(size)
            ]
            blocks.append(rng.choice([" ", "\n"]).join(tokens))
        text = doc(*blocks)
        sections = find_sections(text, "8-K", is_primary=True)
        check_invariants(
            text, chunk_document(ACCESSION, NAME, text, sections), sections
        )
