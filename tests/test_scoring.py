from pathlib import Path

import pytest

from filingstrawl.chunk import fingerprint
from filingstrawl.scoring import (
    Evidence,
    Metrics,
    Question,
    QuestionScore,
    QuoteError,
    Shown,
    Span,
    by_group,
    carriers_of,
    covers,
    evaluate,
    holds,
    load_questions,
    locate_evidence,
    locate_quote,
    mean_metrics,
    normalise,
    score_question,
)

DOC = ("0000007084-24-000034", "main.htm")
TEXT = "".join(f"w{i:03d} " for i in range(200))  # every word is 5 characters
TEXTS = {DOC: TEXT}
Q1 = "w010 w011 w012 w013"  # characters 50 to 69
Q2 = "w150 w151 w152 w153"  # characters 750 to 769


def shown(
    start: int,
    end: int,
    *,
    text: str | None = None,
    doc: tuple[str, str] = DOC,
    group: int | None = None,
) -> Shown:
    body = TEXT[start:end] if text is None else text
    same_text_same_group = int(fingerprint(body)[:8], 16)
    return Shown(
        doc[0],
        doc[1],
        body,
        start,
        end,
        fingerprint(body),
        same_text_same_group if group is None else group,
    )


def span(start: int, end: int) -> Span:
    return Span(DOC[0], DOC[1], start, end)


def test_normalising_folds_case_collapses_whitespace_and_maps_back() -> None:
    text, origin = normalise("  Net \n Sales\tUP ")
    assert text == "net sales up"
    assert [origin[i] for i in (0, 3, 4, 8)] == [2, 5, 8, 12]  # n, the gap, s, last s


def test_a_fold_that_changes_length_maps_every_character_to_its_source() -> None:
    text, origin = normalise("Straße")
    assert text == "strasse"
    assert origin == [0, 1, 2, 3, 4, 4, 5]


@pytest.mark.parametrize(
    ("quote", "expected"),
    [
        (Q1, (50, 69)),
        ("W010   W011\n w012 W013", (50, 69)),  # case and whitespace do not matter
        ("w199", (995, 999)),
        ("w000", (0, 4)),
    ],
)
def test_a_quote_is_located_by_its_folded_form(
    quote: str, expected: tuple[int, int]
) -> None:
    assert locate_quote(TEXT, quote) == expected


def test_a_quote_that_spans_lines_is_found() -> None:
    text = "Revenue rose\n\n  4%  in the\tyear."
    start, end = locate_quote(text, "rose 4% in the year")
    assert text[start:end] == "rose\n\n  4%  in the\tyear"


def test_a_quote_where_the_text_has_a_longer_fold_gets_the_original_span() -> None:
    text = "the STRASSE office and the Straße office"
    start, end = locate_quote(text, "straße office and")
    assert text[start:end] == "STRASSE office and"
    with pytest.raises(QuoteError, match="2 times"):
        locate_quote(text, "strasse office")  # both spellings fold to the same text


def test_a_quote_must_be_found_exactly_once() -> None:
    with pytest.raises(QuoteError, match="0 times"):
        locate_quote(TEXT, "w999 w998")
    with pytest.raises(QuoteError, match="2 times"):
        locate_quote("one two one two", "one two")
    with pytest.raises(QuoteError, match="2 times"):
        locate_quote("aaa", "aa")  # occurrences that overlap count
    with pytest.raises(QuoteError, match="no text"):
        locate_quote(TEXT, "   ")


@pytest.mark.parametrize(
    ("quote_length", "overlap", "holds_it"),
    [
        (19, 10, True),  # half of 19 is 9.5: ten characters are enough
        (19, 9, False),
        (200, 40, True),  # a long quote needs only 40 characters
        (200, 39, False),
        (60, 30, True),  # exactly half
        (60, 29, False),
        (200, 100, True),
    ],
)
def test_a_passage_holds_a_quote_with_half_of_it_or_forty_characters(
    quote_length: int, overlap: int, holds_it: bool
) -> None:
    quote = span(1000, 1000 + quote_length)
    assert (
        holds(shown(1000 - 50, 1000 - 50 + 50 + overlap, text="x"), quote) is holds_it
    )


def test_a_passage_of_another_document_or_with_no_overlap_holds_nothing() -> None:
    assert not holds(
        shown(50, 69, doc=("0000007084-24-000099", "main.htm")), span(50, 69)
    )
    assert not holds(shown(0, 50), span(50, 69))  # touching is not overlapping
    assert not holds(shown(69, 100), span(50, 69))


def test_the_metrics_of_a_question_are_worked_by_hand() -> None:
    spans = [span(50, 69), span(750, 769)]
    hits = [
        shown(0, 40),  # rank 1: nothing
        shown(45, 75),  # rank 2: holds the first quote
        shown(745, 760),  # rank 3: ten characters of the second: holds it
        shown(800, 830),  # rank 4: nothing
        shown(45, 75),  # rank 5: the same text as rank 2
    ]

    metrics = score_question(spans, hits, TEXTS)

    assert metrics == Metrics(
        recall_5=1.0,
        recall_10=1.0,
        precision_5=3 / 5,
        mrr=1 / 2,
        citation_correctness=1.0,
        duplicate_rate_10=1 / 5,
    )


def test_recall_counts_only_what_the_top_k_hold() -> None:
    spans = [span(50, 69), span(750, 769)]
    fillers = [shown(100 + 10 * i, 110 + 10 * i) for i in range(5)]  # ranks 2 to 6
    hits = [shown(45, 75), *fillers, shown(745, 775)]  # the second quote is at rank 7

    metrics = score_question(spans, hits, TEXTS)

    assert (metrics.recall_5, metrics.recall_10) == (0.5, 1.0)
    assert metrics.precision_5 == 1 / 5
    assert metrics.mrr == 1.0


def test_no_relevant_hit_scores_zero_and_no_hits_scores_zero_but_citations() -> None:
    assert score_question([span(50, 69)], [shown(0, 40)], TEXTS).mrr == 0.0
    nothing = score_question([span(50, 69)], [], TEXTS)
    assert nothing == Metrics(
        0.0, 0.0, 0.0, 0.0, 1.0, 0.0
    )  # no hit is no wrong citation


OTHER = ("0000007084-25-000001", "main.htm")


def test_a_chunk_of_another_document_in_the_group_holds_the_quote_it_contains() -> None:
    spans = [span(50, 69)]
    chunks = [shown(45, 75, group=7), shown(0, 40, group=8)]
    carriers = carriers_of(spans, chunks, TEXTS)
    same_words = shown(45, 75, doc=OTHER, group=7, text=TEXT[45:75].upper() + " more")
    other_words = shown(45, 75, doc=OTHER, group=7, text="something else entirely")
    elsewhere = shown(45, 75, doc=OTHER, group=9, text=TEXT[45:75])
    same_document = shown(0, 40, group=7)

    def relevant(hit: Shown) -> bool:
        return covers(hit, spans[0], carriers)

    assert relevant(same_words)  # its own text holds what the first chunk covers
    assert not relevant(other_words)  # same group, but not that passage
    assert not relevant(elsewhere)  # right words, another group
    assert not relevant(same_document)  # the rule is for chunks of another document


def test_the_cross_document_rule_lifts_recall_and_precision() -> None:
    chunks = [shown(45, 75, group=7)]
    carriers = carriers_of([span(50, 69)], chunks, TEXTS)
    copy = shown(45, 75, doc=OTHER, group=7, text=TEXT[45:75])

    plain = score_question([span(50, 69)], [copy], TEXTS)
    with_groups = score_question([span(50, 69)], [copy], TEXTS, carriers)

    assert (plain.recall_5, with_groups.recall_5) == (0.0, 1.0)
    assert (plain.mrr, with_groups.mrr) == (0.0, 1.0)


def test_a_duplicate_is_a_repeat_of_a_higher_hit_by_fingerprint_or_near_copy() -> None:
    boiler = " ".join(f"word{i}" for i in range(40)) + " in 2022"
    moved = boiler.replace("2022", "2023")  # a new year: a near-duplicate
    hits = [
        shown(45, 75, text=boiler),
        shown(0, 40),
        shown(100, 140, text=boiler),  # the same text
        shown(200, 240, text=moved),  # the same boilerplate a year on
    ]
    assert score_question([span(50, 69)], hits, TEXTS).duplicate_rate_10 == 2 / 4


def test_a_short_passage_repeated_is_a_duplicate_by_fingerprint() -> None:
    hits = [
        shown(0, 10, text="Item 1."),
        shown(0, 5, text="Other"),
        shown(5, 15, text="item  1."),
    ]
    assert score_question([span(50, 69)], hits, TEXTS).duplicate_rate_10 == 1 / 3


def test_precision_is_over_five_even_when_fewer_hits_come_back() -> None:
    metrics = score_question([span(50, 69)], [shown(45, 75), shown(0, 40)], TEXTS)
    assert metrics.precision_5 == 1 / 5


def test_citation_correctness_catches_a_passage_that_is_not_its_span() -> None:
    wrong = shown(45, 75, text="not what is at that place")
    right = shown(745, 775)
    metrics = score_question([span(50, 69)], [wrong, right], TEXTS)
    assert metrics.citation_correctness == 0.5


def question(qid: str, category: str, split: str, evidence: list[str]) -> Question:
    items = tuple(Evidence(q, *DOC) for q in evidence)
    return Question(qid, f"question {qid}", category, split, items, {})


def test_unanswerable_questions_are_left_out_of_the_retrieval_scores() -> None:
    questions = [
        question("q1", "fact lookup", "dev", [Q1]),
        question("q2", "unanswerable", "dev", []),
        question("q3", "figure", "test", [Q2]),
    ]
    asked: list[str] = []

    def search(q: Question) -> list[Shown]:
        asked.append(q.id)
        return [shown(45, 75)] if q.id == "q1" else [shown(745, 775)]

    scores = evaluate(questions, TEXTS, search, [])

    assert [s.id for s in scores] == ["q1", "q3"]
    assert asked == ["q1", "q3"]  # the unanswerable question is not even searched


def test_scores_are_means_over_questions_overall_and_by_category() -> None:
    perfect = Metrics(1.0, 1.0, 1.0, 1.0, 1.0, 0.0)
    zero = Metrics(0.0, 0.0, 0.0, 0.0, 1.0, 0.2)
    scores = [
        QuestionScore("a", "figure", "dev", perfect),
        QuestionScore("b", "figure", "dev", zero),
        QuestionScore("c", "section", "test", perfect),
    ]

    overall = mean_metrics(scores)
    assert overall.recall_10 == pytest.approx(2 / 3)
    assert overall.duplicate_rate_10 == pytest.approx(0.2 / 3)

    categories = by_group(scores, lambda s: s.category)
    assert list(categories) == ["figure", "section"]
    assert categories["figure"].mrr == 0.5
    assert by_group(scores, lambda s: s.split)["test"] == perfect
    assert mean_metrics([]) == Metrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def test_a_label_whose_quote_is_not_found_once_fails_naming_the_question() -> None:
    bad = question("q9", "fact lookup", "dev", ["w999 not in the text"])
    with pytest.raises(
        QuoteError, match="q9: the quote 'w999 not in the text' is found 0"
    ):
        locate_evidence(bad, TEXTS)
    elsewhere = Question(
        "q8",
        "x",
        "figure",
        "dev",
        (Evidence("w010", "0000000000-00-000000", "a.htm"),),
        {},
    )
    with pytest.raises(
        QuoteError, match=r"q8: 0000000000-00-000000 a\.htm is not in the corpus"
    ):
        locate_evidence(elsewhere, TEXTS)


def test_the_question_set_loads() -> None:
    questions = load_questions(
        Path(__file__).parent.parent / "evals" / "questions.jsonl"
    )
    assert len(questions) == 60
    assert sum(len(q.evidence) for q in questions) == 57
    assert {q.split for q in questions} == {"dev", "test"}
    assert [q.id for q in questions if q.category == "unanswerable"] == [
        "q015",
        "q043",
        "q044",
        "q045",
    ]
    assert questions[0].filters == {"forms": ["NT 10-K"]}
