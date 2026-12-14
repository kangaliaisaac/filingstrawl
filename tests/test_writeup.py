"""The write-up is checked: its table is the eval's, every number in its prose appears
in the eval, and each claim is pinned to the metric, split and configuration it is
about."""

import json
import re
from collections import Counter
from pathlib import Path

import pytest
from score_tables import scores_table

ROOT = Path(__file__).parent.parent
WRITEUP = (ROOT / "docs" / "writeup.md").read_text()
SCORES = json.loads((ROOT / "evals" / "scores.json").read_text())
ROWS = [
    json.loads(line)
    for line in (ROOT / "evals" / "questions.jsonl").read_text().splitlines()
]
SCORED = [r for r in ROWS if r["category"] != "unanswerable"]


def all_scores(node: object) -> set[str]:
    """Every number in a score report, as the write-up would show it."""
    if isinstance(node, dict):
        return set().union(*(all_scores(v) for v in node.values()))
    return {f"{node:.3f}"} if isinstance(node, float) else set()


def test_the_writeup_table_is_the_one_in_scores_json() -> None:
    shown = re.search(
        r"<!-- eval-numbers -->\n(.*?)\n<!-- end eval-numbers -->", WRITEUP, re.DOTALL
    )
    assert shown, "docs/writeup.md has no <!-- eval-numbers --> block"
    assert shown.group(1) == scores_table(SCORES)


def test_every_score_the_writeup_quotes_is_in_scores_json() -> None:
    quoted = set(re.findall(r"\b[01]\.\d{3}\b", WRITEUP))
    assert quoted, "the write-up quotes no scores"
    assert quoted <= all_scores(SCORES), sorted(quoted - all_scores(SCORES))


def score(config: str, split: str, metric: str, category: str | None = None) -> str:
    node = SCORES[config][split]
    node = node["overall"] if category is None else node["by_category"][category]
    return f"{node[metric]:.3f}"


def n_questions(split: str, category: str | None = None) -> int:
    return sum(
        1
        for r in SCORED
        if r["split"] == split and (category is None or r["category"] == category)
    )


def gained(split: str, category: str | None = None) -> int:
    """How many questions the fused recall@10 gained over BM25's: the difference in
    recall times the number of questions, which is a count of questions only because
    each scored question has one evidence quote (tested below)."""
    node = {c: SCORES[c][split] for c in ("bm25", "fused")}
    if category is not None:
        a, f = (node[c]["by_category"][category]["recall_10"] for c in node)
    else:
        a, f = (node[c]["overall"]["recall_10"] for c in node)
    count: int = round((f - a) * n_questions(split, category))
    return count


def claims() -> list[str]:
    """Each sentence of the write-up that quotes a score, rebuilt from scores.json:
    the number, and the configuration, split and metric it belongs to."""
    s, b, fc, rb = score, "bm25", "fused_collapsed", "repeated boilerplate"
    return [
        f"took recall@10 from {s(b, 'dev', 'recall_10')} "
        f"to {s('fused', 'dev', 'recall_10')}",
        f"recall@5 from {s(b, 'dev', 'recall_5')} to {s('fused', 'dev', 'recall_5')}",
        f"MRR from {s(b, 'dev', 'mrr')} to {s('fused', 'dev', 'mrr')}",
        f"recall@10 went from {s(b, 'test', 'recall_10')} "
        f"to {s('fused', 'test', 'recall_10')}",
        f"precision@5 from {s(b, 'test', 'precision_5')} "
        f"to {s('fused', 'test', 'precision_5')}",
        f"`dev` recall@10 was {s(b, 'dev', 'recall_10', 'section')} with BM25 alone "
        f"and {s('fused', 'dev', 'recall_10', 'section')} with embeddings",
        f"`test` went from {s(b, 'test', 'recall_10', 'section')} "
        f"to {s('fused', 'test', 'recall_10', 'section')}",
        f"went from {s(b, 'dev', 'recall_10', 'figure')} "
        f"to {s('fused', 'dev', 'recall_10', 'figure')} recall@10",
        f"rate in the top 10 from {s('fused', 'dev', 'duplicate_rate_10')} "
        f"to {s('fused_collapsed', 'dev', 'duplicate_rate_10')}",
        f"recall@5 and recall@10 where they were "
        f"({s('fused_collapsed', 'dev', 'recall_5')} "
        f"and {s('fused_collapsed', 'dev', 'recall_10')})",
        f"from {s('fused', 'dev', 'precision_5')} "
        f"to {s('fused_collapsed', 'dev', 'precision_5')}",
        f"MRR is unchanged at {s('fused_collapsed', 'dev', 'mrr')}",
        f"left recall@10 at {s(fc, 'dev', 'recall_10', rb)} "
        f"and lowered precision@5 from {s('fused', 'dev', 'precision_5', rb)} "
        f"to {s(fc, 'dev', 'precision_5', rb)}",
        f"the {n_questions('test', rb)} on `test` are at "
        f"{s('fused', 'test', 'recall_10', rb)}",
        f"the gain from {s(b, 'test', 'recall_10')} "
        f"to {s('fused', 'test', 'recall_10')} is {gained('test')} questions",
        "On `dev`, adding them to BM25 took",
        f"On the held-out `test` questions recall@10 went from "
        f"{s(b, 'test', 'recall_10')}",
        f"Figure questions went from {s(b, 'dev', 'recall_10', 'figure')}",
        f"({n_questions('dev', 'section')} questions, so "
        f"{gained('dev', 'section')} of them)",
        f"({n_questions('test', 'section')} questions, so "
        f"{'one' if gained('test', 'section') == 1 else gained('test', 'section')})",
    ]


@pytest.mark.parametrize("claim", claims())
def test_each_quoted_score_is_the_one_the_eval_gives_for_what_the_sentence_says(
    claim: str,
) -> None:
    assert claim in WRITEUP


def test_boilerplate_recall_is_the_same_in_every_configuration() -> None:
    dev = {score(c, "dev", "recall_10", "repeated boilerplate") for c in SCORES}
    test = {score(c, "test", "recall_10", "repeated boilerplate") for c in SCORES}

    assert dev == {"0.333"}
    assert test == {"1.000"}
    assert (
        'recall@10 for "repeated boilerplate" (3 questions) is 0.333 in every'
        in WRITEUP
    )


def test_strong_categories_stay_at_full_recall_on_dev() -> None:
    names = ("amendment", "material event", "late notice")
    for config in ("bm25", "fused"):
        assert {score(config, "dev", "recall_10", c) for c in names} == {"1.000"}
    assert (
        "(amendments, material events, late notices) stayed at 1.000 recall@10 on `dev`"
        in WRITEUP
    )


def test_citation_correctness_is_full_in_every_configuration_and_split() -> None:
    every = {
        score(config, split, "citation_correctness")
        for config in SCORES
        for split in ("dev", "test")
    }

    assert every == {"1.000"}
    assert "Citation correctness is 1.000 in every configuration" in WRITEUP


def test_collapsing_changes_no_recall_or_mrr_on_dev_and_raises_no_score() -> None:
    for metric in ("recall_5", "recall_10", "mrr"):
        assert score("fused", "dev", metric) == score("fused_collapsed", "dev", metric)
    for split in ("dev", "test"):
        for metric, was in SCORES["fused"][split]["overall"].items():
            now = SCORES["fused_collapsed"][split]["overall"][metric]
            assert now <= was + 1e-9, (split, metric)
    assert "With embeddings fused, it does not raise any score" in WRITEUP


def test_the_counts_in_the_writeup_are_the_questions_and_filings_there_are() -> None:
    by_category = Counter((r["category"], r["split"]) for r in ROWS)
    split = Counter(r["split"] for r in ROWS)
    filings = len(json.loads((ROOT / "evals" / "corpus.json").read_text()))
    none = sum(1 for r in ROWS if r["category"] == "unanswerable")
    dev, test = n_questions("dev"), n_questions("test")
    boilerplate = n_questions("dev", "repeated boilerplate")

    assert f"{len(ROWS)} questions written from {filings} real filings" in WRITEUP
    assert f"{split['dev']} questions are for tuning" in WRITEUP
    assert f"{split['test']} were held out" in WRITEUP
    assert none == 4
    assert "Four questions have no answer" in WRITEUP
    assert f"the other {dev + test}: {dev} in `dev` and {test} in `test`" in WRITEUP
    assert f"{dev + test} scored questions over {filings} filings" in WRITEUP
    assert f"each question is 1 in {test} of the recall" in WRITEUP
    assert f"({n_questions('dev', 'figure')} questions)" in WRITEUP
    assert f'"repeated boilerplate" ({boilerplate} questions)' in WRITEUP
    assert f"for the {boilerplate} repeated-boilerplate questions" in WRITEUP
    assert by_category["repeated boilerplate", "test"] == n_questions(
        "test", "repeated boilerplate"
    )


def test_a_gain_counts_questions_only_if_each_scored_question_has_one_quote() -> None:
    assert all(len(r["evidence"]) == 1 for r in SCORED if r["split"] == "test")
    assert all(
        len(r["evidence"]) == 1
        for r in SCORED
        if r["category"] in {"section", "repeated boilerplate"} and r["split"] == "dev"
    )
