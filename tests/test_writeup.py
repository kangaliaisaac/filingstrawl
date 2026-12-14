"""The write-up is checked: its table is the eval's, every number in its prose appears
in the eval, and each claim is pinned to the metric, split and configuration it is
about."""

import json
import re
from collections import Counter
from pathlib import Path

import pytest
from tables import scores_table

ROOT = Path(__file__).parent.parent
WRITEUP = (ROOT / "docs" / "writeup.md").read_text()
SCORES = json.loads((ROOT / "evals" / "scores.json").read_text())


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
        f"is {s('fused', 'test', 'recall_10', rb)}",
        f"the gain from {s(b, 'test', 'recall_10')} "
        f"to {s('fused', 'test', 'recall_10')} is 3 questions",
    ]


@pytest.mark.parametrize("claim", claims())
def test_each_quoted_score_is_the_one_the_eval_gives_for_what_the_sentence_says(
    claim: str,
) -> None:
    assert claim in WRITEUP


def test_boilerplate_recall_is_the_same_in_every_configuration() -> None:
    values = {
        score(config, "dev", "recall_10", "repeated boilerplate") for config in SCORES
    }

    assert values == {"0.333"}
    assert (
        'recall@10 for "repeated boilerplate" (3 questions) is 0.333 in every'
        in WRITEUP
    )


def test_the_counts_in_the_writeup_are_the_questions_and_filings_there_are() -> None:
    rows = [
        json.loads(line)
        for line in (ROOT / "evals" / "questions.jsonl").read_text().splitlines()
    ]
    scored = Counter(r["split"] for r in rows if r["category"] != "unanswerable")
    by_category = Counter((r["category"], r["split"]) for r in rows)
    split = Counter(r["split"] for r in rows)
    filings = len(json.loads((ROOT / "evals" / "corpus.json").read_text()))
    quotes = Counter(
        len(r["evidence"]) for r in rows if r["category"] != "unanswerable"
    )
    boilerplate = by_category["repeated boilerplate", "dev"]

    assert f"{len(rows)} questions written from {filings} real filings" in WRITEUP
    assert f"{split['dev']} questions are for tuning" in WRITEUP
    assert f"{split['test']} were held out" in WRITEUP
    assert (
        f"{by_category['unanswerable', 'dev'] + by_category['unanswerable', 'test']}"
        " questions have no answer" in WRITEUP.replace("Four", "4")
    )
    assert f"{sum(scored.values())} scored questions over {filings} filings" in WRITEUP
    assert f"each question is 1 in {scored['test']} of the recall" in WRITEUP
    assert f"({by_category['section', 'dev']} questions, so 3 of them)" in WRITEUP
    assert f"({by_category['section', 'test']} questions, so one)" in WRITEUP
    assert f"({by_category['figure', 'dev']} questions)" in WRITEUP
    assert f'"repeated boilerplate" ({boilerplate} questions)' in WRITEUP
    assert f"the {by_category['repeated boilerplate', 'test']} on `test`" in WRITEUP
    assert f"for the {boilerplate} repeated-boilerplate questions" in WRITEUP
    # "3 of 5" and "one" count questions only if each has a single evidence quote
    assert set(quotes) <= {1, 2}
    assert all(
        len(r["evidence"]) == 1
        for r in rows
        if r["category"] in {"section", "repeated boilerplate"}
    )
