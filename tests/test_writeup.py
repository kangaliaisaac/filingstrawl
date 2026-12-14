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


# (the claim's number as written, configuration, split, category or None, metric)
CLAIMS = [
    ("0.676", "bm25", "dev", None, "recall_10"),
    ("0.811", "fused", "dev", None, "recall_10"),
    ("0.649", "bm25", "dev", None, "recall_5"),
    ("0.730", "fused", "dev", None, "recall_5"),
    ("0.456", "bm25", "dev", None, "mrr"),
    ("0.558", "fused", "dev", None, "mrr"),
    ("0.789", "bm25", "test", None, "recall_10"),
    ("0.947", "fused", "test", None, "recall_10"),
    ("0.095", "bm25", "test", None, "precision_5"),
    ("0.147", "fused", "test", None, "precision_5"),
    ("0.000", "bm25", "dev", "section", "recall_10"),
    ("0.600", "fused", "dev", "section", "recall_10"),
    ("0.667", "bm25", "test", "section", "recall_10"),
    ("1.000", "fused", "test", "section", "recall_10"),
    ("0.714", "bm25", "dev", "figure", "recall_10"),
    ("0.857", "fused", "dev", "figure", "recall_10"),
    ("0.027", "fused", "dev", None, "duplicate_rate_10"),
    ("0.000", "fused_collapsed", "dev", None, "duplicate_rate_10"),
    ("0.151", "fused", "dev", None, "precision_5"),
    ("0.146", "fused_collapsed", "dev", None, "precision_5"),
    ("0.333", "fused", "dev", "repeated boilerplate", "recall_10"),
    ("0.333", "fused_collapsed", "dev", "repeated boilerplate", "recall_10"),
    ("0.133", "fused", "dev", "repeated boilerplate", "precision_5"),
    ("0.067", "fused_collapsed", "dev", "repeated boilerplate", "precision_5"),
]


@pytest.mark.parametrize(("quoted", "config", "split", "category", "metric"), CLAIMS)
def test_each_claim_is_the_metric_split_and_configuration_it_names(
    quoted: str, config: str, split: str, category: str | None, metric: str
) -> None:
    node = SCORES[config][split]
    node = node["overall"] if category is None else node["by_category"][category]

    assert f"{node[metric]:.3f}" == quoted
    assert quoted in WRITEUP


def test_the_counts_in_the_writeup_are_the_questions_and_filings_there_are() -> None:
    rows = [
        json.loads(line)
        for line in (ROOT / "evals" / "questions.jsonl").read_text().splitlines()
    ]
    by_split = Counter(r["split"] for r in rows if r["category"] != "unanswerable")
    by_category = Counter((r["category"], r["split"]) for r in rows)
    filings = len(json.loads((ROOT / "evals" / "corpus.json").read_text()))

    assert (
        f"{sum(by_split.values())} scored questions over {filings} filings" in WRITEUP
    )
    assert f"({by_category['section', 'dev']} questions, so 3 of them)" in WRITEUP
    assert f"({by_category['section', 'test']} questions, so one)" in WRITEUP
    assert f"({by_category['figure', 'dev']} questions)" in WRITEUP
    boilerplate = by_category["repeated boilerplate", "dev"]
    assert f"for the {boilerplate} repeated-boilerplate questions" in WRITEUP
    assert f'("{"repeated boilerplate"}" ({boilerplate} questions)' not in WRITEUP
