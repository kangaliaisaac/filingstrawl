"""The CI gate on `dev` (spec section 8): a worse retriever fails the build, `test`
gates nothing."""

import json
import os
from pathlib import Path
from typing import Any

import pytest

from filingstrawl.gate import (
    GATED,
    MARGIN,
    baseline_from,
    check_baseline,
    held_out_report,
)
from filingstrawl.scoring import load_questions, summarise
from filingstrawl.snapshot import Snapshot, evaluate_snapshot

EVALS = Path(__file__).parent.parent / "evals"
BASELINE = {"recall_10": 0.80, "precision_5": 0.15}


def report(
    recall_10: float = 0.80,
    precision_5: float = 0.15,
    citation: float = 1.0,
    test_recall_10: float = 0.0,
) -> dict[str, Any]:
    dev = {
        "recall_10": recall_10,
        "precision_5": precision_5,
        "citation_correctness": citation,
    }
    held_out = {
        "recall_5": 0.1,
        "recall_10": test_recall_10,
        "precision_5": 0.1,
        "mrr": 0.1,
        "duplicate_rate_10": 0.0,
    }
    return {GATED: {"dev": {"overall": dev}, "test": {"overall": held_out}}}


def test_a_report_at_the_baseline_passes() -> None:
    assert check_baseline(report(), BASELINE) == []


def test_a_gain_passes() -> None:
    assert check_baseline(report(recall_10=0.95, precision_5=0.4), BASELINE) == []


def test_a_fall_of_exactly_the_margin_passes() -> None:
    assert check_baseline(report(recall_10=0.80 - MARGIN), BASELINE) == []
    assert check_baseline(report(precision_5=0.15 - MARGIN), BASELINE) == []


def test_recall_more_than_the_margin_below_the_baseline_fails() -> None:
    failures = check_baseline(report(recall_10=0.779), BASELINE)
    assert len(failures) == 1
    assert "recall_10" in failures[0]


def test_precision_more_than_the_margin_below_the_baseline_fails() -> None:
    failures = check_baseline(report(precision_5=0.129), BASELINE)
    assert len(failures) == 1
    assert "precision_5" in failures[0]


def test_citation_correctness_below_one_fails_whatever_the_baseline_is() -> None:
    failures = check_baseline(report(citation=0.99), BASELINE)
    assert len(failures) == 1
    assert "citation_correctness" in failures[0]


def test_every_failure_is_reported() -> None:
    bad = report(recall_10=0.1, precision_5=0.0, citation=0.5)
    assert len(check_baseline(bad, BASELINE)) == 3


def test_the_test_split_gates_nothing_and_is_reported() -> None:
    assert check_baseline(report(test_recall_10=0.0), BASELINE) == []
    assert "| recall_10 | 0.000 |" in held_out_report(report(test_recall_10=0.0))


def test_the_baseline_is_made_from_a_report_and_reads_back() -> None:
    baseline = baseline_from(report(recall_10=0.81234, precision_5=0.14567))
    assert baseline["configuration"] == GATED
    assert baseline["recall_10"] == 0.8123
    assert baseline["precision_5"] == 0.1457
    assert (
        check_baseline(report(recall_10=0.81234, precision_5=0.14567), baseline) == []
    )


def test_the_committed_baseline_holds_for_the_real_snapshot(
    snap: Snapshot, capsys: pytest.CaptureFixture[str]
) -> None:
    questions = load_questions(EVALS / "questions.jsonl")
    scores = evaluate_snapshot(snap, questions, embeddings=True, collapse=True)
    fresh = {
        GATED: {
            split: summarise([s for s in scores if s.split == split])
            for split in ("dev", "test")
        }
    }
    baseline = json.loads((EVALS / "baseline.json").read_text())

    assert baseline["configuration"] == GATED
    assert check_baseline(fresh, baseline) == []

    text = held_out_report(fresh)
    with capsys.disabled():
        print("\n" + text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with Path(summary).open("a") as handle:
            handle.write(text + "\n")
