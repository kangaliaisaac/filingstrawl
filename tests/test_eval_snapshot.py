"""The committed snapshot and the real question set: the eval's checks that need no
network and no key. A missing snapshot fails them (evals/build_snapshot.py makes it)."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from filingstrawl.scoring import (
    UNANSWERABLE,
    load_questions,
    locate_evidence,
    mean_metrics,
)
from filingstrawl.snapshot import evaluate_snapshot, load_snapshot

EVALS = Path(__file__).parent.parent / "evals"
SNAPSHOT = EVALS / "snapshot"


def test_the_snapshot_loads_with_a_vector_for_every_chunk_and_every_question() -> None:
    snap = load_snapshot(
        SNAPSHOT
    )  # fails on a missing vector or another extractor version
    questions = load_questions(EVALS / "questions.jsonl")
    served = snap.embedder.embed([q.text for q in questions], "query")
    assert len(served) == 60
    assert len(snap.index.filings) == 42


def test_every_evidence_quote_is_found_exactly_once_in_the_snapshot() -> None:
    snap = load_snapshot(SNAPSHOT)
    questions = load_questions(EVALS / "questions.jsonl")
    spans = [s for q in questions for s in locate_evidence(q, snap.texts)]
    assert len(spans) == 57
    assert all(s.end > s.start for s in spans)


@pytest.mark.parametrize("embeddings", [False, True])
def test_the_dev_and_test_questions_score_with_perfect_citations(
    embeddings: bool,
) -> None:
    snap = load_snapshot(SNAPSHOT)
    questions = load_questions(EVALS / "questions.jsonl")
    scores = evaluate_snapshot(snap, questions, embeddings=embeddings)

    assert len(scores) == 56  # the four unanswerable questions are left out
    assert {s.id for s in scores}.isdisjoint(
        q.id for q in questions if q.category == UNANSWERABLE
    )
    assert all(s.metrics.citation_correctness == 1.0 for s in scores)
    recorded = json.loads((EVALS / "scores.json").read_text())
    name = "fused" if embeddings else "bm25"
    for split in ("dev", "test"):
        mine = [s for s in scores if s.split == split]
        assert asdict(mean_metrics(mine)) == pytest.approx(
            recorded[name][split]["overall"]
        ), "evals/scores.json is stale: run evals/score.py"
