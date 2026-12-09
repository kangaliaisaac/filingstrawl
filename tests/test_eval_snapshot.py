"""The committed snapshot and the real question set: the eval's checks that need no
network and no key. They run once evals/snapshot/ exists (evals/build_snapshot.py)."""

from pathlib import Path

import pytest

from filingstrawl.scoring import UNANSWERABLE, load_questions, locate_evidence
from filingstrawl.snapshot import evaluate_snapshot, load_snapshot

EVALS = Path(__file__).parent.parent / "evals"
SNAPSHOT = EVALS / "snapshot"

pytestmark = pytest.mark.skipif(
    not SNAPSHOT.exists(), reason="no snapshot yet: run evals/build_snapshot.py"
)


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
    assert all(0.0 <= s.metrics.recall_10 <= 1.0 for s in scores)
