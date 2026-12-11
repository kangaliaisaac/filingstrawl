"""The committed snapshot and the real question set: the eval's checks that need no
network and no key. A missing snapshot fails them (evals/build_snapshot.py makes it)."""

import json
from pathlib import Path
from typing import Any

import pytest

from filingstrawl.scoring import (
    UNANSWERABLE,
    load_questions,
    locate_evidence,
    summarise,
)
from filingstrawl.snapshot import Snapshot, evaluate_snapshot, load_snapshot

EVALS = Path(__file__).parent.parent / "evals"
SNAPSHOT = EVALS / "snapshot"


@pytest.fixture(scope="module")
def snap() -> Snapshot:
    return load_snapshot(SNAPSHOT)  # builds the groups: about ten seconds, so once


def test_the_snapshot_loads_with_a_vector_for_every_chunk_and_every_question(
    snap: Snapshot,
) -> None:
    # loading fails on a missing vector or another extractor version
    questions = load_questions(EVALS / "questions.jsonl")
    served = snap.embedder.embed([q.text for q in questions], "query")
    assert len(served) == 60
    assert len(snap.index.filings) == 42


def test_every_evidence_quote_is_found_exactly_once_in_the_snapshot(
    snap: Snapshot,
) -> None:
    questions = load_questions(EVALS / "questions.jsonl")
    spans = [s for q in questions for s in locate_evidence(q, snap.texts)]
    assert len(spans) == 57
    assert all(s.end > s.start for s in spans)


CONFIGURATIONS = {
    "bm25": (False, False),
    "fused": (True, False),
    "bm25_collapsed": (False, True),
    "fused_collapsed": (True, True),
}


@pytest.mark.parametrize("name", CONFIGURATIONS)
def test_the_dev_and_test_questions_score_as_recorded_with_perfect_citations(
    name: str, snap: Snapshot
) -> None:
    embeddings, collapse = CONFIGURATIONS[name]
    questions = load_questions(EVALS / "questions.jsonl")
    scores = evaluate_snapshot(
        snap, questions, embeddings=embeddings, collapse=collapse
    )

    assert len(scores) == 56  # the four unanswerable questions are left out
    assert {s.id for s in scores}.isdisjoint(
        q.id for q in questions if q.category == UNANSWERABLE
    )
    assert all(s.metrics.citation_correctness == 1.0 for s in scores)
    recorded = json.loads((EVALS / "scores.json").read_text())
    for split in ("dev", "test"):
        mine = summarise([s for s in scores if s.split == split])
        assert _flat(mine) == pytest.approx(_flat(recorded[name][split])), (
            "evals/scores.json is stale: run evals/score.py"
        )


def _flat(report: dict[str, Any], prefix: str = "") -> dict[str, float]:
    """A nested report as one flat map, so `approx` can compare it."""
    flat: dict[str, float] = {}
    for key, value in report.items():
        if isinstance(value, dict):
            flat.update(_flat(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat
