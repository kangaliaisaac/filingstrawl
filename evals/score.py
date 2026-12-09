"""Score the question set on the frozen snapshot: BM25 alone against BM25 with the
embeddings fused in, overall and by category, for the `dev` and `test` questions.

    uv run python evals/score.py

It needs no network and no key (the vectors are in the snapshot). Writes
evals/scores.json and prints the `dev` numbers; `test` is reported and never used to
decide anything.
"""

import json
from dataclasses import asdict
from pathlib import Path

from filingstrawl.scoring import QuestionScore, by_group, load_questions, mean_metrics
from filingstrawl.snapshot import evaluate_snapshot, load_snapshot

HERE = Path(__file__).parent
CONFIGURATIONS = {"bm25": False, "fused": True}


def summary(scores: list[QuestionScore]) -> dict[str, object]:
    return {
        "questions": len(scores),
        "overall": asdict(mean_metrics(scores)),
        "by_category": {
            name: asdict(metrics)
            for name, metrics in by_group(scores, lambda s: s.category).items()
        },
    }


def main() -> None:
    snap = load_snapshot(HERE / "snapshot")
    questions = load_questions(HERE / "questions.jsonl")
    report: dict[str, dict[str, object]] = {}
    for name, embeddings in CONFIGURATIONS.items():
        scores = evaluate_snapshot(snap, questions, embeddings=embeddings)
        report[name] = {
            split: summary([s for s in scores if s.split == split])
            for split in ("dev", "test")
        }
    (HERE / "scores.json").write_text(json.dumps(report, indent=1) + "\n")
    columns = ("recall_5", "recall_10", "precision_5", "mrr", "citation_correctness")
    print("dev questions".ljust(14) + "".join(f"{c:>22}" for c in columns))
    for name in CONFIGURATIONS:
        overall = report[name]["dev"]["overall"]  # type: ignore[index]
        print(name.ljust(14) + "".join(f"{overall[c]:22.3f}" for c in columns))


if __name__ == "__main__":
    main()
