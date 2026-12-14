"""Score the question set on the frozen snapshot: BM25 alone against BM25 with the
embeddings fused in, each with near-duplicates left in and collapsed, overall and by
category, for the `dev` and `test` questions.

    uv run python evals/score.py

It needs no network and no key (the vectors are in the snapshot). Writes
evals/scores.json and prints the `dev` numbers; `test` is reported and never used to
decide anything.

    uv run python evals/score.py --write-baseline

also writes evals/baseline.json, the numbers the CI gate holds `dev` to (filingstrawl
.gate). The baseline changes only in a pull request that says why.
"""

import json
import sys
from pathlib import Path

from score_tables import scores_table

from filingstrawl.gate import baseline_from
from filingstrawl.scoring import load_questions, summarise
from filingstrawl.snapshot import evaluate_snapshot, load_snapshot

HERE = Path(__file__).parent
# name: (embeddings fused in, near-duplicates collapsed)
CONFIGURATIONS = {
    "bm25": (False, False),
    "fused": (True, False),
    "bm25_collapsed": (False, True),
    "fused_collapsed": (True, True),
}


def main() -> None:
    snap = load_snapshot(HERE / "snapshot")
    questions = load_questions(HERE / "questions.jsonl")
    report: dict[str, dict[str, object]] = {}
    for name, (embeddings, collapse) in CONFIGURATIONS.items():
        scores = evaluate_snapshot(
            snap, questions, embeddings=embeddings, collapse=collapse
        )
        report[name] = {
            split: summarise([s for s in scores if s.split == split])
            for split in ("dev", "test")
        }
    (HERE / "scores.json").write_text(json.dumps(report, indent=1) + "\n")
    if "--write-baseline" in sys.argv[1:]:
        (HERE / "baseline.json").write_text(
            json.dumps(baseline_from(report), indent=1) + "\n"
        )
    columns = ("recall_5", "recall_10", "precision_5", "mrr", "duplicate_rate_10")
    print("dev questions".ljust(14) + "".join(f"{c:>22}" for c in columns))
    for name in CONFIGURATIONS:
        overall = report[name]["dev"]["overall"]  # type: ignore[index]
        print(name.ljust(14) + "".join(f"{overall[c]:22.3f}" for c in columns))
    print("\nREADME table:\n" + scores_table(report))


if __name__ == "__main__":
    main()
