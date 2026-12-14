"""The scores table of the README and the write-up, which tests check against
evals/scores.json."""

from collections.abc import Mapping
from typing import Any


def scores_table(report: Mapping[str, Any]) -> str:
    """Every configuration's `dev` and `test` scores as the markdown table the README
    shows, so a test can check the README against `evals/scores.json`."""
    head = [
        "| configuration | dev recall@5 | dev recall@10 | dev precision@5 | dev MRR "
        "| test recall@10 | test precision@5 | dev duplicate rate@10 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    rows = []
    for name, splits in report.items():
        dev, test = splits["dev"]["overall"], splits["test"]["overall"]
        cells = (
            dev["recall_5"],
            dev["recall_10"],
            dev["precision_5"],
            dev["mrr"],
            test["recall_10"],
            test["precision_5"],
            dev["duplicate_rate_10"],
        )
        rows.append(f"| {name} | " + " | ".join(f"{c:.3f}" for c in cells) + " |")
    return "\n".join([*head, *rows])
