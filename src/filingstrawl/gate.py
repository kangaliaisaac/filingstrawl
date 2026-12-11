"""The CI gate on the retrieval eval (spec section 8, "In CI").

The shipped configuration, BM25 with embeddings and near-duplicates collapsed, is
scored on the `dev` questions and compared with the committed `evals/baseline.json`.
`test` is reported and gates nothing.
"""

from collections.abc import Mapping
from typing import Any

GATED = "fused_collapsed"
MARGIN = 0.02  # absolute: a score may fall this far below the baseline
GATED_METRICS = ("recall_10", "precision_5")
REPORTED_METRICS = ("recall_5", "recall_10", "precision_5", "mrr", "duplicate_rate_10")


def baseline_from(report: Mapping[str, Any]) -> dict[str, Any]:
    """The baseline a score report gives: the gated `dev` numbers."""
    overall = report[GATED]["dev"]["overall"]
    return {
        "configuration": GATED,
        "split": "dev",
        **{name: round(overall[name], 4) for name in GATED_METRICS},
    }


def check_baseline(report: Mapping[str, Any], baseline: Mapping[str, Any]) -> list[str]:
    """What fails the build: a `dev` score more than the margin below the baseline, or
    citation correctness below 1.0. An empty list means the gate passes."""
    overall = report[GATED]["dev"]["overall"]
    failures = []
    for name in GATED_METRICS:
        # rounded so a drop of exactly the margin is not failed by float noise
        if round(baseline[name] - overall[name], 6) > MARGIN:
            failures.append(
                f"dev {name} is {overall[name]:.3f}, more than {MARGIN} below "
                f"the baseline {baseline[name]:.3f}"
            )
    if overall["citation_correctness"] < 1.0:
        failures.append(
            f"dev citation_correctness is {overall['citation_correctness']:.3f}, "
            "below 1.0"
        )
    return failures


def held_out_report(report: Mapping[str, Any]) -> str:
    """The held-out `test` scores of the gated configuration, as a markdown table. It
    is printed on every run and decides nothing."""
    overall = report[GATED]["test"]["overall"]
    rows = [f"| {name} | {overall[name]:.3f} |" for name in REPORTED_METRICS]
    head = [f"`test` scores, {GATED} (reported, not gated)", ""]
    return "\n".join([*head, "| metric | score |", "|---|---|", *rows])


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
