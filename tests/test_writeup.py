"""The write-up is checked: its table is the eval's, and every score in its prose is
one the eval produced."""

import json
import re
from pathlib import Path

from filingstrawl.gate import scores_table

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
