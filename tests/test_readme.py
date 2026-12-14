"""The README is checked: its example runs and its numbers are the eval's."""

import contextlib
import io
import json
import re
from collections import Counter
from pathlib import Path

import pytest
from score_tables import scores_table

ROOT = Path(__file__).parent.parent
README = (ROOT / "README.md").read_text()


def fenced(marker: str, language: str) -> str:
    """The code block that follows an HTML comment marker in the README."""
    pattern = rf"<!-- {marker} -->\n```{language}\n(.*?)\n```"
    found = re.search(pattern, README, re.DOTALL)
    assert found, f"no ```{language} block follows <!-- {marker} --> in README.md"
    return found.group(1)


def test_the_readme_example_runs_and_prints_what_the_readme_shows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # offline by construction: the example reads the committed snapshot
    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        # the README is the one source of this code; exec runs exactly what it shows
        exec(compile(fenced("example", "python"), "README.md", "exec"), {})
    assert printed.getvalue().rstrip("\n") == fenced("example-output", "text")


def test_the_readme_numbers_are_the_ones_in_scores_json() -> None:
    scores = json.loads((ROOT / "evals" / "scores.json").read_text())
    shown = re.search(
        r"<!-- eval-numbers -->\n(.*?)\n<!-- end eval-numbers -->", README, re.DOTALL
    )
    assert shown, "README.md has no <!-- eval-numbers --> block"
    assert shown.group(1) == scores_table(scores), (
        "the README table differs from evals/scores.json; it should be:\n"
        + scores_table(scores)
    )


def test_the_readme_counts_are_the_question_set_and_the_corpus() -> None:
    questions = [
        json.loads(line)
        for line in (ROOT / "evals" / "questions.jsonl").read_text().splitlines()
    ]
    split = Counter(q["split"] for q in questions)
    unanswerable = sum(q["category"] == "unanswerable" for q in questions)
    scored = Counter(q["split"] for q in questions if q["category"] != "unanswerable")
    filings = len(json.loads((ROOT / "evals" / "corpus.json").read_text()))
    fused = json.loads((ROOT / "evals" / "scores.json").read_text())["fused_collapsed"]
    assert (fused["dev"]["questions"], fused["test"]["questions"]) == (
        scored["dev"],
        scored["test"],
    )
    for claim in (
        f"the {len(questions) - unanswerable} answerable questions of the "
        f"{len(questions)} labelled ones",
        f"(`dev` {scored['dev']}, `test` {scored['test']}; the {unanswerable} "
        "unanswerable ones",
        f"questions come from {filings} filings",
        f"{filings} real filings",
        f"{len(questions)} labelled questions, {split['dev']} for tuning and "
        f"{split['test']} held out",
    ):
        assert claim in README, claim
