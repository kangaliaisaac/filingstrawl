from pathlib import Path

import pytest

from filingstrawl.snapshot import Snapshot, load_snapshot

EVALS = Path(__file__).parent.parent / "evals"


@pytest.fixture(scope="session")
def snap() -> Snapshot:
    return load_snapshot(EVALS / "snapshot")  # builds the groups: ten seconds, so once
