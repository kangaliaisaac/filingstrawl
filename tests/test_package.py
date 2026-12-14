import tomllib
from pathlib import Path

import filingstrawl


def test_package_imports() -> None:
    assert filingstrawl.__doc__


def test_the_release_is_named_in_the_changelog_and_the_install_line() -> None:
    root = Path(__file__).parent.parent
    version = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    assert f"## {version}\n" in (root / "CHANGELOG.md").read_text()
    assert f"filingstrawl@v{version}" in (root / "README.md").read_text()
