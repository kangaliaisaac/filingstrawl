"""Writing a file so that a reader sees the old content or the new, never half."""

import tempfile
from pathlib import Path

# Not the umask, deliberately: these are public filings and derived index files,
# meant to be readable, and a temporary file's private mode must not carry over.
READABLE = 0o644


def write_atomically(path: Path, data: bytes) -> None:
    """Write through a uniquely named temporary file in the same folder, then rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(  # noqa: SIM115 - closed below
        dir=path.parent, suffix=".part", delete=False
    )
    partial = Path(handle.name)
    try:
        with handle:
            handle.write(data)
        partial.chmod(READABLE)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
