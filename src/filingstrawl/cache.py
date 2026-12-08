"""Where fetched documents are kept, so none is fetched twice."""

import re
from pathlib import Path
from typing import Protocol

# Names come from the network: only plain file names under one accession folder.
SAFE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.(htm|html|txt)")
SAFE_ACCESSION = re.compile(r"[0-9]{10}-[0-9]{2}-[0-9]{6}")


class UnsafeNameError(ValueError):
    """An accession or document name that could leave the cache folder."""


class DocumentCache(Protocol):
    def get(self, accession: str, name: str) -> bytes | None: ...

    def put(self, accession: str, name: str, data: bytes) -> None: ...


def check_name(accession: str, name: str) -> None:
    if not SAFE_ACCESSION.fullmatch(accession) or not SAFE_NAME.fullmatch(name):
        msg = f"refusing to cache {accession!r} / {name!r}: not a plain document name"
        raise UnsafeNameError(msg)


class MemoryCache:
    def __init__(self) -> None:
        self._documents: dict[tuple[str, str], bytes] = {}

    def get(self, accession: str, name: str) -> bytes | None:
        check_name(accession, name)
        return self._documents.get((accession, name))

    def put(self, accession: str, name: str, data: bytes) -> None:
        check_name(accession, name)
        self._documents[(accession, name)] = data


class DiskCache:
    """Documents under `<root>/documents/<accession>/<name>`; never committed."""

    def __init__(self, root: Path) -> None:
        self._root = root / "documents"

    def get(self, accession: str, name: str) -> bytes | None:
        check_name(accession, name)
        path = self._root / accession / name
        return path.read_bytes() if path.is_file() else None

    def put(self, accession: str, name: str, data: bytes) -> None:
        check_name(accession, name)
        path = self._root / accession / name
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        partial.write_bytes(data)
        partial.replace(path)
