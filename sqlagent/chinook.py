"""Download the Chinook sample database: a second database the agent was never tuned on.

    python -m sqlagent.chinook        # writes data/chinook.db

Chinook (a digital music store: artists, albums, tracks, customers, invoices) is by Luis Rocha,
https://github.com/lerocha/chinook-database, under an MIT-style license. The file isn't committed to
this repository; this script fetches one fixed release and checks its SHA-256, so every run of the
Chinook benchmark uses the same bytes.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

from .sample_db import DEFAULT_DB

URL = "https://github.com/lerocha/chinook-database/releases/download/v1.4.5/Chinook_Sqlite.sqlite"
SHA256 = "bdf635be69850bd3be09c9a2dbeef7ddfb80036bd3ef3381383cd03b61e4a61a"
CHINOOK_DB = DEFAULT_DB.parent / "chinook.db"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download(path: Path = CHINOOK_DB, url: str = URL) -> Path:
    """Download Chinook to `path`, refusing any file whose checksum isn't the expected one."""
    if path.exists() and sha256(path.read_bytes()) == SHA256:
        return path
    with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 (fixed https URL)
        data = response.read()
    if sha256(data) != SHA256:
        raise ValueError(f"Checksum mismatch for {url}: got {sha256(data)}, expected {SHA256}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


if __name__ == "__main__":
    print(f"Chinook database ready: {download()}")
    sys.exit(0)
