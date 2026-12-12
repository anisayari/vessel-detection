"""Integrity checks for the published checkpoint. No ML imports or inference."""

from __future__ import annotations

import hashlib
import os
import stat
import tempfile
import urllib.request
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent / "models" / "best.pt"
REVISION = "67f6ef787f726bc874b35a96541c6b61732f699d"
MODEL_URL = f"https://huggingface.co/DefendIntelligence/vessel-detection/resolve/{REVISION}/models/best.pt"
EXPECTED_BYTES = 22550346
EXPECTED_SHA256 = "db4ddd5e9603d31051dcee57a8f035180cedd30834a41da44619d8c020695cf9"


def verify(path: Path) -> None:
    """Check a local regular file without retrieving, loading or modifying it."""
    try:
        before = path.lstat()
    except FileNotFoundError:
        raise ValueError("Local checkpoint is missing. See README.md.") from None
    if not stat.S_ISREG(before.st_mode):
        raise ValueError("Expected a regular file. Links and directories are unsupported.")
    if before.st_size != EXPECTED_BYTES:
        raise ValueError(f"Unexpected size ({before.st_size} bytes, expected {EXPECTED_BYTES}).")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        if not os.path.samestat(before, os.fstat(handle.fileno())):
            raise ValueError("Local file changed before verification. Retry the check.")
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    after = path.lstat()
    if (not os.path.samestat(before, after)
            or before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns):
        raise ValueError("Local file changed during verification. Retry the check.")
    if digest.hexdigest() != EXPECTED_SHA256:
        raise ValueError("SHA-256 mismatch. Leave this checkpoint unloaded.")


def ensure_model(path: Path = MODEL_PATH) -> None:
    """Never overwrite a different local model; discard incomplete transfers."""
    if path.is_symlink() or path.exists():
        verify(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with (
            urllib.request.urlopen(MODEL_URL, timeout=60) as response,
            tempfile.NamedTemporaryFile(
                dir=path.parent, suffix=".part", delete=False
            ) as handle,
        ):
            temporary = Path(handle.name)
            received = 0
            while chunk := response.read(1024 * 1024):
                received += len(chunk)
                if received > EXPECTED_BYTES:
                    raise ValueError("Checkpoint exceeds the published size.")
                handle.write(chunk)
        verify(temporary)
        # A concurrent local file must never be replaced, even after verification.
        try:
            os.link(temporary, path)
        except FileExistsError:
            verify(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
