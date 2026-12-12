"""Integrity checks for the published checkpoint. No ML imports or inference."""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent / "models" / "best.pt"
REVISION = "67f6ef787f726bc874b35a96541c6b61732f699d"
MODEL_URL = f"https://huggingface.co/DefendIntelligence/vessel-detection/resolve/{REVISION}/models/best.pt"
EXPECTED_BYTES = 22550346
EXPECTED_SHA256 = "db4ddd5e9603d31051dcee57a8f035180cedd30834a41da44619d8c020695cf9"


def verify(path: Path) -> None:
    if path.is_symlink() or not path.is_file() or path.stat().st_size != EXPECTED_BYTES:
        raise ValueError(f"Missing or unexpected checkpoint at {path}. See README.md.")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != EXPECTED_SHA256:
        raise ValueError(
            f"SHA-256 mismatch for {path}. Leave this checkpoint unloaded."
        )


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
