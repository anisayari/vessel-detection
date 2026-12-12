from __future__ import annotations

import argparse
import os
import subprocess
import sys
import venv
from pathlib import Path

from model_file import MODEL_PATH, ensure_model, verify

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"


def _venv_python() -> Path:
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def _run(
    command: list[str | os.PathLike[str]], env: dict[str, str] | None = None
) -> None:
    printable = " ".join(str(part) for part in command)
    print(f"\n$ {printable}", flush=True)
    subprocess.check_call([str(part) for part in command], cwd=ROOT, env=env)


def _ensure_venv() -> Path:
    python_path = _venv_python()
    if not python_path.exists():
        print(f"Creating virtual environment: {VENV_DIR}", flush=True)
        venv.EnvBuilder(with_pip=True).create(VENV_DIR)
    return python_path


def _install_dependencies(python_path: Path) -> None:
    _run([python_path, "-m", "pip", "install", "--upgrade", "pip"])
    _run([python_path, "-m", "pip", "install", "-r", "requirements.txt"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Install and run the Vessel Detection Gradio demo locally."
    )
    parser.add_argument(
        "--skip-install",
        action="store_true",
        help="Do not install Python dependencies.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--download-only", action="store_true", help="Download the model and exit."
    )
    mode.add_argument(
        "--verify-only", action="store_true",
        help="Check the local file without downloading, installing or starting anything.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Gradio server host.")
    parser.add_argument("--port", type=int, default=7860, help="Gradio server port.")
    args = parser.parse_args()

    if args.verify_only:
        try:
            verify(MODEL_PATH)
        except ValueError as exc:
            parser.exit(1, f"Local check failed. {exc}\n")
        except OSError:
            parser.exit(1, "Local check failed. Check file access and retry.\n")
        print("Local file matches the published size and SHA-256.")
        return

    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        ensure_model()
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Checkpoint verification failed: {exc}\n")
    print(f"Verified checkpoint: {MODEL_PATH}", flush=True)
    if args.download_only:
        return

    if args.skip_install:
        python_path = (
            _venv_python() if _venv_python().exists() else Path(sys.executable)
        )
    else:
        python_path = _ensure_venv()
        _install_dependencies(python_path)
    env = os.environ.copy()
    env["GRADIO_SERVER_NAME"] = args.host
    env["GRADIO_SERVER_PORT"] = str(args.port)
    print(f"\nStarting Gradio at http://{args.host}:{args.port}", flush=True)
    _run([python_path, "app.py"], env=env)


if __name__ == "__main__":
    main()
