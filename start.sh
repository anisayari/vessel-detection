#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "$0")" && pwd)"
if command -v python3 >/dev/null 2>&1; then
  exec python3 "$root/run_local.py" "$@"
else
  exec python "$root/run_local.py" "$@"
fi
