#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PORT="${1:-8790}"
HOST="${XM_STUDIO_HOST:-127.0.0.1}"

if [ -x "$ROOT_DIR/.venv/bin/python" ]; then
  PY_BIN="$ROOT_DIR/.venv/bin/python"
elif [ -x "$ROOT_DIR/../3dcodeverse/.venv/bin/python" ]; then
  PY_BIN="$ROOT_DIR/../3dcodeverse/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY_BIN="python3"
else
  echo "Error: Python 3 (>= 3.9) not found."
  exit 1
fi

exec "$PY_BIN" -m studio.app --host "$HOST" --port "$PORT"
