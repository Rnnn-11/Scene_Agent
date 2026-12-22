#!/usr/bin/env bash
# CoWorld's Xiaomi V5 entry point. Only start and resume can call Mify.
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../../CoWorld"
export PYTHONPATH="$PWD/src"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/tmp
python="${C3D_PYTHON:-/tmp/coworld-smoke.8oVN2H/venv/bin/python}"
[[ -x "$python" ]] || { echo "Set C3D_PYTHON to a working CoWorld Python 3.13" >&2; exit 1; }
exec "$python" -u "$here/launcher.py" "$@"
