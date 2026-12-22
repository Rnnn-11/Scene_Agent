#!/usr/bin/env bash
# Separate from CoWorld. Only launch/start/resume can use Mify.
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../../CoWorld"
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=/tmp
python="${C3D_PYTHON:-/tmp/coworld-smoke.8oVN2H/venv/bin/python}"
if [[ "${1:-}" == launch ]]; then
    if (( $# != 1 )); then
        echo "Use start for a custom --case or --run" >&2
        exit 2
    fi
    mkdir -p runs
    log="$PWD/runs/native-blender-canal-01.log"
    nohup "$python" -u "$here/baseline.py" start >>"$log" 2>&1 </dev/null &
    pid=$!
    echo "Launcher PID $pid, log $log"
    sleep 1
    if ! kill -0 "$pid" 2>/dev/null; then
        tail -20 "$log"
        wait "$pid"
    fi
    exit 0
fi
exec "$python" -u "$here/baseline.py" "$@"
