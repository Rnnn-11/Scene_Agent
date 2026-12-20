#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
if [[ -r /tmp/coworld-env.sh ]]; then
    source /tmp/coworld-env.sh
fi
run="${COWORLD_CHECK_RUN:-$PWD/CoWorld/runs/solar-fresh-01}"
out="$run/acceptance"
: "${C3D_PYTHON:=$PWD/CoWorld/.venv/bin/python}"
case "${1:-start}" in
    start)
        mkdir -p "$out"
        nohup "$C3D_PYTHON" -u experiments/v5-xiaomi/check_remaining.py --run "$run" \
            </dev/null >>"$out/session.log" 2>&1 &
        pid=$!
        sleep 1
        if ! kill -0 "$pid" 2>/dev/null; then
            tail -20 "$out/session.log"
            wait "$pid"
        fi
        echo "PID $pid  Log $out/session.log"
        ;;
    status)
        "$C3D_PYTHON" - "$out/summary.json" <<'PY'
import sys, json
from pathlib import Path
path = Path(sys.argv[1])
if not path.exists():
    raise SystemExit(f"Summary unavailable, check {path.parent}/session.log")
for name, item in json.loads(path.read_text()).items():
    print(name.ljust(16), item['status'], 'reused' if item.get('reused') else '',
          item.get('seconds',''), item.get('error', ''))
PY
        ;;
    watch)
        tail -n 8 -F "$out/session.log" "$run/video/video-backend.log" "$out/e3/video/video-backend.log" \
            "$out/qwen.log" "$out/flux.log" "$out/da3.log" "$out/sam2.log" 2>/dev/null
        ;;
    *) echo 'Usage: remaining.sh [start|status|watch]' >&2; exit 2 ;;
esac
