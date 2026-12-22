#!/usr/bin/env bash
# Run from the repository root. Backport only the selected fixes into a private
# copy of a matching runtime. Never replace a checkout used by another process.
set -euo pipefail
umask 077
if [[ $# -lt 5 || ( $1 != check && $1 != resume ) ]]; then
    echo "Usage: retry_inspection.sh check|resume RUN TIMEOUT_FIX IMAGE_FIX BASE [BASE ...]" >&2
    exit 2
fi
action=$1 run=$2 timeout_fix=$3 image_fix=$4
shift 4
[[ "$run" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
export C3D_PYTHON="${C3D_PYTHON:-$PWD/CoWorld/.venv/bin/python}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TMPDIR=/tmp
for rev in "$timeout_fix" "$image_fix" "$@"; do
    [[ "$rev" =~ ^[a-fA-F0-9]{7,40}$ ]] || exit 2
    git cat-file -e "$rev^{commit}"
done
for base in "$@"; do
    snapshot=$(mktemp -d /tmp/cw-inspect.XXXXXXXX)
    git archive "$base" CoWorld/src CoWorld/runtime CoWorld/configs | tar -xC "$snapshot"
    ln -s "$PWD/CoWorld/vendor" "$snapshot/CoWorld/vendor"
    if ! git merge-base --is-ancestor "$image_fix" "$base"; then
        git diff "$image_fix^" "$image_fix" -- CoWorld/src/coworld/v5/pipeline.py |
            (cd "$snapshot" && git apply -)
    fi
    # Timeout recovery spans multiple commits. Pin the whole adapter while
    # leaving the checkpoint's Blender workers and prompt templates untouched.
    if ! git merge-base --is-ancestor "$timeout_fix" "$base"; then
        adapter=CoWorld/src/coworld/adapters/codex.py
        git show "$timeout_fix:$adapter" > "$snapshot/$adapter"
    fi
    export PYTHONPATH="$snapshot/CoWorld/src"
    if ! (cd CoWorld && "$C3D_PYTHON" -m coworld.cli --config configs/v5-xiaomi.yaml generate \
        --v5 --backend blender --run "$run" --resume --prepare-only >/dev/null); then
        continue
    fi
    echo "Matched $base $snapshot"
    cd CoWorld
    key=$("$C3D_PYTHON" - "$run" <<'PY'
import sqlite3
import sys
from coworld.adapters.codex import _inspection_timed_out
from coworld.workspace import read, runpath

run = runpath(sys.argv[1])
state = read(run / 'v5-state.json')
error = state.get('error') or ''
if state['status'] != 'blocked' or not error.startswith('TimeoutExpired:'):
    raise SystemExit('Expected a blocked checkpoint with a timeout')
logs = [p.parent for p in (run / 'calls/v5_inspect').rglob('pending.json')
        if str(p.parent / 'out.json') in error]
if len(logs) != 1 or logs[0].name == 'timeout-retry':
    raise SystemExit('Expected one original timed-out inspection')
log = logs[0]
key = read(log / 'pending.json')['key']
with sqlite3.connect((run / 'ledger.sqlite').as_uri() + '?mode=ro', uri=True) as db:
    row = db.execute('SELECT status FROM agent_calls WHERE key=?', (key,)).fetchone()
if row != ('uncertain',) or not _inspection_timed_out(log, key):
    raise SystemExit(f'Check incomplete or potentially completed invocation before retrying: {log}')
print(key)
PY
)
    export COWORLD_RETRY_INSPECT_KEY="$key"
    echo "Verified timed-out inspection for $run"
    if [[ "$action" == check ]]; then exit 0; fi
    exec "$C3D_PYTHON" -u ../experiments/v5-xiaomi/launcher.py resume --run "$run"
done
echo "No matching runtime for $run" >&2
exit 1
