#!/usr/bin/env bash
# Run a diagnostic fork of a blocked Xiaomi pilot. Pass --live to allow repair and review calls.
set -euo pipefail
umask 077
unset TMPDIR

tools_dir="$(cd "$(dirname "$0")" && pwd)"
cd "$tools_dir/../../CoWorld"
export PYTHONPATH="$PWD/src"
export C3D_PYTHON="${C3D_PYTHON:-$PWD/.venv/bin/python}"
if [[ ! -x "$C3D_PYTHON" ]]; then
  echo "Set C3D_PYTHON to the Python executable used by the garden smoke test." >&2
  exit 1
fi

for arg in "$@"; do
  if [[ "$arg" == --live ]]; then
    legacy="${XIAOMI_RUNTIME_ROOT:-$PWD/../../Agent_tryout}"
    export C3D_RUNTIME_JS="${C3D_RUNTIME_JS:-$PWD/vendor/3dcodeverse/harness/runtime_js}"
    export C3D_RENDER_GPU=off
    export C3D_BROWSER_REUSE=off
    export C3D_CACHE_DIR="${C3D_CACHE_DIR:-$(mktemp -d /tmp/canal-cache.XXXXXXXX)}"
    export MIFY_CODEX_BIN="${MIFY_CODEX_BIN:-$legacy/Xiaomi-World/.bin/node/bin/codex}"
    export MIFY_RESPONSES_BASE_URL="${MIFY_RESPONSES_BASE_URL:-http://model.mify.ai.srv/v1}"
    export PATH="$tools_dir/bin:$(dirname "$MIFY_CODEX_BIN"):$PATH"
    export PUPPETEER_CACHE_DIR="${PUPPETEER_CACHE_DIR:-$legacy/3dcodeverse/.cache/puppeteer}"
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$legacy/3dcodeverse/.bin/chrome_libs"
    if [[ -z ${XM_API_KEY:-} ]]; then
      for file in ../Xiaomi-World/api/api_key.txt "$legacy/Xiaomi-World/api/api_key.txt"; do
        if [[ -s "$file" ]]; then
          XM_API_KEY="$(tr -d '[:space:]' < "$file")"
          export XM_API_KEY
          break
        fi
      done
    fi
    : "${XM_API_KEY:?Missing Mify credential}"
    if [[ ! -f "$C3D_RUNTIME_JS/probe_scene.mjs" ]]; then
      echo "Set C3D_RUNTIME_JS to the renderer used by the garden smoke test." >&2
      exit 1
    fi
    codex --version
    break
  fi
done

exec "$C3D_PYTHON" -u "$tools_dir/recover_timeout.py" "$@"
