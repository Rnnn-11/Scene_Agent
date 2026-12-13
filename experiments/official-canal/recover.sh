#!/usr/bin/env bash
# Run a diagnostic fork of a blocked Xiaomi pilot. Pass --live to allow repair and review calls.
set -euo pipefail
umask 077
unset TMPDIR

tools_dir="$(cd "$(dirname "$0")" && pwd)"
cd "$tools_dir/../../CoWorld"
export PYTHONPATH="$PWD/src"
export C3D_PYTHON="${C3D_PYTHON:-$PWD/.venv/bin/python}"
if [[ " $* " == *" --browser-check "* && $# != 1 ]]; then
  echo "Use --browser-check by itself." >&2
  exit 2
fi
if [[ "${1:-}" != --browser-check && ! -x "$C3D_PYTHON" ]]; then
  echo "Set C3D_PYTHON to the Python executable used by the garden smoke test." >&2
  exit 1
fi

prepare_browser() {
  export C3D_RUNTIME_JS="${C3D_RUNTIME_JS:-$PWD/vendor/3dcodeverse/harness/runtime_js}"
  if [[ ! -f "$C3D_RUNTIME_JS/probe_scene.mjs" ]]; then
    echo "Set C3D_RUNTIME_JS to the renderer used by the garden smoke test." >&2
    exit 1
  fi
  export C3D_RENDER_GPU=off C3D_BROWSER_REUSE=off
  export COWORLD_CHROME_TIMEOUT_MS="${COWORLD_CHROME_TIMEOUT_MS:-120000}"
  export C3D_CACHE_DIR="${C3D_CACHE_DIR:-$(mktemp -d /tmp/canal-cache.XXXXXXXX)}"
  export PUPPETEER_CACHE_DIR="${PUPPETEER_CACHE_DIR:-$legacy/3dcodeverse/.cache/puppeteer}"
  local libs="$legacy/3dcodeverse/.bin/chrome_libs" chrome
  # Keep the selected Chrome version. Avoid demand-paging its binary over
  # the shared mount on each launch, including native validation subprocesses.
  if [[ -z ${PUPPETEER_EXECUTABLE_PATH:-} && "$PUPPETEER_CACHE_DIR" == /mnt/* ]]; then
    PUPPETEER_CACHE_DIR="$(realpath -m "$PUPPETEER_CACHE_DIR")"
    chrome="$(node -p 'require(process.env.C3D_RUNTIME_JS + "/node_modules/puppeteer").executablePath()')"
    if [[ "$chrome" == "$PUPPETEER_CACHE_DIR"/chrome/*/chrome-linux64/chrome && -x "$chrome" ]]; then
      browser_tmp="$(mktemp -d /tmp/canal-chrome.XXXXXXXX)"
      trap 'rm -rf -- "$browser_tmp"' EXIT
      echo "Copying Chrome from $chrome to $browser_tmp for this process"
      cp -a -- "$(dirname "$chrome")" "$browser_tmp/browser"
      export PUPPETEER_EXECUTABLE_PATH="$browser_tmp/browser/chrome"
      if [[ -d "$libs" ]]; then
        cp -a -- "$libs" "$browser_tmp/libs"
        libs="$browser_tmp/libs"
      fi
    fi
  fi
  export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$libs"
  node "$tools_dir/check_browser.mjs"
}

for arg in "$@"; do
  if [[ "$arg" == --live || "$arg" == --browser-check ]]; then
    legacy="${XIAOMI_RUNTIME_ROOT:-$PWD/../../Agent_tryout}"
    export MIFY_CODEX_BIN="${MIFY_CODEX_BIN:-$legacy/Xiaomi-World/.bin/node/bin/codex}"
    export PATH="$tools_dir/bin:$(dirname "$MIFY_CODEX_BIN"):$PATH"
    prepare_browser
    if [[ "$arg" == --browser-check ]]; then exit 0; fi
    export MIFY_RESPONSES_BASE_URL="${MIFY_RESPONSES_BASE_URL:-http://model.mify.ai.srv/v1}"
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
    codex --version
    break
  fi
done

if [[ "$*" == "--followup --live" ]]; then
  stage="$(mktemp -d /tmp/canal-followup.XXXXXXXX)"
  echo "Frozen checkout $stage"
  git -C .. archive 8539e34b18ef49a70337ea535aa58c153ff8bcc3 -- CoWorld | tar -x -C "$stage"
  ln -s "$PWD/vendor" "$stage/CoWorld/vendor"
  ln -s "$PWD/runs" "$stage/CoWorld/runs"
  cd "$stage/CoWorld"
  export PYTHONPATH="$PWD/src"
  "$C3D_PYTHON" -u "$tools_dir/followup.py" --live
else
  "$C3D_PYTHON" -u "$tools_dir/recover_timeout.py" "$@"
fi
