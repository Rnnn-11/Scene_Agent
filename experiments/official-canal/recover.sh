#!/usr/bin/env bash
# Run a diagnostic fork of a blocked Xiaomi pilot. Pass --live to allow repair and review calls.
set -euo pipefail
umask 077
unset TMPDIR

tools_dir="$(cd "$(dirname "$0")" && pwd)"
if [[ ${1:-} == --continue-v3 || ${1:-} == --v4-freeze || ${1:-} == --v4-pair ]]; then
  # Do not execute cached tools from another user's /tmp directory.
  for folder in /tmp/coworld-smoke.8oVN2H /tmp/coworld-render.RK9u3Q /tmp/coworld-judge.LFfvJB6K; do
    if [[ -L "$folder" || ( -e "$folder" && ! -O "$folder" ) ]]; then
      echo "Untrusted local cache: $folder" >&2
      exit 1
    fi
  done
  export C3D_PYTHON="${C3D_PYTHON:-/tmp/coworld-smoke.8oVN2H/venv/bin/python}"
  if [[ -f /tmp/coworld-render.RK9u3Q/harness/runtime_js/probe_scene.mjs ]]; then
    export C3D_RUNTIME_JS="${C3D_RUNTIME_JS:-/tmp/coworld-render.RK9u3Q/harness/runtime_js}"
  fi
  if [[ -x /tmp/coworld-judge.LFfvJB6K/browser/chrome ]]; then
    export PUPPETEER_EXECUTABLE_PATH="${PUPPETEER_EXECUTABLE_PATH:-/tmp/coworld-judge.LFfvJB6K/browser/chrome}"
  fi
fi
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

if [[ ${1:-} == --v4-freeze ]]; then
  shift
  legacy="${XIAOMI_RUNTIME_ROOT:-$PWD/../../Agent_tryout}"
  export MIFY_CODEX_BIN="${MIFY_CODEX_BIN:-$legacy/Xiaomi-World/.bin/node/bin/codex}"
  export PATH="$tools_dir/serial:$(dirname "$MIFY_CODEX_BIN"):$PATH"
  "$C3D_PYTHON" -u "$tools_dir/prepare.py" --v4 "$@"
  exit 0
fi

if [[ "${1:-}" == --inspect-coverage ]]; then
  shift
  legacy="${XIAOMI_RUNTIME_ROOT:-$PWD/../../Agent_tryout}"
  export PATH="$(dirname "${MIFY_CODEX_BIN:-$legacy/Xiaomi-World/.bin/node/bin/codex}"):$PATH"
  prepare_browser
  "$C3D_PYTHON" -m coworld.cli inspect-coverage "$@"
  exit 0
fi

for arg in "$@"; do
  if [[ "$arg" == --live || "$arg" == --browser-check || "$arg" == --native-check || "$arg" == --native-clean || "$arg" == --resume-judge ]]; then
    legacy="${XIAOMI_RUNTIME_ROOT:-$PWD/../../Agent_tryout}"
    export MIFY_CODEX_BIN="${MIFY_CODEX_BIN:-$legacy/Xiaomi-World/.bin/node/bin/codex}"
    export PATH="$tools_dir/bin:$(dirname "$MIFY_CODEX_BIN"):$PATH"
    if [[ "$arg" != --native-check && "$*" != --native-clean && "$*" != --resume-judge ]]; then prepare_browser; fi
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

if [[ ${1:-} == --v4-pair ]]; then
  shift
  export PATH="$tools_dir/serial:$PATH"
  export COWORLD_NATIVE_SERIAL=1
  "$C3D_PYTHON" -u -m coworld.cli run-pairs "$@"
  exit 0
fi

if [[ ${1:-} == --continue-v3 ]]; then
  shift
  export PATH="$tools_dir/serial:$PATH"
  export COWORLD_NATIVE_SERIAL=1
  "$C3D_PYTHON" -u "$tools_dir/continue_v3.py" "$@"
  exit 0
fi

case "$*" in
  "--resume-judge"|"--resume-judge --live"|"--followup --live"|"--native-check"|"--native-repair --live"|"--native-clean"|"--native-clean --live"|"--native-clean --pair --live"|"--evidence-pair --live"|"--evidence-repair --live")
    stage="$(mktemp -d /tmp/canal-followup.XXXXXXXX)"
    echo "Frozen checkout $stage"
    git -C .. archive 8539e34b18ef49a70337ea535aa58c153ff8bcc3 -- CoWorld | tar -x -C "$stage"
    ln -s "$PWD/vendor" "$stage/CoWorld/vendor"
    ln -s "$PWD/runs" "$stage/CoWorld/runs"
    if [[ "$1" == --native-clean || "$1" == --evidence-* || "$1" == --resume-judge ]]; then
      export CANAL_ADAPTER_COMMIT="$(git -C .. rev-parse HEAD)"
      if [[ "$1" == --resume-judge ]]; then
        # Keep the exact code that produced the submitted scene and rating packet.
        export CANAL_ADAPTER_COMMIT=3c3a7e484665eb585b8509bda14c2d19c31114ee
        git -C .. archive HEAD -- experiments/official-canal/resume_judge.py | tar -x -C "$stage"
      fi
      git -C .. archive "$CANAL_ADAPTER_COMMIT" -- \
        CoWorld/runtime/benchmark/native_runner.py CoWorld/src/coworld/comparison_run.py \
        CoWorld/src/coworld/temporal.py CoWorld/runtime/capture/{browser,trajectory}.mjs \
        experiments/official-canal/{serial/codex,bin/codex,clean_native.py,followup.py} \
        | tar -x -C "$stage"
      tools_dir="$stage/experiments/official-canal"
      export PATH="$tools_dir/serial:$PATH"
      export COWORLD_NATIVE_SERIAL=1
    elif [[ "$1" != --followup ]]; then
      # Use the same evaluator as the original pilot. Only the diagnostic
      # launcher and its credential adapter come from the updated checkout.
      for item in runtime/benchmark/{native_runner,repair_workspace}.py src/coworld/comparison_run.py; do
        cp "$item" "$stage/CoWorld/$item"
      done
    fi
    cd "$stage/CoWorld"
    export PYTHONPATH="$PWD/src"
    if [[ "$1" == --resume-judge ]]; then
      shift
      "$C3D_PYTHON" -u "$tools_dir/resume_judge.py" "$@"
    elif [[ "$1" == --native-clean || "$1" == --evidence-* ]]; then
      "$C3D_PYTHON" -u "$tools_dir/clean_native.py" "$@"
    elif [[ "$1" == --followup ]]; then
      "$C3D_PYTHON" -u "$tools_dir/followup.py" --live
    else
      shift
      "$C3D_PYTHON" -u "$tools_dir/repair_native.py" "$@"
    fi
    ;;
  *) "$C3D_PYTHON" -u "$tools_dir/recover_timeout.py" "$@" ;;
esac
