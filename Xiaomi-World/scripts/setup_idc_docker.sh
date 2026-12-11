#!/usr/bin/env bash
# One-click environment bootstrap inside your IDC Docker container (`docker exec -it kj bash`).
# Sets up Python 3.12 via uv, installs Stirrup + Playwright + headless Chromium,
# probes all Mify IDC models, and verifies headless WebGL multi-condition rendering!

set -euo pipefail

cd "$(dirname "$0")/.."
echo "=== [1/4] Checking / installing uv package manager ==="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "=== [2/4] Creating Python 3.12 virtualenv & installing Stirrup + Playwright ==="
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
  -e ./third_party/Stirrup \
  playwright pyyaml imageio-ffmpeg numpy pillow python-dotenv

echo "=== [3/4] Installing headless Chromium, Linux GL/audio libs & CJK/Latin fonts ==="
if [ "$(id -u)" -eq 0 ]; then
  .venv/bin/python -m playwright install --with-deps chromium
  if command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y --no-install-recommends fonts-noto-cjk fonts-liberation fontconfig >/dev/null 2>&1 || true
  fi
else
  .venv/bin/python -m playwright install chromium
fi

echo "=== [4/4] Probing Mify IDC Gateway & Running Headless WebGL Smoke Check ==="
.venv/bin/python -m harness.probe_gateway
.venv/bin/python -m harness.capture_conditions \
  --scene-dir examples/pure_R2_oriental_courtyard \
  --output-dir outputs/idc_smoke_check \
  --profile 480p_16fps

echo ""
echo "Setup complete! Inside tmux, launch batch evaluation with:"
echo "  .venv/bin/python -m harness.run_batch --mode stirrup_fast --profiles 720p_24fps --concurrency 4"
