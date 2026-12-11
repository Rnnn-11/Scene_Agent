#!/usr/bin/env bash
# Offline-capable environment bootstrap strictly confined to Agent_tryout/Xiaomi-World.
# Uses only project-local directories (.bin/, .venv/) and Xiaomi's internal PyPI mirror.
# Does NOT touch system directories or run OS-level package managers.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
ARCHIVES_DIR="${REPO_DIR}/.bin_archives"
PYPI_INDEX="https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple"

mkdir -p "${REPO_DIR}/.bin"

echo "=== [1/4] Preparing standalone Python 3.12.16 inside .bin/python312 ==="
if [ ! -x "${REPO_DIR}/.bin/python312/bin/python3" ]; then
  mkdir -p "${REPO_DIR}/.bin/python312"
  tar -xzf "${ARCHIVES_DIR}/cpython-3.12.16-linux-x86_64.tar.gz" -C "${REPO_DIR}/.bin/python312" --strip-components=1
fi
"${REPO_DIR}/.bin/python312/bin/python3" --version

echo "=== [2/4] Preparing Blender 4.5.17 LTS inside .bin/blender ==="
if [ ! -x "${REPO_DIR}/.bin/blender/blender" ]; then
  mkdir -p "${REPO_DIR}/.bin/blender"
  tar -xJf "${ARCHIVES_DIR}/blender-4.5.17-linux-x64.tar.xz" -C "${REPO_DIR}/.bin/blender" --strip-components=1
fi
"${REPO_DIR}/.bin/blender/blender" --version | head -n 2

echo "=== [3/4] Installing Python 3.12 .venv + Stirrup via Xiaomi PyPI mirror ==="
export UV_DEFAULT_INDEX="${PYPI_INDEX}"
if [ ! -x "${REPO_DIR}/.venv/bin/python" ]; then
  uv venv --python "${REPO_DIR}/.bin/python312/bin/python3" "${REPO_DIR}/.venv"
fi
uv pip install --python "${REPO_DIR}/.venv/bin/python" \
  playwright pyyaml imageio-ffmpeg numpy pillow python-dotenv httpx openai anthropic \
  rich pydantic tenacity anyio filetype json-schema-to-pydantic moviepy trafilatura
uv pip install --python "${REPO_DIR}/.venv/bin/python" --no-deps -e "${REPO_DIR}/third_party/Stirrup"

echo "=== [4/4] Installing clay-mcp inside .bin/clay-mcp ==="
if [ ! -x "${REPO_DIR}/.bin/clay-mcp/bin/mcp-for-blender" ]; then
  uv venv --python "${REPO_DIR}/.bin/python312/bin/python3" "${REPO_DIR}/.bin/clay-mcp"
  uv pip install --python "${REPO_DIR}/.bin/clay-mcp/bin/python" mcp-for-blender
fi
if [ -f "${ARCHIVES_DIR}/clay_mcp_addon.py" ]; then
  cp -f "${ARCHIVES_DIR}/clay_mcp_addon.py" "${REPO_DIR}/.bin/clay-mcp/addon.py"
fi

if [ ! -x "${REPO_DIR}/.bin/node/bin/codex" ] && [ -f "${ARCHIVES_DIR}/xm_native_clis_linux_x64.tar.gz" ]; then
  echo "=== [5/5] Extracting Linux x64 Node + Codex + Claude Code into .bin/node ==="
  mkdir -p "${REPO_DIR}/.bin/node"
  tar -xzf "${ARCHIVES_DIR}/xm_native_clis_linux_x64.tar.gz" -C "${REPO_DIR}/.bin/node"
fi

echo ""
echo "Agent_tryout-local GPU node environment ready!"
echo "  Python:  $(${REPO_DIR}/.venv/bin/python --version)"
echo "  Blender: $(${REPO_DIR}/.bin/blender/blender --version | head -n 1)"
echo "  ClayMCP: ${REPO_DIR}/.bin/clay-mcp/bin/mcp-for-blender"
[ -x "${REPO_DIR}/.bin/node/bin/codex" ] && echo "  Codex:   $(PATH="${REPO_DIR}/.bin/node/bin:$PATH" "${REPO_DIR}/.bin/node/bin/codex" --version)"
[ -x "${REPO_DIR}/.bin/node/bin/claude" ] && echo "  Claude:  $(${REPO_DIR}/.bin/node/bin/claude --version)"
