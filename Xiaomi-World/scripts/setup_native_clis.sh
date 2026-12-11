#!/usr/bin/env bash
# Install isolated Node 22.17.0 + @anthropic-ai/claude-code + @openai/codex into .bin/node/
# Works cleanly on both macOS arm64 and Linux x86_64 (IDC Docker) without touching system globals.

set -euo pipefail
cd "$(dirname "$0")/.."

NODE_VER="22.17.0"
OS="$(uname -s)"
ARCH="$(uname -m)"

if [ "$OS" = "Darwin" ] && [ "$ARCH" = "arm64" ]; then
  PKG="node-v${NODE_VER}-darwin-arm64.tar.gz"
elif [ "$OS" = "Darwin" ] && [ "$ARCH" = "x86_64" ]; then
  PKG="node-v${NODE_VER}-darwin-x64.tar.gz"
elif [ "$OS" = "Linux" ] && [ "$ARCH" = "x86_64" ]; then
  PKG="node-v${NODE_VER}-linux-x64.tar.gz"
elif [ "$OS" = "Linux" ] && [ "$ARCH" = "aarch64" ]; then
  PKG="node-v${NODE_VER}-linux-arm64.tar.gz"
else
  echo "Unsupported platform: $OS/$ARCH" >&2
  exit 1
fi

echo "=== [1/2] Installing Node v${NODE_VER} (${PKG}) into .bin/node ==="
mkdir -p .bin
curl -fsSL "https://nodejs.org/dist/v${NODE_VER}/${PKG}" -o "/tmp/${PKG}"
rm -rf .bin/node && mkdir -p .bin/node
tar -xzf "/tmp/${PKG}" --strip-components=1 -C .bin/node
rm -f "/tmp/${PKG}"

echo "=== [2/2] Installing @anthropic-ai/claude-code and @openai/codex ==="
export PATH="$PWD/.bin/node/bin:$PATH"
.bin/node/bin/npm install -g @anthropic-ai/claude-code @openai/codex

echo ""
echo "Installed isolated native CLIs:"
echo "  node:   $(.bin/node/bin/node --version)"
echo "  claude: $(.bin/node/bin/claude --version)"
echo "  codex:  $(.bin/node/bin/codex --version)"
echo ""
echo "Run PrevisWorld-style isolated native harness benchmarks with:"
echo "  .venv/bin/python -m harness.run_native_cli --harness claude-code --model claude-opus-5-5-high --cases R3_alpine_village"
echo "  .venv/bin/python -m harness.run_native_cli --harness codex --model gpt-6.2-astra-xhigh --reasoning-effort xhigh --cases R3_alpine_village"
