#!/usr/bin/env python3
"""Own a live Blender 4.5 LTS session and expose `mcp-for-blender` over clean stdio.

Cross-platform adaptation of PrevisWorld's `clay-blender-mcp` bridge:
  - Reserves a unique ephemeral localhost TCP port per MCP client session.
  - Launches Blender 4.5 LTS (directly on macOS Metal, or under `xvfb-run -a` on Linux headless).
  - Loads `harness/clay_blender_startup.py` + `.bin/clay-mcp/addon.py` with external asset libraries disabled.
  - Waits for the Blender MCP socket to accept connections, then execs/bridges `mcp-for-blender` on stdio.
  - Cleanly terminates both the MCP server and owned Blender process group on exit.
"""

from __future__ import annotations

import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_blender_bin(env: dict[str, str]) -> str:
    for cand in (
        env.get("BLENDER_BIN", ""),
        env.get("XM_BLENDER_BIN", ""),
        str(REPO_ROOT / ".bin" / "Blender.app" / "Contents" / "MacOS" / "Blender"),
        str(REPO_ROOT / ".bin" / "blender" / "blender"),
        "/Applications/Blender.app/Contents/MacOS/Blender",
        shutil.which("blender") or "",
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise RuntimeError("Blender binary not found for clay-blender-mcp.")


def main() -> int:
    env = os.environ.copy()
    env["BLENDERMCP_NO_UPDATE_CHECK"] = "1"
    env["BLENDER_MCP_DISABLE_TELEMETRY"] = "1"

    blender_bin = _resolve_blender_bin(env)
    addon_path = env.get("BLENDER_MCP_ADDON_PATH") or str(REPO_ROOT / ".bin" / "clay-mcp" / "addon.py")
    mcp_cmd = env.get("CLAY_MCP_COMMAND") or str(REPO_ROOT / ".bin" / "clay-mcp" / "bin" / "mcp-for-blender")
    startup_py = str(Path(__file__).resolve().with_name("clay_blender_startup.py"))

    if not os.path.isfile(addon_path):
        raise RuntimeError(f"Blender MCP addon.py not found at {addon_path}")
    if not os.path.isfile(mcp_cmd):
        raise RuntimeError(f"mcp-for-blender binary not found at {mcp_cmd}")

    # Reserve a dedicated localhost port so parallel trials never collide
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]

    env.update(
        BLENDER_BIN=blender_bin,
        BLENDER_MCP_ADDON_PATH=addon_path,
        BLENDER_HOST="127.0.0.1",
        BLENDER_PORT=str(port),
    )

    default_log = Path(tempfile.gettempdir()) / f"clay-blender-mcp-{os.getpid()}.log"
    log_path = Path(env.get("CLAY_BLENDER_LOG", str(default_log)))
    log_path.parent.mkdir(parents=True, exist_ok=True)

    blender_cmd = [
        blender_bin,
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        startup_py,
    ]

    xvfb = None
    blender = None
    server = None

    def interrupted(signum: int, _frame) -> None:
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupted)

    try:
        with log_path.open("a", encoding="utf-8") as stream:
            if platform.system() == "Linux" and not env.get("DISPLAY") and shutil.which("Xvfb"):
                display_num = 90 + (os.getpid() % 100)
                while Path(f"/tmp/.X{display_num}-lock").exists() or Path(f"/tmp/.X11-unix/X{display_num}").exists():
                    display_num += 1
                xvfb = subprocess.Popen(
                    ["Xvfb", f":{display_num}", "-screen", "0", "1280x800x24", "-nolisten", "tcp"],
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                env["DISPLAY"] = f":{display_num}"
                for _ in range(40):
                    if Path(f"/tmp/.X11-unix/X{display_num}").exists():
                        break
                    time.sleep(0.1)
            elif platform.system() == "Linux" and not env.get("DISPLAY") and shutil.which("xvfb-run"):
                blender_cmd = ["xvfb-run", "-a", *blender_cmd]

            blender = subprocess.Popen(
                blender_cmd,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            deadline = time.monotonic() + float(env.get("CLAY_MCP_STARTUP_TIMEOUT", "120"))
            while True:
                if blender.poll() is not None:
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-800:]
                    raise RuntimeError(f"Blender exited during startup (code {blender.returncode}); log={log_path}:\n{tail}")
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                        break
                except OSError:
                    if time.monotonic() >= deadline:
                        tail = log_path.read_text(encoding="utf-8", errors="replace")[-800:]
                        raise RuntimeError(f"Blender MCP startup timed out; log={log_path}:\n{tail}")
                    time.sleep(0.2)

            # Bridge stdin/stdout cleanly to the MCP stdio client
            server = subprocess.Popen(
                [mcp_cmd],
                env=env,
                stdin=sys.stdin,
                stdout=sys.stdout,
                stderr=sys.stderr,
                start_new_session=True,
            )
            return server.wait()
    finally:
        for process in (server, blender, xvfb):
            if process is None:
                continue
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError) as error:
        print(f"XM-World clay-blender-mcp: {error}", file=sys.stderr)
        raise SystemExit(1)
