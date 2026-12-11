"""Local static HTTP server mounting Three.js vendor build, EdenGolem assets, and scene directories.

Resolves:
  - /vendor/three.module.js  -> <repo>/vendor/three.module.js
  - /assets/...              -> <repo>/third_party/EdenLive/realtime/skills/edengolem/assets/...
  - /...                     -> <scene_dir>/...
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import http.server
import mimetypes
import socketserver
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
VENDOR_DIR = REPO_ROOT / "vendor"

mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")


class XMWorldRequestHandler(http.server.SimpleHTTPRequestHandler):
    """Static handler mapping /vendor/, /assets/, and scene root cleanly."""

    def __init__(self, *args: Any, scene_dir: Path, quiet: bool = True, **kwargs: Any) -> None:
        self._scene_dir = scene_dir.resolve()
        self._quiet = quiet
        super().__init__(*args, directory=str(self._scene_dir), **kwargs)

    def translate_path(self, path: str) -> str:
        clean = path.split("?", 1)[0].split("#", 1)[0]
        if clean in ("/vendor/three.module.js", "/vendor/three.core.js"):
            return str((VENDOR_DIR / "three" / "build" / clean.rsplit("/", 1)[-1]).resolve())
        if clean.startswith("/vendor/"):
            rel = clean[len("/vendor/") :].lstrip("/")
            return str((VENDOR_DIR / rel).resolve())
        return super().translate_path(path)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        if not self._quiet:
            super().log_message(format, *args)


class ThreadingTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


@contextlib.contextmanager
def serve_scene_directory(scene_dir: Path | str, host: str = "127.0.0.1", port: int = 0, quiet: bool = True) -> Iterator[str]:
    """Start a background HTTP server for `scene_dir` and yield its base URL."""
    resolved_dir = Path(scene_dir).resolve()
    handler = functools.partial(XMWorldRequestHandler, scene_dir=resolved_dir, quiet=quiet)
    server = ThreadingTCPServer((host, port), handler)
    actual_port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://{host}:{actual_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve an XM-World scene directory for interactive browser play.")
    parser.add_argument("--dir", required=True, help="Scene directory containing index.html")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    args = parser.parse_args()

    scene_dir = Path(args.dir).resolve()
    if not (scene_dir / "index.html").is_file() and not (scene_dir / "gallery.html").is_file():
        raise SystemExit(f"Error: neither index.html nor gallery.html found in {scene_dir}")

    entry = "gallery.html" if (scene_dir / "gallery.html").is_file() and not (scene_dir / "index.html").is_file() else "index.html"
    handler = functools.partial(XMWorldRequestHandler, scene_dir=scene_dir, quiet=False)
    with ThreadingTCPServer((args.host, args.port), handler) as httpd:
        print(f"Serving XM-World directory: {scene_dir}", flush=True)
        print(f"Open in browser: http://{args.host}:{args.port}/{entry}", flush=True)
        httpd.serve_forever()


if __name__ == "__main__":
    main()
