"""Zero-dependency HTTP + REST server for XM-World Studio.

Runs on Python >= 3.9 stdlib only, with HTTP 206 Partial Content Range streaming for MP4/GLB,
offline /vendor/ Three.js asset mapping, unified experiment gallery API, on-demand .blend -> .glb
WebGL export, binary file uploads, and live multi-model job management.

Usage:
    python -m studio.app --host 127.0.0.1 --port 8790
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import mimetypes
import os
import re
import shutil
import socketserver
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

import yaml

from studio.discovery import discover_all_experiments
from studio.runner import JobManager, export_blend_to_glb

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
VENDOR_DIR = REPO_ROOT / "vendor"

mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("model/gltf-binary", ".glb")
mimetypes.add_type("video/mp4", ".mp4")
mimetypes.add_type("text/plain", ".ply")

_RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")


class StudioState:
    def __init__(
        self,
        *,
        repo_root: Path,
        outputs_root: Path,
        c3d_root: Path | None,
        studio_jobs_root: Path,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.outputs_root = outputs_root.resolve()
        self.c3d_root = c3d_root.resolve() if (c3d_root and c3d_root.is_dir()) else None
        self.sa_runs_root = (self.c3d_root / "runs") if self.c3d_root else None
        self.studio_jobs_root = studio_jobs_root.resolve()
        self.studio_jobs_root.mkdir(parents=True, exist_ok=True)
        self.uploads_dir = self.studio_jobs_root / "_uploads"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

        self.mounts: dict[str, Path] = {
            "/fs/outputs": self.outputs_root,
            "/fs/assets": (self.repo_root / "assets").resolve(),
            "/fs/docs_assets": (self.repo_root / "docs" / "assets").resolve(),
            "/fs/studio_jobs": self.studio_jobs_root,
        }
        if self.sa_runs_root and self.sa_runs_root.is_dir():
            self.mounts["/fs/sa_runs"] = self.sa_runs_root.resolve()

        self.allowed_roots: list[Path] = [self.repo_root, self.studio_jobs_root]
        if self.c3d_root:
            self.allowed_roots.append(self.c3d_root)

        self.job_manager = JobManager(
            repo_root=self.repo_root,
            c3d_root=self.c3d_root,
            studio_jobs_root=self.studio_jobs_root,
        )
        self._exp_cache: dict[str, Any] | None = None
        self._exp_cache_ts: float = 0.0
        self._exp_lock = threading.Lock()

    def is_allowed_path(self, p: Path) -> bool:
        try:
            rp = p.resolve()
        except Exception:
            return False
        for root in self.allowed_roots:
            try:
                rp.relative_to(root)
                return True
            except ValueError:
                continue
        return False

    def path_to_url(self, p: Path) -> str | None:
        try:
            rp = p.resolve()
        except Exception:
            return None
        for prefix, root in self.mounts.items():
            try:
                rel = rp.relative_to(root).as_posix()
                return f"{prefix}/{rel}"
            except ValueError:
                continue
        return None

    def get_experiments(self, force_refresh: bool = False) -> dict[str, Any]:
        with self._exp_lock:
            now = time.time()
            if not force_refresh and self._exp_cache is not None and (now - self._exp_cache_ts) < 20.0:
                return self._exp_cache
            data = discover_all_experiments(
                repo_root=self.repo_root,
                outputs_root=self.outputs_root,
                sa_runs_root=self.sa_runs_root,
                studio_jobs_root=self.studio_jobs_root,
            )
            self._exp_cache = data
            self._exp_cache_ts = now
            return data

    def get_config(self) -> dict[str, Any]:
        models: list[dict[str, Any]] = []
        mcfg = self.repo_root / "configs" / "models.yaml"
        if mcfg.is_file():
            try:
                doc = yaml.safe_load(mcfg.read_text(encoding="utf-8")) or {}
                for m in doc.get("models", []):
                    models.append({
                        "id": m.get("id"),
                        "model_slug": m.get("model_slug"),
                        "family": m.get("family", "other"),
                        "tier": m.get("tier", "default"),
                        "protocol": m.get("protocol", "anthropic"),
                        "enabled": bool(m.get("enabled", True)),
                    })
            except Exception:
                pass

        presets: list[dict[str, Any]] = []
        bcfg = self.repo_root / "configs" / "benchmarks_15.yaml"
        if bcfg.is_file():
            try:
                bdoc = yaml.safe_load(bcfg.read_text(encoding="utf-8")) or {}
                cases = bdoc.get("cases") or bdoc.get("benchmarks") or []
                if isinstance(cases, list):
                    for c in cases:
                        if isinstance(c, dict) and c.get("id"):
                            ref_url = None
                            ref_path = None
                            for ext in ("png", "jpg", "jpeg"):
                                rp = self.repo_root / "assets" / "i2c_references" / f"{c['id']}.{ext}"
                                if rp.is_file():
                                    ref_url = f"/fs/assets/i2c_references/{c['id']}.{ext}"
                                    ref_path = str(rp)
                                    break
                            presets.append({
                                "id": c["id"],
                                "domain": c.get("domain", "roaming"),
                                "title": c.get("title", c["id"]),
                                "ego_type": c.get("ego_type", "person"),
                                "camera_mode": c.get("camera_mode", "first_person"),
                                "prompt": c.get("prompt", ""),
                                "dit_prompt": c.get("dit_prompt", ""),
                                "reference_url": ref_url,
                                "reference_path": ref_path,
                            })
            except Exception:
                pass

        # Add built-in Wandering Earth II ELV-02 video preset if source.mp4 exists
        for cand_vid in (
            (self.sa_runs_root / "user_video_recon" / "input" / "source.mp4") if self.sa_runs_root else None,
            self.repo_root / "assets" / "user_video_target" / "source.mp4",
        ):
            if cand_vid and cand_vid.is_file():
                presets.insert(0, {
                    "id": "WE2_ELV02_0_8s",
                    "domain": "cinema_highpoly",
                    "title": "《流浪地球2》太空电梯 ELV-02 发射塔架 (0–8s 一镜到底)",
                    "ego_type": "person",
                    "camera_mode": "first_person",
                    "prompt": "Reconstruct the towering ELV-02 Space Elevator ground launch gantry from The Wandering Earth II: twin steel lattice guide towers, docked heavy orbital elevator cabin 'ELV-02' with thruster bells underneath, catwalk bridges, steam vents, and concrete coastal launch apron under overcast arctic skies.",
                    "dit_prompt": "",
                    "reference_url": "/fs/assets/user_video_target/shots_overview.png" if (self.repo_root / "assets" / "user_video_target" / "shots_overview.png").is_file() else None,
                    "reference_video_path": str(cand_vid),
                    "video_start_s": 0.0,
                    "video_end_s": 8.0,
                })
                break

        return {
            "capabilities": self.job_manager.caps,
            "models": models,
            "presets": presets,
            "repo_root": str(self.repo_root),
            "c3d_root": str(self.c3d_root) if self.c3d_root else None,
        }


class StudioRequestHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def __init__(self, *args: Any, state: StudioState, quiet: bool = True, **kwargs: Any) -> None:
        self.state = state
        self._quiet = quiet
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        if not self._quiet:
            super().log_message(format, *args)

    def _send_json(self, obj: Any, status: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(raw)

    def _read_body(self, max_bytes: int = 512 * 1024 * 1024) -> bytes:
        cl = int(self.headers.get("Content-Length") or 0)
        if cl < 0 or cl > max_bytes:
            raise ValueError(f"Payload too large ({cl} bytes)")
        return self.rfile.read(cl) if cl > 0 else b""

    def _serve_file(self, file_path: Path) -> None:
        if not file_path.is_file():
            self.send_error(404, "Not Found")
            return
        fs = file_path.stat()
        size = fs.st_size
        ctype = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
        if file_path.suffix.lower() in (".html", ".css", ".js", ".mjs", ".json", ".py", ".md", ".txt"):
            if "charset" not in ctype:
                ctype = f"{ctype}; charset=utf-8"

        range_hdr = self.headers.get("Range")
        start, end = 0, size - 1
        partial = False
        if range_hdr and size > 0:
            m = _RANGE_RE.match(range_hdr.strip())
            if m:
                s_str, e_str = m.groups()
                start = int(s_str) if s_str else 0
                end = int(e_str) if e_str else size - 1
                if start >= size:
                    self.send_error(416, "Requested Range Not Satisfiable")
                    return
                end = min(end, size - 1)
                partial = True

        length = max(0, end - start + 1) if size > 0 else 0
        self.send_response(206 if partial else 200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if partial:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        if self.command == "HEAD" or length == 0:
            return
        try:
            with open(file_path, "rb") as f:
                if start > 0:
                    f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(128 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _resolve_static_route(self, clean_path: str) -> Path | None:
        if clean_path in ("/", "/index.html"):
            return STATIC_DIR / "index.html"
        if clean_path == "/viewer.html":
            return STATIC_DIR / "viewer.html"
        if clean_path.startswith("/static/"):
            rel = clean_path[len("/static/") :].lstrip("/")
            cand = (STATIC_DIR / rel).resolve()
            try:
                cand.relative_to(STATIC_DIR.resolve())
                return cand
            except ValueError:
                return None

        # Offline Three.js vendor paths (identical to harness/server.py!)
        if clean_path in ("/vendor/three.module.js", "/vendor/three.core.js"):
            return (VENDOR_DIR / "three" / "build" / clean_path.rsplit("/", 1)[-1]).resolve()
        if clean_path.startswith("/vendor/"):
            rel = clean_path[len("/vendor/") :].lstrip("/")
            cand = (VENDOR_DIR / rel).resolve()
            try:
                cand.relative_to(VENDOR_DIR.resolve())
                return cand
            except ValueError:
                return None

        # Mounted file trees
        for prefix, root in self.state.mounts.items():
            if clean_path == prefix or clean_path.startswith(prefix + "/"):
                rel = urllib.parse.unquote(clean_path[len(prefix) :]).lstrip("/")
                cand = (root / rel).resolve()
                try:
                    cand.relative_to(root)
                    return cand
                except ValueError:
                    return None
        return None

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_HEAD(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        target = self._resolve_static_route(parsed.path)
        if target and target.is_file():
            self._serve_file(target)
        else:
            self.send_error(404)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/api/config":
            self._send_json(self.state.get_config())
            return

        if path == "/api/experiments":
            refresh = (qs.get("refresh", ["0"])[0] in ("1", "true", "yes"))
            self._send_json(self.state.get_experiments(force_refresh=refresh))
            return

        if path == "/api/file-text":
            fp_str = (qs.get("path") or [""])[0]
            fp = Path(fp_str)
            if not fp_str or not self.state.is_allowed_path(fp) or not fp.is_file():
                self._send_json({"error": "File not found or not allowed"}, status=404)
                return
            try:
                raw = fp.read_text(encoding="utf-8", errors="replace")
                truncated = len(raw) > 250000
                self._send_json({
                    "path": str(fp),
                    "name": fp.name,
                    "lines": len(raw.splitlines()),
                    "truncated": truncated,
                    "content": raw[:250000],
                })
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        if path == "/api/jobs":
            self._send_json({"jobs": self.state.job_manager.list_jobs()})
            return

        if path.startswith("/api/jobs/"):
            job_id = path[len("/api/jobs/") :].strip("/")
            data = self.state.job_manager.get_job(job_id)
            if data is None:
                self._send_json({"error": "Job not found"}, status=404)
                return
            self._send_json(data)
            return

        target = self._resolve_static_route(path)
        if target and target.is_file():
            self._serve_file(target)
            return

        self.send_error(404, "Not Found")

    def do_POST(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/api/upload":
            try:
                fname = (qs.get("filename") or ["upload.bin"])[0]
                safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(fname).name)
                if not safe:
                    safe = "upload.bin"
                body = self._read_body(max_bytes=512 * 1024 * 1024)
                out_name = f"{int(time.time())}_{safe}"
                out_path = self.state.uploads_dir / out_name
                out_path.write_bytes(body)
                self._send_json({
                    "ok": True,
                    "filename": out_name,
                    "path": str(out_path),
                    "url": f"/fs/studio_jobs/_uploads/{out_name}",
                    "size_bytes": len(body),
                })
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            return

        if path == "/api/export-glb":
            try:
                payload = json.loads(self._read_body(2 * 1024 * 1024).decode("utf-8"))
                blend_str = str(payload.get("blend_path") or "")
                blend_p = Path(blend_str)
                if not blend_str or not self.state.is_allowed_path(blend_p) or not blend_p.is_file():
                    self._send_json({"ok": False, "error": "Invalid blend_path"}, status=400)
                    return
                blender_bin = self.state.job_manager.caps.get("blender_52") or self.state.job_manager.caps.get("blender_mid")
                if not blender_bin:
                    self._send_json({"ok": False, "error": "No Blender binary detected on this host"}, status=400)
                    return
                out_glb = blend_p.parent / "preview_scene.glb"
                res = export_blend_to_glb(blender_bin, blend_p, out_glb, max_tris=int(payload.get("max_tris", 350000)))
                if res.get("ok"):
                    res["glb_url"] = self.state.path_to_url(out_glb)
                    # Bust experiments cache so gallery immediately picks up the new GLB
                    self.state._exp_cache = None
                self._send_json(res, status=200 if res.get("ok") else 500)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=500)
            return

        if path == "/api/jobs":
            try:
                payload = json.loads(self._read_body(4 * 1024 * 1024).decode("utf-8"))
                job = self.state.job_manager.submit_job(payload)
                self._send_json({"ok": True, "job": job.to_meta_dict()}, status=201)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            return

        if path.startswith("/api/jobs/") and path.endswith("/cancel"):
            job_id = path[len("/api/jobs/") : -len("/cancel")].strip("/")
            ok = self.state.job_manager.cancel_job(job_id)
            self._send_json({"ok": ok})
            return

        self.send_error(404, "Unknown POST endpoint")


class ThreadingTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def _detect_default_c3d_root(repo_root: Path) -> Path | None:
    env_p = os.environ.get("XM_C3D_ROOT", "").strip()
    if env_p and Path(env_p).is_dir():
        return Path(env_p)
    sibling = repo_root.parent / "3dcodeverse"
    if sibling.is_dir():
        return sibling
    return None


def main() -> None:
    p = argparse.ArgumentParser(description="XM-World Studio: Experiment Gallery & Live 3D Inference Platform")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1 for SSH port forwarding)")
    p.add_argument("--port", type=int, default=8790, help="Bind port (default: 8790)")
    p.add_argument("--outputs-dir", default=str(REPO_ROOT / "outputs"), help="XM-World outputs directory")
    p.add_argument("--c3d-root", default=None, help="Optional 3dcodeverse root directory (auto-detects sibling ../3dcodeverse)")
    p.add_argument("--jobs-dir", default=str(REPO_ROOT / "studio_jobs"), help="Directory for studio live jobs & uploads")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    c3d_root = Path(args.c3d_root) if args.c3d_root else _detect_default_c3d_root(REPO_ROOT)
    state = StudioState(
        repo_root=REPO_ROOT,
        outputs_root=Path(args.outputs_dir),
        c3d_root=c3d_root,
        studio_jobs_root=Path(args.jobs_dir),
    )

    handler = functools.partial(StudioRequestHandler, state=state, quiet=not args.verbose)
    server = None
    actual_port = args.port
    for offset in range(20):
        try:
            server = ThreadingTCPServer((args.host, args.port + offset), handler)
            actual_port = server.server_address[1]
            break
        except OSError:
            if offset == 19:
                raise

    assert server is not None
    print("=" * 68, flush=True)
    print("  XM-World Studio — Experiment Gallery & Live 3D Inference Platform", flush=True)
    print("=" * 68, flush=True)
    print(f"  Local URL : http://127.0.0.1:{actual_port}/", flush=True)
    print(f"  Outputs   : {state.outputs_root}", flush=True)
    print(f"  3DCV/SA   : {state.c3d_root or '(not found)'}", flush=True)
    print(f"  Jobs Dir  : {state.studio_jobs_root}", flush=True)
    print(f"  Blender   : mid={state.job_manager.caps.get('blender_mid') or 'none'} | 5.2={state.job_manager.caps.get('blender_52') or 'none'}", flush=True)
    print(f"  SSH Tunnel: ssh -N -L {actual_port}:127.0.0.1:{actual_port} <your-gpu-relay-host>", flush=True)
    print("=" * 68, flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down XM-World Studio.", flush=True)
        server.shutdown()


if __name__ == "__main__":
    main()
