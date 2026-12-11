"""Headless Chrome (Playwright) validator and multi-condition video recorder for XM-World.

Uses macOS system Chrome (`/Applications/Google Chrome.app`) or Chromium to:
1. Validate scene startup, catch JS/module/WebGL errors, and check `window.__WORLD__` & Ego motion.
2. Synchronously capture multi-condition streams (`shaded_rgb`, `clay_greybox`, `depth`, `normal`,
   `semantic_ade20k`, `preview_grid`, and `camera_poses.json`) at any configured resolution & FPS.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import mimetypes
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import imageio_ffmpeg
import numpy as np
import yaml
from PIL import Image, ImageDraw
from playwright.sync_api import Browser, Page, Route, sync_playwright

from harness.server import REPO_ROOT, VENDOR_DIR

INJECT_SCRIPT_PATH = Path(__file__).resolve().parent / "inject_passes.js"
MACOS_CHROME_PATH = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
VIRTUAL_ORIGIN = "http://xm-world.local"


def _attach_virtual_server(page: Page, scene_dir: Path) -> None:
    """Serve /vendor/, /assets/, and scene files in-memory via Playwright route interception.

    Avoids TCP socket binding, firewall prompts, and system proxy (Clash/SOCKS) interference.
    """
    resolved_scene = scene_dir.resolve()

    def _handle(route: Route) -> None:
        url = route.request.url
        rel_url = url[len(VIRTUAL_ORIGIN) :] if url.startswith(VIRTUAL_ORIGIN) else "/"
        clean = rel_url.split("?", 1)[0].split("#", 1)[0]
        if clean in ("", "/"):
            clean = "/index.html"

        if clean in ("/vendor/three.module.js", "/vendor/three.core.js"):
            target = (VENDOR_DIR / "three" / "build" / clean.rsplit("/", 1)[-1]).resolve()
        elif clean.startswith("/vendor/"):
            target = (VENDOR_DIR / clean[len("/vendor/") :].lstrip("/")).resolve()
        else:
            target = (resolved_scene / clean.lstrip("/")).resolve()

        if not target.is_file():
            route.fulfill(status=404, body=f"Not found: {clean}")
            return

        ctype, _ = mimetypes.guess_type(str(target))
        if target.suffix in (".js", ".mjs"):
            ctype = "application/javascript; charset=utf-8"
        elif target.suffix == ".html":
            ctype = "text/html; charset=utf-8"
        route.fulfill(
            status=200,
            headers={"Content-Type": ctype or "application/octet-stream", "Access-Control-Allow-Origin": "*"},
            body=target.read_bytes(),
        )

    def _handle_cdn_three(route: Route) -> None:
        """Offline fallback if an agent accidentally writes a jsdelivr CDN URL for three@0.186."""
        url = route.request.url.split("?", 1)[0]
        if "/build/" in url:
            rel = url.split("/build/", 1)[1]
            cand = (VENDOR_DIR / "three" / "build" / rel).resolve()
        elif "/examples/jsm/" in url:
            rel = url.split("/examples/jsm/", 1)[1]
            cand = (VENDOR_DIR / "three" / "examples" / "jsm" / rel).resolve()
        else:
            route.abort()
            return
        if cand.is_file():
            route.fulfill(
                status=200,
                headers={"Content-Type": "application/javascript; charset=utf-8", "Access-Control-Allow-Origin": "*"},
                body=cand.read_bytes(),
            )
        else:
            route.fulfill(status=404, body=f"Not found: {url}")

    page.route(f"{VIRTUAL_ORIGIN}/**", _handle)
    page.route("https://cdn.jsdelivr.net/npm/three**", _handle_cdn_three)
    page.route("https://unpkg.com/three**", _handle_cdn_three)


@dataclass
class SceneValidationReport:
    valid: bool
    fatal_error: str | None = None
    console_errors: list[str] = field(default_factory=list)
    page_errors: list[str] = field(default_factory=list)
    mesh_count: int = 0
    triangle_count: int = 0
    semantic_coverage_ratio: float = 0.0
    semantic_classes: list[str] = field(default_factory=list)
    has_step_fn: bool = False
    ego_displacement_m: float = 0.0
    render_fps_estimate: float = 0.0
    preview_grid_path: str | None = None
    i2c_frame0: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "valid": self.valid,
            "fatal_error": self.fatal_error,
            "console_errors": self.console_errors,
            "page_errors": self.page_errors,
            "mesh_count": self.mesh_count,
            "triangle_count": self.triangle_count,
            "semantic_coverage_ratio": self.semantic_coverage_ratio,
            "semantic_classes": self.semantic_classes,
            "has_step_fn": self.has_step_fn,
            "ego_displacement_m": round(self.ego_displacement_m, 3),
            "render_fps_estimate": round(self.render_fps_estimate, 1),
            "preview_grid_path": self.preview_grid_path,
        }
        if self.i2c_frame0 is not None:
            d["i2c_frame0"] = self.i2c_frame0
        return d


def _launch_browser(playwright: Any) -> Browser:
    use_hw = os.environ.get("XM_HARDWARE_GL", "").strip() in ("1", "true", "yes")
    gl_args = (
        ["--enable-webgl", "--ignore-gpu-blocklist"]
        if use_hw
        else [
            "--use-gl=angle",
            "--use-angle=swiftshader-webgl",
            "--enable-unsafe-swiftshader",
            "--enable-webgl",
        ]
    )
    launch_args = [
        "--no-proxy-server",
        *gl_args,
        "--disable-background-timer-throttling",
        "--disable-renderer-backgrounding",
    ]
    if sys.platform.startswith("linux"):
        # Required when running headless Chromium as root inside Linux Docker containers (e.g. /dev/shm=64MB)
        launch_args.extend(["--no-sandbox", "--disable-setuid-sandbox", "--disable-dev-shm-usage"])
    custom_exec = os.environ.get("XM_CHROME_EXECUTABLE")
    if custom_exec and Path(custom_exec).exists():
        return playwright.chromium.launch(executable_path=custom_exec, headless=True, args=launch_args)
    if MACOS_CHROME_PATH.exists():
        return playwright.chromium.launch(executable_path=str(MACOS_CHROME_PATH), headless=True, args=launch_args)
    return playwright.chromium.launch(headless=True, args=launch_args)


def _decode_data_url(data_url: str) -> Image.Image:
    _, encoded = data_url.split(",", 1)
    raw = base64.b64decode(encoded)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _compose_2x2_grid(
    shaded: Image.Image,
    top_right: Image.Image,
    bottom_left: Image.Image,
    bottom_right: Image.Image,
    labels: tuple[str, str, str, str] = ("Shaded RGB", "Normal Map", "Depth Map", "ADE20K Semantic"),
) -> Image.Image:
    w, h = shaded.size
    half_w, half_h = max(1, w // 2), max(1, h // 2)
    grid = Image.new("RGB", (half_w * 2, half_h * 2))
    panels = [
        (shaded.resize((half_w, half_h), Image.Resampling.BILINEAR), (0, 0), labels[0]),
        (top_right.resize((half_w, half_h), Image.Resampling.NEAREST), (half_w, 0), labels[1]),
        (bottom_left.resize((half_w, half_h), Image.Resampling.NEAREST), (0, half_h), labels[2]),
        (bottom_right.resize((half_w, half_h), Image.Resampling.NEAREST), (half_w, half_h), labels[3]),
    ]
    draw = ImageDraw.Draw(grid)
    for img, (ox, oy), label in panels:
        grid.paste(img, (ox, oy))
        draw.rectangle([ox + 8, oy + 8, ox + 14 + len(label) * 7, oy + 28], fill=(12, 16, 24))
        draw.text((ox + 13, oy + 12), label, fill=(230, 240, 255))
    return grid


class FFmpegVideoWriter:
    """Zero-temp-file raw RGB24 pipe writer using bundled `imageio-ffmpeg` binary."""

    def __init__(self, output_path: Path, width: int, height: int, fps: int, crf: int = 18) -> None:
        self.output_path = output_path
        self.width = width - (width % 2)
        self.height = height - (height % 2)
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{self.width}x{self.height}",
            "-pix_fmt",
            "rgb24",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            str(crf),
            "-preset",
            "fast",
            str(self.output_path),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    def write_pil(self, img: Image.Image) -> None:
        if img.size != (self.width, self.height):
            img = img.crop((0, 0, self.width, self.height))
        arr = np.asarray(img, dtype=np.uint8)
        assert self._proc.stdin is not None
        self._proc.stdin.write(arr.tobytes())

    def close(self) -> None:
        if self._proc.stdin:
            self._proc.stdin.close()
        stderr = self._proc.stderr.read().decode("utf-8", errors="replace") if self._proc.stderr else ""
        rc = self._proc.wait(timeout=30)
        if rc != 0:
            raise RuntimeError(f"FFmpeg failed for {self.output_path}: {stderr[-500:]}")


def _compute_i2c_frame0_metrics(ref_img: Image.Image, ren_rgb: Image.Image) -> dict[str, float]:
    """Compute coarse spatial layout & structural edge alignment between target reference and Frame-0 RGB."""
    # 1. Coarse 16x9 patch RGB cosine similarity (captures sky/horizon/road/left-right facade color & light layout)
    r_patch = np.asarray(ref_img.resize((16, 9), Image.Resampling.BOX), dtype=np.float32).reshape(-1) / 255.0
    g_patch = np.asarray(ren_rgb.resize((16, 9), Image.Resampling.BOX), dtype=np.float32).reshape(-1) / 255.0
    rgb_cos = float(np.dot(r_patch, g_patch) / (np.linalg.norm(r_patch) * np.linalg.norm(g_patch) + 1e-8))
    rgb_l1 = float(np.mean(np.abs(r_patch - g_patch)))

    # 2. Coarse 64x36 luminance gradient (structural silhouette/horizon/vanishing-line) correlation
    r_gray = np.asarray(ref_img.convert("L").resize((64, 36), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    g_gray = np.asarray(ren_rgb.convert("L").resize((64, 36), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    r_mag = np.hypot(np.gradient(r_gray, axis=0), np.gradient(r_gray, axis=1)).reshape(-1)
    g_mag = np.hypot(np.gradient(g_gray, axis=0), np.gradient(g_gray, axis=1)).reshape(-1)
    r_c = r_mag - r_mag.mean()
    g_c = g_mag - g_mag.mean()
    edge_corr = float(np.dot(r_c, g_c) / (np.linalg.norm(r_c) * np.linalg.norm(g_c) + 1e-8))

    # 3. Vertical luminance profile correlation (horizon height & sky-to-ground ratio)
    r_vert = r_gray.mean(axis=1)
    g_vert = g_gray.mean(axis=1)
    rv_c = r_vert - r_vert.mean()
    gv_c = g_vert - g_vert.mean()
    horizon_corr = float(np.dot(rv_c, gv_c) / (np.linalg.norm(rv_c) * np.linalg.norm(gv_c) + 1e-8))

    # Composite 0-100 spatial alignment index
    score = 100.0 * (
        0.40 * max(0.0, rgb_cos)
        + 0.35 * max(0.0, (edge_corr + 1.0) * 0.5)
        + 0.25 * max(0.0, (horizon_corr + 1.0) * 0.5)
    )
    return {
        "coarse_rgb_cosine": round(rgb_cos, 4),
        "coarse_rgb_l1": round(rgb_l1, 4),
        "edge_structure_corr": round(edge_corr, 4),
        "horizon_profile_corr": round(horizon_corr, 4),
        "alignment_score_100": round(score, 2),
    }


def validate_scene_quick(
    scene_dir: Path | str,
    preview_out_path: Path | str | None = None,
    width: int = 960,
    height: int = 540,
    reference_image_path: Path | str | None = None,
) -> SceneValidationReport:
    """Fast (~1.5s) headless validation + 2x2 diagnostic grid screenshot for Agentic feedback."""
    scene_path = Path(scene_dir).resolve()
    if not (scene_path / "index.html").is_file():
        return SceneValidationReport(valid=False, fatal_error="index.html does not exist in scene directory.")

    console_errors: list[str] = []
    page_errors: list[str] = []
    inject_code = INJECT_SCRIPT_PATH.read_text(encoding="utf-8")

    with sync_playwright() as p:
        browser = _launch_browser(p)
        try:
            page = browser.new_page(viewport={"width": width, "height": height, "device_scale_factor": 1})
            _attach_virtual_server(page, scene_path)
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(f"{VIRTUAL_ORIGIN}/index.html", wait_until="networkidle", timeout=15000)
            page.wait_for_timeout(350)

            fatal_text = page.evaluate(
                """() => {
                    const el = document.getElementById('fatal');
                    return (el && el.textContent && el.textContent.trim()) ? el.textContent.trim() : null;
                }"""
            )
            if fatal_text:
                return SceneValidationReport(
                    valid=False,
                    fatal_error=fatal_text,
                    console_errors=console_errors,
                    page_errors=page_errors,
                )

            page.add_script_tag(content=inject_code)
            try:
                info = page.evaluate(
                    "opts => window.__XM_CAPTURE__.init(opts)",
                    {"width": width, "height": height, "nearClip": 0.25, "farDepth": 150.0},
                )
            except Exception as exc:
                return SceneValidationReport(
                    valid=False,
                    fatal_error=f"Capture hook init failed: {exc}",
                    console_errors=console_errors,
                    page_errors=page_errors,
                )

            # Optional I2C Frame-0 (`t = 0.0s`) capture BEFORE stepping 1s of autopilot
            eff_ref = Path(reference_image_path) if reference_image_path else (scene_path / "reference_frame.png")
            i2c_info: dict[str, Any] | None = None
            if eff_ref.is_file():
                f_zero = page.evaluate(
                    """() => window.__XM_CAPTURE__.stepAndCapture(0, { autopilot: false }, {
                        shaded_rgb: true, clay_greybox: false, depth: true, normal: false, semantic_ade20k: true
                    })"""
                )
                ref_im = Image.open(eff_ref).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
                ren0_rgb = _decode_data_url(f_zero["shaded_rgb"])
                ren0_dep = _decode_data_url(f_zero["depth"])
                ren0_sem = _decode_data_url(f_zero["semantic_ade20k"])
                i2c_info = _compute_i2c_frame0_metrics(ref_im, ren0_rgb)
                if preview_out_path is not None:
                    align_out = Path(preview_out_path).parent / "i2c_alignment.png"
                    align_out.parent.mkdir(parents=True, exist_ok=True)
                    align_grid = _compose_2x2_grid(
                        ref_im,
                        ren0_rgb,
                        ren0_dep,
                        ren0_sem,
                        labels=("Target Reference (t=0)", "Rendered Frame 0 (RGB)", "Rendered Frame 0 (Depth)", "Rendered Frame 0 (Semantic)"),
                    )
                    align_grid.save(align_out, format="PNG")
                    i2c_info["alignment_grid_path"] = str(align_out)

            # Step 24 frames (1.0s simulated autopilot) to verify motion & measure speed
            t0 = perf_counter()
            f0 = page.evaluate(
                "() => window.__XM_CAPTURE__.stepAndCapture(1/24, { autopilot: true }, { shaded_rgb: false })"
            )
            for _ in range(23):
                page.evaluate("() => window.__XM_CAPTURE__.stepAndCapture(1/24, { autopilot: true }, { shaded_rgb: false })")
            f1 = page.evaluate(
                """() => window.__XM_CAPTURE__.stepAndCapture(1/24, { autopilot: true }, {
                    shaded_rgb: true, clay_greybox: false, depth: true, normal: true, semantic_ade20k: true
                })"""
            )
            elapsed = max(1e-4, perf_counter() - t0)
            fps_est = 25.0 / elapsed

            pos0 = np.array(f0["pose"]["camera_to_world"][12:15], dtype=float)
            pos1 = np.array(f1["pose"]["camera_to_world"][12:15], dtype=float)
            displacement = float(np.linalg.norm(pos1 - pos0))

            grid_saved: str | None = None
            if preview_out_path is not None:
                out_file = Path(preview_out_path)
                out_file.parent.mkdir(parents=True, exist_ok=True)
                grid_img = _compose_2x2_grid(
                    _decode_data_url(f1["shaded_rgb"]),
                    _decode_data_url(f1["normal"]),
                    _decode_data_url(f1["depth"]),
                    _decode_data_url(f1["semantic_ade20k"]),
                )
                grid_img.save(out_file, format="PNG")
                grid_saved = str(out_file)

            is_valid = (
                len(page_errors) == 0
                and info["meshCount"] >= 3
                and info["hasStepFn"]
                and displacement > 0.05
            )
            err_msg = None
            if not is_valid:
                reasons = []
                if page_errors:
                    reasons.append(f"Uncaught JS errors: {page_errors}")
                if info["meshCount"] < 3:
                    reasons.append(f"Too few visible meshes ({info['meshCount']})")
                if not info["hasStepFn"]:
                    reasons.append("Missing window.__WORLD__.step(dt, input)")
                if displacement <= 0.05:
                    reasons.append(
                        f"Camera/Ego barely moved under autopilot ({displacement:.3f}m over 1s); verify step(dt, {{autopilot: true}})"
                    )
                err_msg = "; ".join(reasons)

            return SceneValidationReport(
                valid=is_valid,
                fatal_error=err_msg,
                console_errors=console_errors,
                page_errors=page_errors,
                mesh_count=info["meshCount"],
                triangle_count=info["triangleCount"],
                semantic_coverage_ratio=info["semanticCoverageRatio"],
                semantic_classes=info["semanticClasses"],
                has_step_fn=info["hasStepFn"],
                ego_displacement_m=displacement,
                render_fps_estimate=fps_est,
                preview_grid_path=grid_saved,
                i2c_frame0=i2c_info,
            )
        finally:
            browser.close()


def record_multi_conditions(
    scene_dir: Path | str,
    output_dir: Path | str,
    profile_cfg: dict[str, Any],
    warmup_frames: int = 5,
    dit_prompt: str = "",
) -> dict[str, Any]:
    """Record full synchronized multi-condition MP4 streams + first frames + camera_poses.json."""
    scene_path = Path(scene_dir).resolve()
    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    width = int(profile_cfg["width"])
    height = int(profile_cfg["height"])
    fps = int(profile_cfg["fps"])
    duration_sec = float(profile_cfg["duration_sec"])
    total_frames = max(1, int(round(fps * duration_sec)))
    dt = 1.0 / fps
    channels_cfg: dict[str, bool] = profile_cfg["channels"]

    inject_code = INJECT_SCRIPT_PATH.read_text(encoding="utf-8")
    writers: dict[str, FFmpegVideoWriter] = {}
    video_channels = ["shaded_rgb", "clay_greybox", "depth", "normal", "semantic_ade20k"]

    for ch in video_channels:
        if channels_cfg.get(ch, False):
            writers[ch] = FFmpegVideoWriter(out_path / f"{ch}.mp4", width, height, fps)
    if channels_cfg.get("preview_grid", False):
        writers["preview_grid"] = FFmpegVideoWriter(out_path / "preview_grid.mp4", width, height, fps)

    poses_log: list[dict[str, Any]] = []
    t_start = perf_counter()

    try:
        with sync_playwright() as p:
            browser = _launch_browser(p)
            try:
                page = browser.new_page(viewport={"width": width, "height": height, "device_scale_factor": 1})
                _attach_virtual_server(page, scene_path)
                page.goto(f"{VIRTUAL_ORIGIN}/index.html", wait_until="networkidle", timeout=20000)
                page.wait_for_timeout(300)
                page.add_script_tag(content=inject_code)
                scene_info = page.evaluate(
                    "opts => window.__XM_CAPTURE__.init(opts)",
                    {
                        "width": width,
                        "height": height,
                        "nearClip": float(profile_cfg.get("near_clip", 0.25)),
                        "farDepth": float(profile_cfg.get("far_depth_meters", 150.0)),
                    },
                )

                for _ in range(warmup_frames):
                    page.evaluate(
                        "dt => window.__XM_CAPTURE__.stepAndCapture(dt, { autopilot: true }, { shaded_rgb: false })",
                        dt,
                    )

                for frame_idx in range(total_frames):
                    # When warmup_frames == 0 (I2C mode), capture Frame 0 at exact t=0.0s before advancing autopilot!
                    step_dt = 0.0 if (warmup_frames == 0 and frame_idx == 0) else dt
                    step_auto = False if (warmup_frames == 0 and frame_idx == 0) else True
                    capture = page.evaluate(
                        "args => window.__XM_CAPTURE__.stepAndCapture(args.dt, { autopilot: args.auto }, args.ch)",
                        {"dt": step_dt, "auto": step_auto, "ch": channels_cfg},
                    )
                    decoded: dict[str, Image.Image] = {}
                    for ch in video_channels:
                        if ch in writers and ch in capture:
                            img = _decode_data_url(capture[ch])
                            decoded[ch] = img
                            writers[ch].write_pil(img)
                            if frame_idx == 0:
                                img.save(out_path / f"first_frame_{ch}.png", format="PNG")

                    if "preview_grid" in writers:
                        grid_img = _compose_2x2_grid(
                            decoded.get("shaded_rgb") or next(iter(decoded.values())),
                            decoded.get("normal") or decoded.get("clay_greybox") or next(iter(decoded.values())),
                            decoded.get("depth") or next(iter(decoded.values())),
                            decoded.get("semantic_ade20k") or next(iter(decoded.values())),
                        )
                        writers["preview_grid"].write_pil(grid_img)
                        if frame_idx == 0:
                            grid_img.save(out_path / "first_frame_grid.png", format="PNG")

                    if channels_cfg.get("camera_poses", True):
                        poses_log.append({"frame": frame_idx, "time_sec": round(frame_idx * dt, 4), **capture["pose"]})
            finally:
                browser.close()
    finally:
        for w in writers.values():
            w.close()

    manifest = {
        "width": width,
        "height": height,
        "fps": fps,
        "total_frames": total_frames,
        "duration_sec": duration_sec,
        "capture_wall_time_sec": round(perf_counter() - t_start, 2),
        "dit_prompt": dit_prompt or scene_info.get("meta", {}).get("prompt", ""),
        "scene_info": scene_info,
        "files": sorted(p.name for p in out_path.iterdir() if p.is_file()),
    }
    if channels_cfg.get("camera_poses", True):
        (out_path / "camera_poses.json").write_text(json.dumps(poses_log, indent=2), encoding="utf-8")
    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate & capture multi-condition streams from an XM-World scene.")
    parser.add_argument("--scene-dir", required=True, help="Directory containing generated index.html")
    parser.add_argument("--output-dir", required=True, help="Output directory for captured MP4 streams")
    parser.add_argument("--profile", default="720p_24fps", help="Profile name in configs/capture_profiles.yaml")
    parser.add_argument("--profiles-config", default=str(REPO_ROOT / "configs" / "capture_profiles.yaml"))
    parser.add_argument("--dit-prompt", default="", help="Optional DiT rendering prompt saved in manifest.json")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Only run 1s quick headless check and write 960x540 diagnostic_grid.png (matches Stirrup verify_scene).",
    )
    args = parser.parse_args()

    if args.validate_only:
        diag_path = Path(args.output_dir) / "diagnostic_grid.png"
        report = validate_scene_quick(args.scene_dir, diag_path, 960, 540)
        print("Validation report:", json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        return

    cfg = yaml.safe_load(Path(args.profiles_config).read_text(encoding="utf-8"))
    if args.profile not in cfg["profiles"]:
        raise SystemExit(f"Unknown profile '{args.profile}'. Available: {list(cfg['profiles'])}")

    report = validate_scene_quick(args.scene_dir, Path(args.output_dir) / "validation_grid.png")
    print("Validation report:", json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    if not report.valid:
        raise SystemExit(f"Scene failed validation: {report.fatal_error}")

    manifest = record_multi_conditions(
        scene_dir=args.scene_dir,
        output_dir=args.output_dir,
        profile_cfg=cfg["profiles"][args.profile],
        dit_prompt=args.dit_prompt,
    )
    print("Recorded multi-condition streams:", json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
