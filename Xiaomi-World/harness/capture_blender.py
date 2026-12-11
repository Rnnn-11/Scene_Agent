"""Headless Blender 4.5 LTS validation & multi-condition MP4 recorder for XM-World.

Mirrors `harness/capture_conditions.py` (Three.js) so `--engine blender` and `--engine threejs`
share identical validation schemas, diagnostic 2x2 grids, and 5-channel MP4 + pose manifests:
  - shaded_rgb.mp4
  - clay_greybox.mp4
  - depth.mp4
  - normal.mp4
  - semantic_ade20k.mp4
  - preview_grid.mp4
  - camera_poses.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import imageio_ffmpeg
import numpy as np
import yaml
from PIL import Image, ImageDraw

from harness.server import REPO_ROOT

RENDER_PASSES_SCRIPT = Path(__file__).resolve().parent / "blender_render_passes.py"


@dataclass
class BlenderValidationReport:
    valid: bool
    fatal_error: str | None = None
    mesh_count: int = 0
    triangle_count: int = 0
    semantic_coverage_ratio: float = 0.0
    semantic_classes: list[str] = field(default_factory=list)
    camera_travel_m: float = 0.0
    camera_avg_speed_mps: float = 0.0
    build_sec: float = 0.0
    render_sec: float = 0.0
    blender_version: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def find_blender_binary() -> Path:
    candidates: list[Path] = []
    env_bin = os.environ.get("XM_BLENDER_BIN", "").strip()
    if env_bin:
        candidates.append(Path(env_bin))
    candidates.append(REPO_ROOT / ".bin" / "Blender.app" / "Contents" / "MacOS" / "Blender")
    candidates.append(REPO_ROOT / ".bin" / "blender" / "blender")
    candidates.append(Path("/Applications/Blender.app/Contents/MacOS/Blender"))
    which_bin = shutil.which("blender")
    if which_bin:
        candidates.append(Path(which_bin))
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    raise RuntimeError(
        "Blender binary not found! Install Blender 4.5 LTS into .bin/Blender.app or /Applications/Blender.app, "
        "or set XM_BLENDER_BIN."
    )


def get_blender_version(blender_bin: Path | None = None) -> str:
    b = blender_bin or find_blender_binary()
    proc = subprocess.run([str(b), "--version"], capture_output=True, text=True, timeout=15)
    first_line = (proc.stdout or "").splitlines()[0].strip() if proc.stdout else ""
    return first_line or "Blender (unknown)"


def _run_blender_build(blender_bin: Path, scene_dir: Path, timeout_sec: int = 180) -> tuple[Path, float, str | None]:
    build_py = scene_dir / "build_scene.py"
    blend_path = scene_dir / "scene.blend"
    if not build_py.is_file():
        if blend_path.is_file():
            return blend_path, 0.0, None
        return blend_path, 0.0, f"Missing build_scene.py or scene.blend in {scene_dir}"
    # If a live clay-blender-mcp session saved a newer scene.blend directly, respect it without clobbering
    if blend_path.is_file() and blend_path.stat().st_mtime > build_py.stat().st_mtime + 0.5:
        return blend_path, 0.0, None

    t0 = perf_counter()
    proc = subprocess.run(
        [
            str(blender_bin),
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(build_py),
            "--",
            "--output",
            str(blend_path),
        ],
        cwd=str(scene_dir),
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    elapsed = perf_counter() - t0
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "")[-1200:]
        return blend_path, elapsed, f"build_scene.py failed (exit {proc.returncode}): {err_tail}"
    if not blend_path.is_file():
        return blend_path, elapsed, "build_scene.py exited 0 but did not write scene.blend"
    return blend_path, elapsed, None


BLENDER_WASD_VIEWER_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>__TITLE__ — XM-World Blender WASD Explorer</title>
  <style>
    html, body { margin: 0; width: 100%; height: 100%; overflow: hidden; background: #101622; font-family: system-ui, -apple-system, sans-serif; }
    #app { position: absolute; inset: 0; }
    #app canvas { display: block; width: 100%; height: 100%; }
    #hud {
      position: absolute; left: 14px; bottom: 14px; z-index: 10;
      display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
      padding: 8px 12px; border-radius: 10px;
      background: rgba(13, 17, 23, 0.78); color: #e6edf3;
      border: 1px solid rgba(255,255,255,0.14); backdrop-filter: blur(8px);
      font-size: 12px; user-select: none;
    }
    #hud button {
      background: #1f6feb; color: #fff; border: none; border-radius: 6px;
      padding: 4px 10px; font-size: 12px; font-weight: 600; cursor: pointer;
    }
    #hud button.secondary { background: #30363d; }
    #hud kbd {
      background: rgba(255,255,255,0.12); padding: 1px 5px; border-radius: 4px;
      font-family: ui-monospace, monospace; font-size: 11px;
    }
    #status {
      position: absolute; top: 14px; left: 14px; z-index: 10;
      padding: 6px 12px; border-radius: 8px;
      background: rgba(13, 17, 23, 0.72); color: #9ecbff;
      font-size: 12px; border: 1px solid rgba(255,255,255,0.1);
    }
  </style>
  <script type="importmap">
  {
    "imports": {
      "three": "/vendor/three/build/three.module.js",
      "three/addons/": "/vendor/three/examples/jsm/"
    }
  }
  </script>
</head>
<body>
  <div id="app"></div>
  <div id="status">Loading Blender scene.glb ...</div>
  <div id="hud">
    <button id="btnMode">Mode: WASD Free Roam (V)</button>
    <button id="btnAnim" class="secondary">Anim: Playing (P)</button>
    <button id="btnReset" class="secondary">Reset Spawn (R)</button>
    <span><kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd> Move · <kbd>Q</kbd>/<kbd>E</kbd> Down/Up · <kbd>Shift</kbd> Fast · Drag or Click Canvas to Look</span>
  </div>
  <script type="module">
    import * as THREE from 'three';
    import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

    const container = document.getElementById('app');
    const statusEl = document.getElementById('status');
    const btnMode = document.getElementById('btnMode');
    const btnAnim = document.getElementById('btnAnim');
    const btnReset = document.getElementById('btnReset');

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.92;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x88b4e3);
    scene.fog = new THREE.FogExp2(0x9ec0e4, 0.0022);

    // Balanced ambient + sun fallback (scaled down automatically when Blender lights exist)
    const hemi = new THREE.HemisphereLight(0xd6e8ff, 0x3f4a36, 0.65);
    scene.add(hemi);
    const sun = new THREE.DirectionalLight(0xfff0d4, 1.45);
    sun.position.set(45, 65, 35);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    sun.shadow.camera.near = 1;
    sun.shadow.camera.far = 260;
    const d = 85;
    sun.shadow.camera.left = -d; sun.shadow.camera.right = d;
    sun.shadow.camera.top = d; sun.shadow.camera.bottom = -d;
    scene.add(sun);

    const freeCam = new THREE.PerspectiveCamera(52, window.innerWidth / window.innerHeight, 0.1, 1500);
    freeCam.position.set(0, 3, 10);

    let blenderCam = null;
    let useBlenderCam = false;
    let mixer = null;
    let animPaused = false;
    let spawnPos = new THREE.Vector3(0, 3, 10);
    let spawnYaw = 0;
    let spawnPitch = -0.1;

    const euler = new THREE.Euler(0, 0, 0, 'YXZ');
    let yaw = 0, pitch = -0.1;
    const keys = new Set();
    let dragging = false;
    let lastX = 0, lastY = 0;

    function applyFreeCamPose() {
      euler.set(pitch, yaw, 0, 'YXZ');
      freeCam.quaternion.setFromEuler(euler);
    }

    function syncFromBlenderCam() {
      if (!blenderCam) return;
      blenderCam.updateMatrixWorld(true);
      const wp = new THREE.Vector3();
      const wq = new THREE.Quaternion();
      blenderCam.getWorldPosition(wp);
      blenderCam.getWorldQuaternion(wq);
      freeCam.position.copy(wp);
      const e = new THREE.Euler().setFromQuaternion(wq, 'YXZ');
      yaw = e.y;
      pitch = Math.max(-1.45, Math.min(1.45, e.x));
      spawnPos.copy(wp);
      spawnYaw = yaw;
      spawnPitch = pitch;
      applyFreeCamPose();
    }

    function setMode(trackMode) {
      useBlenderCam = Boolean(trackMode && blenderCam);
      btnMode.textContent = useBlenderCam ? 'Mode: Blender Camera Track (V)' : 'Mode: WASD Free Roam (V)';
    }

    btnMode.addEventListener('click', () => setMode(!useBlenderCam));
    btnAnim.addEventListener('click', () => {
      animPaused = !animPaused;
      btnAnim.textContent = animPaused ? 'Anim: Paused (P)' : 'Anim: Playing (P)';
    });
    btnReset.addEventListener('click', () => {
      freeCam.position.copy(spawnPos);
      yaw = spawnYaw;
      pitch = spawnPitch;
      applyFreeCamPose();
      setMode(false);
    });

    window.addEventListener('keydown', (e) => {
      keys.add(e.code);
      if (e.code === 'KeyV') setMode(!useBlenderCam);
      if (e.code === 'KeyP') btnAnim.click();
      if (e.code === 'KeyR') btnReset.click();
    });
    window.addEventListener('keyup', (e) => keys.delete(e.code));

    renderer.domElement.addEventListener('mousedown', (e) => {
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
    });
    window.addEventListener('mouseup', () => { dragging = false; });
    window.addEventListener('mousemove', (e) => {
      if (document.pointerLockElement === renderer.domElement) {
        if (useBlenderCam) setMode(false);
        yaw -= e.movementX * 0.0024;
        pitch = Math.max(-1.45, Math.min(1.45, pitch - e.movementY * 0.0024));
        applyFreeCamPose();
      } else if (dragging) {
        if (useBlenderCam) setMode(false);
        yaw -= (e.clientX - lastX) * 0.004;
        pitch = Math.max(-1.45, Math.min(1.45, pitch - (e.clientY - lastY) * 0.004));
        lastX = e.clientX;
        lastY = e.clientY;
        applyFreeCamPose();
      }
    });
    renderer.domElement.addEventListener('dblclick', () => {
      renderer.domElement.requestPointerLock?.();
    });

    window.addEventListener('resize', () => {
      const aspect = window.innerWidth / window.innerHeight;
      freeCam.aspect = aspect;
      freeCam.updateProjectionMatrix();
      if (blenderCam && blenderCam.isPerspectiveCamera) {
        blenderCam.aspect = aspect;
        blenderCam.updateProjectionMatrix();
      }
      renderer.setSize(window.innerWidth, window.innerHeight);
    });

    const loader = new GLTFLoader();
    loader.load(
      './scene.glb',
      (gltf) => {
        let meshCount = 0;
        let hasLights = false;
        gltf.scene.traverse((obj) => {
          if (obj.isMesh) {
            meshCount++;
            obj.castShadow = true;
            obj.receiveShadow = true;
          }
          if (obj.isLight) {
            hasLights = true;
            if (obj.isDirectionalLight) {
              obj.intensity = Math.min(obj.intensity, 2.0);
              obj.castShadow = true;
            } else if (obj.intensity > 12) {
              obj.intensity = Math.min(obj.intensity * 0.03, 4.0);
            }
          }
        });
        if (hasLights) {
          sun.intensity = 0.25;
          hemi.intensity = 0.5;
        }
        scene.add(gltf.scene);

        if (gltf.animations && gltf.animations.length > 0) {
          mixer = new THREE.AnimationMixer(gltf.scene);
          for (const clip of gltf.animations) {
            mixer.clipAction(clip).play();
          }
          mixer.update(0.01);
        }

        if (gltf.cameras && gltf.cameras.length > 0) {
          blenderCam = gltf.cameras[0];
          if (blenderCam.isPerspectiveCamera) {
            blenderCam.aspect = window.innerWidth / window.innerHeight;
            blenderCam.near = Math.max(0.05, blenderCam.near || 0.1);
            blenderCam.far = Math.max(1000, blenderCam.far || 1000);
            blenderCam.updateProjectionMatrix();
            freeCam.fov = Math.max(35, Math.min(75, blenderCam.fov || 50));
            freeCam.updateProjectionMatrix();
          }
          syncFromBlenderCam();
        } else {
          const box = new THREE.Box3().setFromObject(gltf.scene);
          const center = box.getCenter(new THREE.Vector3());
          const size = box.getSize(new THREE.Vector3()).length();
          freeCam.position.set(center.x, center.y + Math.max(3, size * 0.15), center.z + Math.max(8, size * 0.35));
          freeCam.lookAt(center);
          const e = new THREE.Euler().setFromQuaternion(freeCam.quaternion, 'YXZ');
          yaw = e.y; pitch = e.x;
          spawnPos.copy(freeCam.position); spawnYaw = yaw; spawnPitch = pitch;
        }
        statusEl.textContent = `Blender Scene Ready · ${meshCount} meshes · ${gltf.animations.length} animation track(s) · WASD Free Roam`;
      },
      undefined,
      (err) => {
        statusEl.style.color = '#ff7b72';
        statusEl.textContent = 'Failed to load scene.glb: ' + String(err);
      }
    );

    const clock = new THREE.Clock();
    const fwd = new THREE.Vector3();
    const right = new THREE.Vector3();
    const up = new THREE.Vector3(0, 1, 0);

    function animate() {
      requestAnimationFrame(animate);
      const dt = Math.min(clock.getDelta(), 0.05);
      if (mixer && !animPaused) mixer.update(dt);

      if (!useBlenderCam) {
        const moveW = keys.has('KeyW') || keys.has('ArrowUp');
        const moveS = keys.has('KeyS') || keys.has('ArrowDown');
        const moveA = keys.has('KeyA') || keys.has('ArrowLeft');
        const moveD = keys.has('KeyD') || keys.has('ArrowRight');
        const moveUp = keys.has('KeyE') || keys.has('Space');
        const moveDn = keys.has('KeyQ') || keys.has('KeyC');
        const speed = (keys.has('ShiftLeft') || keys.has('ShiftRight')) ? 18.0 : 6.5;

        freeCam.getWorldDirection(fwd);
        fwd.normalize();
        right.crossVectors(fwd, up).normalize();

        if (moveW) freeCam.position.addScaledVector(fwd, speed * dt);
        if (moveS) freeCam.position.addScaledVector(fwd, -speed * dt);
        if (moveD) freeCam.position.addScaledVector(right, speed * dt);
        if (moveA) freeCam.position.addScaledVector(right, -speed * dt);
        if (moveUp) freeCam.position.y += speed * dt;
        if (moveDn) freeCam.position.y -= speed * dt;
      }

      const activeCam = (useBlenderCam && blenderCam) ? blenderCam : freeCam;
      renderer.render(scene, activeCam);
    }
    animate();
  </script>
</body>
</html>
"""


def write_blender_wasd_viewer(scene_dir: Path | str, title: str = "XM-World Blender Scene") -> Path:
    """Write a self-contained WebGL WASD explorer (`explore.html`) loading `./scene.glb`."""
    sdir = Path(scene_dir).resolve()
    out_html = sdir / "explore.html"
    out_html.write_text(BLENDER_WASD_VIEWER_HTML.replace("__TITLE__", title), encoding="utf-8")
    return out_html


def _compose_2x2_grid(rgb: np.ndarray, normal: np.ndarray, depth: np.ndarray, semantic: np.ndarray) -> np.ndarray:
    h, w, _ = rgb.shape
    half_w, half_h = max(2, (w // 2) & ~1), max(2, (h // 2) & ~1)
    labels = [
        ("Shaded RGB", rgb),
        ("View-Space Normal", normal),
        ("Perceptual Depth", depth),
        ("ADE20K Semantic", semantic),
    ]
    tiles: list[Image.Image] = []
    for title, arr in labels:
        im = Image.fromarray(arr).resize((half_w, half_h), Image.Resampling.BILINEAR)
        draw = ImageDraw.Draw(im)
        draw.rectangle([(6, 6), (6 + 8 * len(title) + 12, 26)], fill=(12, 16, 24))
        draw.text((12, 10), title, fill=(240, 246, 252))
        tiles.append(im)
    canvas = Image.new("RGB", (half_w * 2, half_h * 2))
    canvas.paste(tiles[0], (0, 0))
    canvas.paste(tiles[1], (half_w, 0))
    canvas.paste(tiles[2], (0, half_h))
    canvas.paste(tiles[3], (half_w, half_h))
    return np.asarray(canvas, dtype=np.uint8)


def validate_blender_scene_quick(
    scene_dir: Path | str,
    diagnostic_png: Path | str | None = None,
    width: int = 960,
    height: int = 540,
) -> BlenderValidationReport:
    """Build `scene.blend` from `build_scene.py`, inspect metrics, and render 2x2 diagnostic_grid.png."""
    sdir = Path(scene_dir).resolve()
    try:
        blender_bin = find_blender_binary()
        bver = get_blender_version(blender_bin)
    except Exception as exc:
        return BlenderValidationReport(valid=False, fatal_error=str(exc))

    blend_path, build_sec, build_err = _run_blender_build(blender_bin, sdir)
    if build_err:
        return BlenderValidationReport(valid=False, fatal_error=build_err, build_sec=round(build_sec, 2), blender_version=bver)

    with tempfile.TemporaryDirectory(prefix="xm_blender_val_") as tmp:
        t0 = perf_counter()
        proc = subprocess.run(
            [
                str(blender_bin),
                "--background",
                str(blend_path),
                "--python-exit-code",
                "1",
                "--python",
                str(RENDER_PASSES_SCRIPT),
                "--",
                "--out-dir",
                tmp,
                "--width",
                str(width),
                "--height",
                str(height),
                "--frames",
                "24",
                "--passes",
                "shaded_rgb,normal,depth,semantic_ade20k",
                "--samples",
                "12",
                "--export-glb",
                str(sdir / "scene.glb"),
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )
        render_sec = perf_counter() - t0
        if (sdir / "scene.glb").is_file():
            write_blender_wasd_viewer(sdir, title=sdir.name)
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "")[-1200:]
            return BlenderValidationReport(
                valid=False,
                fatal_error=f"Blender pass render failed (exit {proc.returncode}): {err_tail}",
                build_sec=round(build_sec, 2),
                render_sec=round(render_sec, 2),
                blender_version=bver,
            )

        stats = json.loads((Path(tmp) / "stats.json").read_text(encoding="utf-8"))
        rgb = np.asarray(Image.open(Path(tmp) / "shaded_rgb" / "00000.png").convert("RGB"), dtype=np.uint8)
        normal = np.asarray(Image.open(Path(tmp) / "normal" / "00000.png").convert("RGB"), dtype=np.uint8)
        depth = np.asarray(Image.open(Path(tmp) / "depth" / "00000.png").convert("RGB"), dtype=np.uint8)
        sem = np.asarray(Image.open(Path(tmp) / "semantic_ade20k" / "00000.png").convert("RGB"), dtype=np.uint8)

        if diagnostic_png:
            grid = _compose_2x2_grid(rgb, normal, depth, sem)
            out_png = Path(diagnostic_png)
            out_png.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(grid).save(out_png)

        mesh_count = int(stats.get("mesh_count", 0))
        cam_travel = float(stats.get("camera_travel_m", 0.0))
        fatal = None
        if mesh_count < 3:
            fatal = f"Scene has too few visible meshes ({mesh_count})"
        elif float(rgb.std()) < 2.0:
            fatal = f"Rendered shaded_rgb appears blank/uniform (std={float(rgb.std()):.2f})"

        return BlenderValidationReport(
            valid=(fatal is None),
            fatal_error=fatal,
            mesh_count=mesh_count,
            triangle_count=int(stats.get("triangle_count", 0)),
            semantic_coverage_ratio=float(stats.get("semantic_coverage_ratio", 0.0)),
            semantic_classes=list(stats.get("semantic_classes", [])),
            camera_travel_m=cam_travel,
            camera_avg_speed_mps=float(stats.get("camera_avg_speed_mps", 0.0)),
            build_sec=round(build_sec, 2),
            render_sec=round(render_sec, 2),
            blender_version=bver,
        )


def _encode_png_seq_to_mp4(png_dir: Path, out_mp4: Path, width: int, height: int, fps: int, n_frames: int) -> None:
    writer = imageio_ffmpeg.write_frames(
        str(out_mp4),
        (width, height),
        fps=fps,
        codec="libx264",
        pix_fmt_out="yuv420p",
        output_params=["-crf", "18", "-preset", "fast"],
    )
    writer.send(None)
    for i in range(n_frames):
        arr = np.asarray(Image.open(png_dir / f"{i:05d}.png").convert("RGB"), dtype=np.uint8)
        writer.send(arr.tobytes())
    writer.close()


def record_blender_conditions(
    scene_dir: Path | str,
    output_dir: Path | str,
    profile_cfg: dict[str, Any],
    warmup_frames: int = 0,
    dit_prompt: str = "",
) -> dict[str, Any]:
    """Render all 5 pixel-aligned multi-condition MP4s + preview_grid.mp4 + camera_poses.json."""
    del warmup_frames
    sdir = Path(scene_dir).resolve()
    odir = Path(output_dir).resolve()
    odir.mkdir(parents=True, exist_ok=True)

    width = int(profile_cfg.get("width", 1280))
    height = int(profile_cfg.get("height", 720))
    fps = int(profile_cfg.get("fps", 24))
    duration_sec = float(profile_cfg.get("duration_sec", 5.0))
    n_frames = max(2, int(round(duration_sec * fps)))

    blender_bin = find_blender_binary()
    blend_path, build_sec, build_err = _run_blender_build(blender_bin, sdir)
    if build_err:
        raise RuntimeError(build_err)

    with tempfile.TemporaryDirectory(prefix="xm_blender_rec_") as tmp:
        t0 = perf_counter()
        proc = subprocess.run(
            [
                str(blender_bin),
                "--background",
                str(blend_path),
                "--python-exit-code",
                "1",
                "--python",
                str(RENDER_PASSES_SCRIPT),
                "--",
                "--out-dir",
                tmp,
                "--width",
                str(width),
                "--height",
                str(height),
                "--frames",
                f"1..{n_frames}",
                "--passes",
                "shaded_rgb,clay_greybox,normal,depth,semantic_ade20k",
                "--samples",
                "16",
                "--export-glb",
                str(sdir / "scene.glb"),
            ],
            capture_output=True,
            text=True,
            timeout=1200,
        )
        render_sec = perf_counter() - t0
        if (sdir / "scene.glb").is_file():
            write_blender_wasd_viewer(sdir, title=sdir.name)
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "")[-1500:]
            raise RuntimeError(f"Blender multi-condition render failed (exit {proc.returncode}): {err_tail}")

        tmp_p = Path(tmp)
        stats = json.loads((tmp_p / "stats.json").read_text(encoding="utf-8"))
        shutil.copyfile(tmp_p / "camera_poses.json", odir / "camera_poses.json")

        for pass_name in ("shaded_rgb", "clay_greybox", "normal", "depth", "semantic_ade20k"):
            _encode_png_seq_to_mp4(tmp_p / pass_name, odir / f"{pass_name}.mp4", width, height, fps, n_frames)

        # Build 2x2 preview_grid.mp4
        grid_w, grid_h = (width // 2 & ~1) * 2, (height // 2 & ~1) * 2
        gwriter = imageio_ffmpeg.write_frames(
            str(odir / "preview_grid.mp4"),
            (grid_w, grid_h),
            fps=fps,
            codec="libx264",
            pix_fmt_out="yuv420p",
            output_params=["-crf", "20", "-preset", "fast"],
        )
        gwriter.send(None)
        for i in range(n_frames):
            rgb = np.asarray(Image.open(tmp_p / "shaded_rgb" / f"{i:05d}.png").convert("RGB"), dtype=np.uint8)
            norm = np.asarray(Image.open(tmp_p / "normal" / f"{i:05d}.png").convert("RGB"), dtype=np.uint8)
            dep = np.asarray(Image.open(tmp_p / "depth" / f"{i:05d}.png").convert("RGB"), dtype=np.uint8)
            sem = np.asarray(Image.open(tmp_p / "semantic_ade20k" / f"{i:05d}.png").convert("RGB"), dtype=np.uint8)
            grid = _compose_2x2_grid(rgb, norm, dep, sem)
            gwriter.send(grid.tobytes())
        gwriter.close()

    manifest = {
        "engine": "blender",
        "blender_version": get_blender_version(blender_bin),
        "width": width,
        "height": height,
        "fps": fps,
        "num_frames": n_frames,
        "duration_sec": duration_sec,
        "build_sec": round(build_sec, 2),
        "render_sec": round(render_sec, 2),
        "dit_prompt": dit_prompt,
        "stats": stats,
        "files": {
            "shaded_rgb": "shaded_rgb.mp4",
            "clay_greybox": "clay_greybox.mp4",
            "normal": "normal.mp4",
            "depth": "depth.mp4",
            "semantic_ade20k": "semantic_ade20k.mp4",
            "preview_grid": "preview_grid.mp4",
            "camera_poses": "camera_poses.json",
        },
    }
    (odir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate or record XM-World Blender scenes.")
    parser.add_argument("--scene-dir", required=True, help="Directory containing build_scene.py")
    parser.add_argument("--output-dir", default="", help="Output directory for MP4 condition streams")
    parser.add_argument("--profile", default="720p_24fps", help="Capture profile from configs/capture_profiles.yaml")
    parser.add_argument("--validate-only", action="store_true", help="Only build, validate, and render diagnostic_grid.png")
    parser.add_argument("--diagnostic-png", default="", help="Optional path for diagnostic_grid.png")
    args = parser.parse_args()

    sdir = Path(args.scene_dir).resolve()
    if args.validate_only:
        diag = Path(args.diagnostic_png) if args.diagnostic_png else (sdir / "diagnostic_grid.png")
        rep = validate_blender_scene_quick(sdir, diag)
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
        raise SystemExit(0 if rep.valid else 1)

    prof_doc = yaml.safe_load((REPO_ROOT / "configs" / "capture_profiles.yaml").read_text(encoding="utf-8"))
    prof_cfg = prof_doc["profiles"][args.profile]
    odir = Path(args.output_dir).resolve() if args.output_dir else (sdir / f"conditions_{args.profile}")
    manifest = record_blender_conditions(sdir, odir, prof_cfg)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
