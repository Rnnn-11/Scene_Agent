"""Module 2: SceneVerse-SA Orchestrator — SceneAnything (arXiv:2611.25340) Algorithm 1 fused into 3DCodeVerse.

Pipeline:
  Stage 0: `sa_video_prep` -> `observations/` (frames, timestamps, contact_sheet, prior_layout.json)
  Stage 1: Scene-Owner agent -> `briefs/scene_graph.json`, `plan.json`, `src/scene.py`, `cameras_aligned.json`,
           and per-module self-contained `briefs/author_*.md` (with L0/L1/L2 + observed/inferred + 2-ref scale).
  Stage 2: Parallel Author subagents (ThreadPoolExecutor) -> each writes ONLY its assigned module
           (`src/env.py`, `src/assets/<family>.py`, `src/zones/<zone>.py`) with instant AST lint & local retry.
  Stage 3: 3DCodeVerse `run_bpy_scene.py` assembly -> targeted auto-repair for any failing stage ->
           Blender-native `audit_bpy_scene_bvh.py` (<3s, zero Chrome!) -> Cycles CUDA `render_sa_scene.py`
           (`orig_views/` + `novel_views/` + labeled montages).
  Stage 4: Revision loop (`r01..rN`): Scene-Owner inspects renders vs references + BVH audit ->
           declares surgical revision targeting only affected modules -> Parallel Authors edit ->
           Re-assemble -> Monotonic BVH gate -> Locked-exposure render -> Dual-Order Pairwise Blind Judge ->
           ACCEPT (promote & snapshot) or REJECT (rollback to parent).
  Stage 5: Final cinematic sequence render along animated `camera_track` + 360 novel orbit + `ffmpeg` MP4
           + optional relighting demo + curate accepted Family Generators into `library/`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Allow running directly as script
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(THIS_DIR.parent))

from scene_anything.sa_3d_layout import build_3d_layout, format_layout_brief_for_owner
from scene_anything.sa_codex import run_codex_mify
from scene_anything.sa_metric_calibration import (
    compute_two_reference_scale,
    load_ascii_ply,
    measure_pixel_segment_3d,
    render_gridded_keyframes_sheet,
    update_observations_scale,
)
from scene_anything.sa_pairwise_judge import (
    check_monotonic_audit,
    curate_accepted_library,
    run_dual_order_pairwise_judge,
)
from scene_anything.sa_video_prep import make_contact_sheet, prepare_observations
from scene_anything.sa_visual_metrics import build_side_by_side_mp4, evaluate_alignment


BLENDER52_RULES = """\
HARD BLENDER 5.2 LTS & 3DCODEVERSE SANDBOX RULES (MUST FOLLOW 100%):
1. Coordinate frame: Z-up, -Y forward, meters. `height_at(x, y)` in `src/env.py` returns terrain Z.
2. NEVER use `mat.use_nodes = True` (materials always have nodes in Blender 5.2; assigning raises/lints error).
3. NEVER use `sky.sky_type = 'NISHITA'` (removed in Blender 5.0; use `'MULTIPLE_SCATTERING'` or World Background/Volume).
4. NEVER use `bpy.ops.render.*`, `bpy.ops.wm.*`, `bpy.ops.export_*`, `bpy.ops.import_*`, `bpy.data.cameras.new`,
   `bpy.ops.object.camera_add`, `bpy.app.handlers`, `os`, `sys`, `pathlib`, `open()`, `subprocess`, or `scene.frame_set`.
5. NEVER call `bpy.ops.mesh.primitive_*` inside loops! Build all procedural geometry with `bmesh` + `bpy.data.meshes.new`
   + `bpy.data.objects.new` and link via `ctx.collection.objects.link(obj)` (or collection instances `obj.instance_type = 'COLLECTION'`).
6. Deterministic randomness ONLY: use `rng = ctx.rng(seed)` (never bare `random.*` or unseeded `np.random.*`).
7. Animation ONLY via keyframes (`obj.keyframe_insert(data_path=..., frame=ctx.frame(t))`) or simple drivers on `frame`.
8. SceneAnything Provenance & LOD Custom Properties: tag EVERY top-level created object with:
     obj["c3d_lod"] = "L0" | "L1" | "L2"
     obj["c3d_provenance"] = "observed" | "inferred"
   For intentional lights / plasma beams / headlights / glowing vents, also set `obj["c3d_emissive"] = True`.
   For terrain / ground / road meshes, include "terrain", "ground", "icefield", or "road" in the object name (or `obj["c3d_ground"] = True`).
9. Physical materials only: diffuse albedo luminance in [0.02, 0.90]; NO non-light Emission > 1.0; NO copied image files.
10. Keep `src/env.py` defining `height_at(x, y) -> float` and `build_env(ctx) -> dict`.
    Keep `src/assets/<snake>.py` defining `build_<snake>(ctx, variant=0) -> bpy.types.Collection` (built at origin, base on z=0, facing -Y).
    Keep `src/zones/<snake>.py` defining `build(ctx) -> bpy.types.Collection` (placing `ctx.assets['<snake>']` as collection instances or custom zone meshes, seated accurately on `ctx.height_at(x, y)`).
11. STRICT WORKSPACE BOUNDARY & NO SELF-RENDERING: NEVER read, list, or search ANY directory outside the current workspace directory (NEVER touch `/opt`, `/usr/local`, `/etc`, `/root`, or parent directories). NEVER invoke or search for `blender` yourself — the harness automatically runs AST lint, Blender 5.2 assembly, BVH audit, and Cycles GPU rendering immediately after you write your file!
"""


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if m:
        return json.loads(m.group(1))
    m = re.search(r"(\{.*\})", text, re.S)
    if m:
        return json.loads(m.group(1))
    raise ValueError(f"Failed to parse JSON from output:\n{text[-800:]}")


def _to_snake(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    s2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1)
    return re.sub(r"[^a-z0-9]+", "_", s2.lower()).strip("_")


def _to_pascal(name: str) -> str:
    parts = re.split(r"[^A-Za-z0-9]+", name)
    return "".join(p[:1].upper() + p[1:] for p in parts if p)


def _run_codex(
    *,
    codex_bin: str,
    model: str,
    effort: str,
    workdir: Path,
    prompt: str,
    images: list[Path] | None = None,
    sandbox: str = "workspace-write",
    timeout_s: int = 900,
    log_path: Path | None = None,
    env: dict[str, str] | None = None,
) -> tuple[str, float]:
    res = run_codex_mify(
        codex_bin=codex_bin,
        model=model,
        effort=effort,
        workdir=workdir,
        prompt=prompt,
        images=images,
        timeout_s=timeout_s,
        log_path=log_path,
    )
    return res["text"], float(res["elapsed_s"])


def _write_scene_py_from_graph(ws: Path, sg: dict[str, Any]) -> Path:
    """Fast local generation of 3DCodeVerse-compatible `src/scene.py` and `plan.json` (zero 124s CLI tax!)."""
    zones_map = {_to_snake(z["name"]): _to_pascal(z["name"]) for z in sg["zones"]}
    assets_map = {_to_snake(a["name"]): _to_pascal(a["name"]) for a in sg.get("assets", [])}
    cams = sg.get("cameras") or []

    def _fmt_table(d: dict[str, str]) -> str:
        if not d:
            return "{}"
        return "{\n" + "".join(f'    "{k}": "{v}",\n' for k, v in d.items()) + "}"

    cam_lines = []
    for c in cams:
        p = c["position"]
        l = c["look_at"]
        fov = float(c.get("fov", 42.0))
        cname = _to_snake(c["name"])
        cam_lines.append(
            f'    {{"name": "{cname}", "location": ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}), '
            f'"look_at": ({l[0]:.3f}, {l[1]:.3f}, {l[2]:.3f}), "fov": {fov:g}}},'
        )

    scene_py = (
        '"""src/scene.py — generated by SceneVerse-SA from briefs/scene_graph.json."""\n\n'
        f'ZONES = {_fmt_table(zones_map)}\n'
        f'ASSETS = {_fmt_table(assets_map)}\n'
        'HEROES = {}\n'
        'CAMERAS = [\n'
        + "\n".join(cam_lines)
        + "\n]\n"
    )
    (ws / "src").mkdir(parents=True, exist_ok=True)
    (ws / "src" / "assets").mkdir(parents=True, exist_ok=True)
    (ws / "src" / "zones").mkdir(parents=True, exist_ok=True)
    (ws / "src" / "assets" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "src" / "zones" / "__init__.py").write_text("", encoding="utf-8")
    out = ws / "src" / "scene.py"
    out.write_text(scene_py, encoding="utf-8")
    return out


def _fast_lint_file(py_path: Path, role: str, c3d_root: Path) -> list[str]:
    """Run 3DCodeVerse's exact AST scene_blender lint in <0.1s (without importing trimesh/scipy)."""
    harness_pkg = c3d_root / "harness"
    if str(harness_pkg) not in sys.path:
        sys.path.insert(0, str(harness_pkg))
    from codeverse3d.languages.scene_blender import lint_scene_source

    src = py_path.read_text(encoding="utf-8", errors="replace")
    findings = lint_scene_source(src, target=py_path.name, role=role)
    return [f"{f.target}: {f.message} -> {f.fix_hint}" for f in findings if f.severity.value == "error"]


def _build_scene_blender(
    ws: Path,
    *,
    blender_bin: str,
    c3d_root: Path,
    fps: int = 24,
    duration_s: float = 4.0,
    timeout_s: int = 360,
) -> dict[str, Any]:
    """Run 3DCodeVerse's isolated `run_bpy_scene.py` wrapper to assemble `artifacts/scene.blend`."""
    wrapper = c3d_root / "harness" / "codeverse3d" / "languages" / "wrappers" / "run_bpy_scene.py"
    out_dir = ws / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale outputs
    for f in ("bpy_build.json", "bpy_census.json", "scene.blend"):
        (out_dir / f).unlink(missing_ok=True)

    cmd = [
        blender_bin, "-b", "--factory-startup", "--python", str(wrapper), "--",
        "--scene", str(ws / "src" / "scene.py"),
        "--out", str(out_dir),
        "--basis", "1,0,0,0,0,1,0,-1,0",
        "--zone-key", "c3d_zone",
        "--fps", str(fps),
        "--times", f"0,{duration_s:g}",
        "--rlimit-gb", "24",
        "--seed", "0",
    ]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=str(ws), capture_output=True, text=True, timeout=timeout_s)
    elapsed = round(time.monotonic() - t0, 2)
    report_p = out_dir / "bpy_build.json"
    report = json.loads(report_p.read_text(encoding="utf-8")) if report_p.is_file() else {}
    return {
        "ok": proc.returncode == 0 and (out_dir / "scene.blend").is_file() and not report.get("errors"),
        "returncode": proc.returncode,
        "elapsed_s": elapsed,
        "blend_path": str(out_dir / "scene.blend"),
        "errors": report.get("errors") or [],
        "warnings": report.get("warnings") or [],
        "stderr_tail": proc.stderr[-1000:],
    }


def _run_bvh_audit(ws: Path, *, blender_bin: str, out_json: Path, timeout_s: int = 180) -> dict[str, Any]:
    wrapper = THIS_DIR / "wrappers" / "audit_bpy_scene_bvh.py"
    blend = ws / "artifacts" / "scene.blend"
    cmd = [
        blender_bin, "-b", "--factory-startup", str(blend),
        "--python", str(wrapper), "--",
        "--out", str(out_json),
    ]
    proc = subprocess.run(cmd, cwd=str(ws), capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0 or not out_json.is_file():
        raise RuntimeError(f"BVH audit failed (exit {proc.returncode}): {proc.stderr[-800:]}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def _compute_novel_orbit_views(sg: dict[str, Any], out_dir: Path) -> list[dict[str, Any]]:
    """Generate 4 diverse novel views (elevated 3/4, opposite side, high overview, low hero close-up)."""
    b = sg.get("detailed_bounds") or {"center": [0, 0, 15], "extents": [160, 200, 80]}
    cx, cy, cz = [float(x) for x in b["center"]]
    ex, ey, ez = [float(x) for x in b["extents"]]
    rad = max(25.0, 0.72 * math.hypot(ex, ey))
    target = [cx, cy, max(cz * 0.45, 5.0)]
    specs = [
        ("novel_front_right", 35.0, 22.0, 1.05, 42.0),
        ("novel_side_left", -75.0, 18.0, 0.95, 42.0),
        ("novel_rear_inferred", 155.0, 25.0, 1.15, 45.0),
        ("novel_high_overview", 25.0, 34.0, 1.15, 50.0),
    ]
    views = []
    for name, az_d, el_d, r_mul, fov in specs:
        az = math.radians(az_d)
        el = math.radians(el_d)
        d = rad * r_mul
        px = cx + d * math.cos(el) * math.sin(az)
        py = cy - d * math.cos(el) * math.cos(az)
        pz = target[2] + d * math.sin(el)
        views.append({
            "name": name,
            "path": str(out_dir / f"{name}.png"),
            "position": [round(px, 2), round(py, 2), round(pz, 2)],
            "look_at": [round(x, 2) for x in target],
            "fov": fov,
            "time_s": 0.0,
        })
    return views


def _build_render_job_dict(
    sg: dict[str, Any],
    *,
    out_dir: Path,
    preset: str = "draft",
    exposure: float = 0.0,
    fog_glow: bool = True,
    relight: dict[str, Any] | None = None,
    sequence_frames: int = 0,
    seq_stride: int = 1,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    orig_dir = out_dir / "orig_views"
    novel_dir = out_dir / "novel_views"
    orig_dir.mkdir(parents=True, exist_ok=True)
    novel_dir.mkdir(parents=True, exist_ok=True)

    views: list[dict[str, Any]] = []
    track = sg.get("camera_track") or []
    if track:
        for idx, kf in enumerate(track):
            v: dict[str, Any] = {
                "name": f"orig_{idx:02d}",
                "path": str(orig_dir / f"orig_{idx:02d}.png"),
                "position": kf["position"],
                "look_at": kf["look_at"],
                "fov": kf.get("fov", 40.0),
                "time_s": kf.get("t", 0.0),
            }
            if kf.get("matrix_world"):
                v["matrix_world"] = kf["matrix_world"]
            views.append(v)
    else:
        for idx, c in enumerate(sg.get("cameras") or []):
            v = {
                "name": f"orig_{idx:02d}_{_to_snake(c['name'])}",
                "path": str(orig_dir / f"orig_{idx:02d}.png"),
                "position": c["position"],
                "look_at": c["look_at"],
                "fov": c.get("fov", 42.0),
                "time_s": 0.0,
            }
            if c.get("matrix_world"):
                v["matrix_world"] = c["matrix_world"]
            views.append(v)

    novel_views = _compute_novel_orbit_views(sg, novel_dir)
    if sequence_frames == 0:
        views.extend(novel_views)

    job: dict[str, Any] = {
        "preset": preset,
        "exposure": exposure,
        "fog_glow": fog_glow,
        "fps": int(round(float(sg.get("fps", 24)))),
        "views": views if sequence_frames == 0 else [],
        "result_path": str(out_dir / "render_result.json"),
    }
    if relight:
        job["relight"] = relight
    if sequence_frames > 0:
        if sg.get("exact_frames"):
            job["sequence"] = {
                "exact_frames": sg["exact_frames"],
                "stride": max(1, int(seq_stride)),
                "out_dir": str(out_dir / "sequence"),
            }
        elif track:
            job["sequence"] = {
                "keyframes": track,
                "num_frames": sequence_frames,
                "duration_s": float(sg.get("duration_s", 4.0)),
                "out_dir": str(out_dir / "sequence"),
            }
    return job


def _compose_render_montages(res: dict[str, Any], out_dir: Path, preset: str) -> dict[str, Any]:
    orig_paths = [Path(f["path"]) for f in res.get("frames", []) if f["name"].startswith("orig_") and Path(f["path"]).is_file()]
    novel_paths = [Path(f["path"]) for f in res.get("frames", []) if f["name"].startswith("novel_") and Path(f["path"]).is_file()]
    if orig_paths:
        res["montage_orig"] = str(make_contact_sheet(
            orig_paths, [p.stem for p in orig_paths], out_dir / "montage_orig.png",
            title=f"ORIGINAL CAMERA VIEWS ({preset})",
        ))
    if novel_paths:
        res["montage_novel"] = str(make_contact_sheet(
            novel_paths, [p.stem for p in novel_paths], out_dir / "montage_novel.png",
            title=f"NOVEL / INFERRED 360 VIEWS ({preset})",
        ))
    return res


def _run_unified_blender_session(
    ws: Path,
    sg: dict[str, Any],
    *,
    blender_bin: str,
    c3d_root: Path,
    rev_dir: Path,
    preset: str = "draft",
    exposure: float = 0.0,
    fog_glow: bool = True,
    parent_audit_path: Path | None = None,
    timeout_s: int = 1200,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    """Single Blender 5.2 launch: Build + Save .blend + BVH Audit + Monotonic Gate + Cycles GPU Render."""
    wrapper = THIS_DIR / "wrappers" / "sa_blender_session.py"
    rev_dir.mkdir(parents=True, exist_ok=True)
    render_out = rev_dir / "renders"
    audit_out = rev_dir / "bvh_audit.json"
    mono_out = rev_dir / "monotonic_check.json"
    sess_res_p = rev_dir / "session_result.json"

    rjob = _build_render_job_dict(sg, out_dir=render_out, preset=preset, exposure=exposure, fog_glow=fog_glow)
    sjob = {
        "workspace": str(ws),
        "c3d_root": str(c3d_root),
        "artifacts_dir": str(ws / "artifacts"),
        "fps": int(sg.get("fps", 24)),
        "duration_s": float(sg.get("duration_s", 4.0)),
        "audit_out": str(audit_out),
        "parent_audit_path": str(parent_audit_path) if parent_audit_path else None,
        "monotonic_out": str(mono_out),
        "render_job": rjob,
        "session_result_path": str(sess_res_p),
    }
    sjob_p = rev_dir / "session_job.json"
    sjob_p.write_text(json.dumps(sjob, indent=2), encoding="utf-8")

    cmd = [blender_bin, "-b", "--factory-startup", "--python", str(wrapper), "--", str(sjob_p)]
    proc = subprocess.run(cmd, cwd=str(ws), capture_output=True, text=True, timeout=timeout_s)
    if not sess_res_p.is_file():
        raise RuntimeError(f"Unified Blender session failed (exit {proc.returncode}): {proc.stderr[-1000:]}")
    sess = json.loads(sess_res_p.read_text(encoding="utf-8"))
    audit = json.loads(audit_out.read_text(encoding="utf-8")) if audit_out.is_file() else {}
    ren: dict[str, Any] | None = None
    ren_p = render_out / "render_result.json"
    if ren_p.is_file():
        ren = _compose_render_montages(json.loads(ren_p.read_text(encoding="utf-8")), render_out, preset)
    return sess, audit, ren


def _render_views(
    ws: Path,
    sg: dict[str, Any],
    *,
    blender_bin: str,
    out_dir: Path,
    preset: str = "draft",
    exposure: float = 0.0,
    fog_glow: bool = False,
    relight: dict[str, Any] | None = None,
    sequence_frames: int = 0,
    seq_stride: int = 1,
    timeout_s: int = 1800,
) -> dict[str, Any]:
    wrapper = THIS_DIR / "wrappers" / "render_sa_scene.py"
    blend = ws / "artifacts" / "scene.blend"
    job = _build_render_job_dict(
        sg, out_dir=out_dir, preset=preset, exposure=exposure,
        fog_glow=fog_glow, relight=relight, sequence_frames=sequence_frames, seq_stride=seq_stride,
    )
    job_path = out_dir / "render_job.json"
    job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")
    cmd = [
        blender_bin, "-b", "--factory-startup", str(blend),
        "--python", str(wrapper), "--", str(job_path),
    ]
    proc = subprocess.run(cmd, cwd=str(ws), capture_output=True, text=True, timeout=timeout_s)
    res_p = out_dir / "render_result.json"
    if proc.returncode != 0 or not res_p.is_file():
        raise RuntimeError(f"Render failed (exit {proc.returncode}): {proc.stderr[-800:]}")
    res = json.loads(res_p.read_text(encoding="utf-8"))
    if sequence_frames == 0:
        _compose_render_montages(res, out_dir, preset)
    return res


def _run_stage02_metric_calibration(
    ws: Path,
    prior_doc: dict[str, Any],
    *,
    mode: str,
    manual_scale: float,
    codex_bin: str,
    owner_model: str,
    env: dict[str, str],
) -> dict[str, Any]:
    """Stage 0.2 (SceneAnything Alg. 1 Line 2 & Sec. 3.2): Two-reference metric scale calibration -> updates O."""
    obs_dir = ws / "observations"
    cams_p = obs_dir / "cameras_aligned.json"
    ply_p = obs_dir / "pointcloud_prior.ply"
    if mode == "none" or not cams_p.is_file() or not ply_p.is_file():
        return prior_doc

    cams_doc = json.loads(cams_p.read_text(encoding="utf-8"))
    if not cams_doc.get("locked") or cams_doc.get("metric_calibrated"):
        return prior_doc

    if mode == "manual":
        if abs(float(manual_scale) - 1.0) > 1e-4:
            res = update_observations_scale(
                obs_dir,
                float(manual_scale),
                calibration_record={"mode": "manual", "scale_factor": float(manual_scale)},
            )
            print(
                f"[SA-SCALE] Manual calibration applied: s={res['scale_factor']}x "
                f"path={res['camera_path_length_m']}m reproj_diff={res['reprojection_invariance_max_px']}px",
                flush=True,
            )
            p_json = obs_dir / "prior_layout.json"
            if p_json.is_file():
                prior_doc = json.loads(p_json.read_text(encoding="utf-8"))
        return prior_doc

    # mode == "auto": Scene-Owner VLM picks 3 independent physical size references on gridded keyframes
    kf_frames = prior_doc.get("frames") or []
    kf_cams = cams_doc.get("cameras") or cams_doc.get("camera_track") or []
    if not kf_frames or not kf_cams:
        return prior_doc

    frame_paths = [Path(f["path"]) for f in kf_frames]
    labels = [str(f.get("label", f"kf_{i:02d}")) for i, f in enumerate(kf_frames)]
    grid_png = render_gridded_keyframes_sheet(frame_paths, labels, obs_dir / "scale_calibration_grid.png")
    img_w = int(cams_doc.get("width", 1280))
    img_h = int(cams_doc.get("height", 720))
    pts_w, _ = load_ascii_ply(ply_p)

    imgs = [grid_png]
    if prior_doc.get("topdown_prior") and Path(prior_doc["topdown_prior"]).is_file():
        imgs.append(Path(prior_doc["topdown_prior"]))

    diag = prior_doc.get("diagnostics") or {}
    cal_prompt = f"""You are the **Scene-Owner Agent** performing **Metric Scale Calibration** (SceneAnything Sec. 3.2, Algorithm 1 Line 2).
Feed-forward 3D priors (DA3/ViPE) often have an unknown global scale error (e.g. 0.14x or 2.5x).
We MUST recover the true global physical meter scale from **3 independent recognizable physical size references** visible in `scale_calibration_grid.png`.

Each tile `kf_00 .. kf_{len(kf_frames)-1:02d}` has a cyan 0.1-step normalized `(u, v)` coordinate grid (`u=0` left -> `1` right, `v=0` top -> `1` bottom).
Current raw prior summary: `camera_path_length={diag.get('camera_path_length_m')} raw units`, `bounds_extents={((diag.get('pointcloud_bounds_m') or {}).get('extents'))}`.

Pick **3 independent recognizable physical objects/features** whose real-world physical length in meters is well known (e.g. standing human ~1.75m, safety guardrail height ~1.10m, standard doorway ~2.1m, car/truck wheel/length, crane/building floor ~3.5-4.5m).
For EACH reference, specify:
- `kf_index`: integer tile index where the object is clearly visible and well-resolved (prefer foreground/midground with dense depth!)
- `p1_norm`: `[u1, v1]` normalized endpoint 1 (e.g. head/top)
- `p2_norm`: `[u2, v2]` normalized endpoint 2 (e.g. feet/bottom)
- `assumed_size_m`: known real-world physical length in meters

Return ONLY valid JSON:
```json
{{
  "references": [
    {{
      "name": "short_name",
      "kf_index": 0,
      "p1_norm": [0.42, 0.58],
      "p2_norm": [0.42, 0.69],
      "assumed_size_m": 1.75,
      "rationale": "Standing human marshal on foreground walkway"
    }}
  ]
}}
```
"""
    try:
        raw_out, _ = _run_codex(
            codex_bin=codex_bin,
            model=owner_model,
            effort="medium",
            workdir=ws,
            prompt=cal_prompt,
            images=imgs,
            sandbox="read-only",
            timeout_s=300,
            log_path=ws / "logs" / "owner_scale_calibration.log",
            env=env,
        )
        parsed = _extract_json(raw_out)
        measured_refs: list[dict[str, Any]] = []
        for r in parsed.get("references") or []:
            ki = max(0, min(len(kf_cams) - 1, int(r.get("kf_index", 0))))
            p1 = r.get("p1_norm") or [0.5, 0.5]
            p2 = r.get("p2_norm") or [0.5, 0.6]
            m = measure_pixel_segment_3d(
                pts_w,
                kf_cams[ki],
                (float(p1[0]), float(p1[1])),
                (float(p2[0]), float(p2[1])),
                img_w,
                img_h,
                normalized_coords=True,
            )
            if m.get("ok") and m["distance_raw"] > 1e-4:
                measured_refs.append({
                    "name": str(r.get("name", f"ref_{len(measured_refs)}")),
                    "kf_index": ki,
                    "assumed_size_m": float(r.get("assumed_size_m", 0.0)),
                    "measured_raw": float(m["distance_raw"]),
                    "rationale": str(r.get("rationale", "")),
                    "measurement": m,
                })

        cal = compute_two_reference_scale(measured_refs, max_disagreement_ratio=1.45)
        (obs_dir / "scale_calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
        print(
            f"[SA-SCALE] Auto two-ref calibration: agreed={cal['agreed']} scale={cal['scale_factor']}x "
            f"ratio={cal['agreement_ratio']} pair={cal.get('selected_pair')}",
            flush=True,
        )
        if cal["agreed"] and (cal["scale_factor"] < 0.92 or cal["scale_factor"] > 1.08):
            res = update_observations_scale(obs_dir, cal["scale_factor"], calibration_record=cal)
            print(
                f"[SA-SCALE] Updated O to 1:1 physical meters: s={res['scale_factor']}x "
                f"path={res['camera_path_length_m']}m reproj_diff={res['reprojection_invariance_max_px']}px",
                flush=True,
            )
            p_json = obs_dir / "prior_layout.json"
            if p_json.is_file():
                prior_doc = json.loads(p_json.read_text(encoding="utf-8"))
        elif cal["agreed"]:
            print("[SA-SCALE] Prior already near 1:1 physical meters (within ±8%); marking metric_calibrated.", flush=True)
            update_observations_scale(obs_dir, 1.0, calibration_record=cal)
            p_json = obs_dir / "prior_layout.json"
            if p_json.is_file():
                prior_doc = json.loads(p_json.read_text(encoding="utf-8"))
        else:
            print(f"[SA-SCALE] WARN: References did not reach <=1.45 agreement ({cal}); keeping unscaled prior.", flush=True)
    except Exception as exc:
        print(f"[SA-SCALE] WARN: Auto metric scale calibration skipped due to error: {exc}", flush=True)

    return prior_doc


def _run_stage03_layout_extraction(
    ws: Path,
    prior_doc: dict[str, Any],
    *,
    c3d_root: Path,
    geom_python: str | None,
    mask2former_weights: str | None,
    sam_weights: str | None,
    gdino_weights: str | None,
    seg_prompt: str | None,
    env: dict[str, str],
) -> dict[str, Any]:
    """Stage 0.3 (SceneAnything Alg. 1 Line 3 & Sec. 3.3): Build metric 3D scene layout + visibility LOD."""
    obs_dir = ws / "observations"
    if not (obs_dir / "cameras_aligned.json").is_file() or not (obs_dir / "pointcloud_prior.ply").is_file():
        return prior_doc

    need_geom_py = bool(mask2former_weights or sam_weights or gdino_weights)
    if need_geom_py:
        gpy = geom_python or str(c3d_root / ".venv_geom" / "bin" / "python")
        if Path(gpy).is_file() and Path(gpy).resolve() != Path(sys.executable).resolve():
            cmd = [gpy, "-m", "scene_anything.sa_3d_layout", "--obs-dir", str(obs_dir)]
            if mask2former_weights:
                cmd += ["--mask2former-weights", str(mask2former_weights)]
            if sam_weights:
                cmd += ["--sam-weights", str(sam_weights)]
            if gdino_weights:
                cmd += ["--gdino-weights", str(gdino_weights)]
            if seg_prompt:
                cmd += ["--seg-prompt", str(seg_prompt)[:800]]
            sub_env = env.copy()
            sub_env["HF_HUB_OFFLINE"] = "1"
            sub_env["TRANSFORMERS_OFFLINE"] = "1"
            sa_ext_parent = str(Path(__file__).resolve().parent.parent)
            sub_env["PYTHONPATH"] = f"{sa_ext_parent}:{sub_env.get('PYTHONPATH', '')}".rstrip(":")
            proc = subprocess.run(cmd, env=sub_env)
            if proc.returncode == 0 and (obs_dir / "prior_layout.json").is_file():
                return json.loads((obs_dir / "prior_layout.json").read_text(encoding="utf-8"))

    build_3d_layout(
        obs_dir,
        mask2former_weights=mask2former_weights,
        sam_weights=sam_weights,
        gdino_weights=gdino_weights,
        seg_prompt=seg_prompt,
    )
    p_json = obs_dir / "prior_layout.json"
    if p_json.is_file():
        prior_doc = json.loads(p_json.read_text(encoding="utf-8"))
    return prior_doc


def _run_scene_owner_plan(
    ws: Path,
    *,
    prompt_text: str,
    prior_doc: dict[str, Any],
    library_dir: Path,
    codex_bin: str,
    owner_model: str,
    owner_effort: str,
    env: dict[str, str],
) -> dict[str, Any]:
    """Stage 1: Scene-Owner inspects observations, calibrates metric scale, plans L0/L1/L2, writes briefs."""
    lessons_p = library_dir / "lessons.md"
    lessons_txt = lessons_p.read_text(encoding="utf-8")[:3000] if lessons_p.is_file() else "(none yet)"
    ref_images = [Path(prior_doc["contact_sheet"])] if (prior_doc.get("contact_sheet") and Path(prior_doc["contact_sheet"]).is_file()) else []
    locked_cams_doc: dict[str, Any] | None = None
    locked_prior_block = ""
    if prior_doc.get("cameras_locked") and prior_doc.get("cameras_aligned_path"):
        cpath = Path(prior_doc["cameras_aligned_path"])
        if cpath.is_file():
            locked_cams_doc = json.loads(cpath.read_text(encoding="utf-8"))
        if prior_doc.get("topdown_prior") and Path(prior_doc["topdown_prior"]).is_file():
            ref_images.append(Path(prior_doc["topdown_prior"]))
        layout_block = ""
        layout_p = Path(prior_doc["scene_layout_3d_path"]) if prior_doc.get("scene_layout_3d_path") else (ws / "observations" / "scene_layout_3d.json")
        if layout_p.is_file():
            layout_doc = json.loads(layout_p.read_text(encoding="utf-8"))
            layout_block = "\n" + format_layout_brief_for_owner(layout_doc) + "\n"
            bp_png = (layout_doc.get("visuals") or {}).get("layout_blueprint")
            if bp_png and Path(bp_png).is_file():
                ref_images.append(Path(bp_png))
            ov_png = (layout_doc.get("visuals") or {}).get("layout_anchors_overlay")
            if ov_png and Path(ov_png).is_file():
                ref_images.append(Path(ov_png))
        diag_summary = json.dumps(prior_doc.get("diagnostics") or {}, indent=2)
        kf_cam_summary = json.dumps(
            [
                {k: c[k] for k in ("index", "t", "position", "look_at", "fov") if k in c}
                for c in (locked_cams_doc.get("camera_track") or [])
            ],
            indent=2,
        ) if locked_cams_doc else "[]"
        cal_status = (
            f"ALREADY METRIC-CALIBRATED TO TRUE 1:1 PHYSICAL METERS (scale={locked_cams_doc.get('cumulative_scale_factor', 1.0)}x)"
            if (locked_cams_doc and locked_cams_doc.get("metric_calibrated"))
            else "RAW PRIOR UNITS — check scale carefully!"
        )
        locked_prior_block = f"""
## LOCKED GEOMETRIC PRIOR FROM VIPE / DEPTH ANYTHING 3 (DO NOT OVERRIDE CAMERAS!)
The camera trajectory and 3D world frame have ALREADY been recovered from the continuous movie shot,
gravity-aligned (+Z up, +Y cam0 forward, ground ~ z=0), and **{cal_status}**.
You are attached `contact_sheet.png`, `topdown_prior.png`, and (if available) `layout_blueprint.png` + `layout_anchors_overlay.png`!

### Camera Diagnostics & Point-Cloud Bounds (meters)
```json
{diag_summary}
```
{layout_block}
### Locked Keyframe Camera Poses (exact world coordinates & vertical FOV)
```json
{kf_cam_summary}
```

**HARD ALIGNMENT CONTRACT**:
- You MUST place, orient, and scale ALL hero structures, towers, ground planes, and props directly inside this exact recovered 3D coordinate frame (aligned to the discovered `dominant_facade_frame` yaw & 3D clusters, and strictly respecting the `camera_corridor` no-build safety envelope!) so that when rendered from these exact LOCKED cameras, every silhouette matches the reference frames pixel-for-pixel!
- Copy these exact keyframe camera poses into `cameras` and `camera_track` in `briefs/scene_graph.json` (the harness locks `cameras_aligned.json` and will ALWAYS render using the recovered ViPE/DA3 per-frame matrices).
- **EFFICIENCY & BOUNDARY RULE**: Keep any optional geometric/point-cloud check brief (at most 1-2 quick commands inside the current workspace only; NEVER write to `/tmp` or inspect outside the workspace) and promptly write `briefs/scene_graph.json` and all `briefs/author_*.md` files well within 8 minutes!
"""
    frame_info = json.dumps([{"index": f["index"], "t": f["t"], "label": f["label"]} for f in prior_doc["frames"]], indent=2)

    owner_prompt = f"""You are the **Scene-Owner Agent** of SceneVerse-SA (faithful implementation of SceneAnything arXiv:2611.25340 fused into 3DCodeVerse Blender 5.2).

## User Scene Goal
{prompt_text}

## Observation Keyframes
{frame_info}
(You are attached the observation contact sheet{", plus topdown_prior.png (3D point cloud & recovered camera frustums)" if locked_cams_doc else ""}.)
{locked_prior_block}
## Prior Lessons Library (Le)
{lessons_txt}

## Your Responsibilities (SceneAnything Sec. 3.2 - 3.5)
1. **Metric Scale & Gravity-Aligned World Frame**:
   - Establish a Z-up, -Y forward world coordinate system in meters.
   - Calibrate world scale using **2 independent recognizable physical size references** visible in the frames (record both in `scale_calibration`).
   - NOTE for mega-scale cinema scenes (like a colossal Planetary Engine on an icefield): use physically credible cinematic foreshortening / real architectural scale (e.g., foreground ice road & 12-wheel heavy transporters at true meter scale ~14m long x 4.8m wide x 5.2m tall, while midground/background Planetary Engine rises ~180–260m tall at y=+260..340m so Cycles camera framing, shadows, atmospheric haze, and 360-degree novel orbit all read as monumental without clipping!).
2. **Visibility-Driven LOD Decomposition (L0 / L1 / L2) + Provenance (`observed` vs `inferred`)**:
   - Split the world into:
     - `env` (`src/env.py`): continuous terrain/icefield/road surface with deterministic `height_at(x, y)`, sky/world atmosphere, volumetric snow/fog (moderate density so foreground & engine remain crisp!), sun/key directional lighting + plasma sky bounce.
     - 3 to 5 reusable **Family Generators** (`assets[]` -> `src/assets/<snake>.py`): each built at origin (base z=0, facing -Y) with rich procedural `bmesh` mechanical/architectural detail, tagged `L1` or `L2`.
     - 2 to 3 **Spatial Zones** (`zones[]` -> `src/zones/<snake>.py`): place collection instances of `ctx.assets[...]` seated precisely on `ctx.height_at(x, y)`, add `L0` procedural background/distant scatters & `inferred` rear/side completions, and keyframe rigid-body motion across `t = 0 .. duration_s`!
3. **Aligned Camera Track (`camera_track`)**:
   - Define 2 to 4 keyframes matching the reference frames' timestamps (`t=0.0`, `t=duration_s`, etc.), ensuring unobstructed sightlines, dramatic low-angle framing, and clear foreground-midground-background layering.
4. **Write Concrete Files Directly**:
   - Write `briefs/scene_graph.json` following the EXACT JSON schema below.
   - Write self-contained, number-rich Markdown briefs for each Author so parallel Authors can work independently WITHOUT seeing each other's code:
     - `briefs/author_env.md`
     - `briefs/author_asset_<snake>.md` (one per asset in `assets[]`)
     - `briefs/author_zone_<snake>.md` (one per zone in `zones[]`)
   - Every brief MUST specify exact world coordinates, exact `height_at(x, y)` contract (shared formula/road centerline!), exact dimensions in meters, material palette (linear RGB + metallic/roughness), lighting/emissive anchors, `c3d_lod` & `c3d_provenance` tagging, and animation keyframes!

## Exact Required Schema for `briefs/scene_graph.json`
```json
{{
  "title": "string",
  "summary": "one paragraph",
  "duration_s": 4.0,
  "fps": 24,
  "exposure": 0.0,
  "scale_calibration": [
    {{"reference": "object 1", "assumed_size_m": 5.2, "rationale": "..."}},
    {{"reference": "object 2", "assumed_size_m": 18.0, "rationale": "..."}}
  ],
  "detailed_bounds": {{"center": [0, 80, 35], "extents": [220, 320, 140]}},
  "shared_terrain_contract": "Exact mathematical road centerline x(y) and height_at(x,y) behavior shared between env and all zones.",
  "lighting_plan": "Sun azimuth/elevation, cold arctic ambient fill, cyan plasma beam illumination, warm amber headlight & engine vent contrast.",
  "assets": [
    {{
      "name": "PascalCaseName",
      "lod": "L2",
      "provenance": "observed",
      "approx_size_m": [width, depth, height],
      "description": "Concrete architectural/mechanical breakdown in meters"
    }}
  ],
  "zones": [
    {{
      "name": "PascalCaseZone",
      "lod": "L1",
      "provenance": "observed",
      "bbox": {{"center": [0, 0, 0], "extents": [100, 100, 50]}},
      "contents": ["AssetName1"],
      "motion": "What moves via keyframes from t=0 to t=duration_s",
      "description": "Layout in exact numbers"
    }}
  ],
  "cameras": [
    {{"name": "shot_wide", "position": [x, y, z], "look_at": [x, y, z], "fov": 38.0}}
  ],
  "camera_track": [
    {{"t": 0.0, "position": [x, y, z], "look_at": [x, y, z], "fov": 38.0}},
    {{"t": 4.0, "position": [x, y, z], "look_at": [x, y, z], "fov": 34.0}}
  ]
}}
```

Write `briefs/scene_graph.json` and ALL `briefs/author_*.md` files now inside the workspace, then finish with a brief JSON summary `{{"status": "planned", "files_written": [...]}}`.
"""

    (ws / "briefs").mkdir(parents=True, exist_ok=True)
    _run_codex(
        codex_bin=codex_bin,
        model=owner_model,
        effort=owner_effort,
        workdir=ws,
        prompt=owner_prompt,
        images=ref_images,
        sandbox="workspace-write",
        timeout_s=1800,
        log_path=ws / "logs" / "owner_plan.log",
        env=env,
    )
    sg_path = ws / "briefs" / "scene_graph.json"
    if not sg_path.is_file():
        raise FileNotFoundError("Scene-Owner did not write briefs/scene_graph.json")
    sg = json.loads(sg_path.read_text(encoding="utf-8"))
    if locked_cams_doc is not None:
        # Enforce locked recovered ViPE/DA3 per-frame camera trajectory
        sg["cameras"] = locked_cams_doc["cameras"]
        sg["camera_track"] = locked_cams_doc["camera_track"]
        sg["exact_frames"] = locked_cams_doc.get("exact_frames") or []
        sg["fps"] = locked_cams_doc.get("fps", sg.get("fps", 24))
        sg["duration_s"] = locked_cams_doc.get("duration_s", sg.get("duration_s", 4.0))
        sg_path.write_text(json.dumps(sg, indent=2), encoding="utf-8")
    else:
        (ws / "observations" / "cameras_aligned.json").write_text(
            json.dumps({"cameras": sg.get("cameras", []), "camera_track": sg.get("camera_track", [])}, indent=2),
            encoding="utf-8",
        )
    _write_scene_py_from_graph(ws, sg)
    return sg


def _run_single_author(
    *,
    ws: Path,
    role: str,
    name: str,
    target_rel: str,
    brief_path: Path,
    sg: dict[str, Any],
    ref_images: list[Path],
    codex_bin: str,
    c3d_root: Path,
    author_model: str,
    author_effort: str,
    env: dict[str, str],
    extra_feedback: str = "",
) -> dict[str, Any]:
    """Run one isolated Author subagent to write/repair a single Blender 5.2 module + AST lint gate."""
    brief_txt = brief_path.read_text(encoding="utf-8") if brief_path.is_file() else json.dumps(sg, indent=2)
    target_abs = ws / target_rel
    snake = _to_snake(name)

    if role == "env":
        sig = "define `height_at(x, y) -> float` AND `build_env(ctx) -> dict`."
    elif role == "asset":
        sig = f"define `build_{snake}(ctx, variant=0) -> bpy.types.Collection` (built at origin, base on z=0, facing -Y)."
    else:
        sig = "define `build(ctx) -> bpy.types.Collection` (link placed objects/instances into `ctx.collection`, seated via `ctx.height_at(x, y)`)."

    # Include src/env.py signature context for zones so they know exact env keys / height_at
    env_ctx = ""
    if role == "zone" and (ws / "src" / "env.py").is_file():
        env_ctx = "\n## Existing `src/env.py` (for exact `ctx.height_at` and `ctx.env` keys — DO NOT EDIT `src/env.py`)\n```python\n" + (ws / "src" / "env.py").read_text(encoding="utf-8")[:5000] + "\n```\n"

    existing_ctx = ""
    if extra_feedback and target_abs.is_file():
        existing_ctx = f"\n## Existing `{target_rel}` to revise surgically\n```python\n" + target_abs.read_text(encoding="utf-8")[:14000] + "\n```\n"

    prompt = f"""You are a specialist **Author Agent** in SceneVerse-SA (Blender 5.2 LTS pure procedural `bpy`/`bmesh`).
Your SOLE deliverable is ONE file: **`{target_rel}`** (DO NOT touch any other file in the workspace!).

## Required Module Signature
In `{target_rel}`, {sig}

## Shared Scene Context
- Title: {sg.get('title')}
- Duration: {sg.get('duration_s', 4.0)}s @ {sg.get('fps', 24)} fps (`ctx.frame(t)` gives frame index)
- Available Assets (`ctx.assets`): {[_to_snake(a['name']) for a in sg.get('assets', [])]}
- Shared Terrain Contract: {sg.get('shared_terrain_contract', '')}
- Lighting Plan: {sg.get('lighting_plan', '')}

## Your Author Brief (`{brief_path.name}`)
{brief_txt}
{env_ctx}
{existing_ctx}
{f"## REQUIRED REPAIRS / REVISION INSTRUCTIONS (FIX EVERY ITEM):{chr(10)}{extra_feedback}{chr(10)}" if extra_feedback else ""}

{BLENDER52_RULES}

## Quality Bar (Cinematic Film Grade)
- Craft rich, multi-layered procedural industrial/architectural geometry with beveled silhouettes, ribs, trusses, louvers, frames, bolt/plate bands, wheels/treads, and layered PBR materials (ShaderNodeTexNoise + Bump + metallic/roughness variation). NO lazy plain boxes!
- Complete unseen rear/side surfaces plausibly (marked `obj["c3d_provenance"] = "inferred"` where not directly visible in reference).
- Write ONLY `{target_rel}` now and keep it cleanly structured (~150-450 lines).
"""

    log_base = ws / "logs" / f"author_{role}_{snake}"
    t0 = time.monotonic()
    last_errors: list[str] = []

    for attempt in range(1, 3):
        p_now = prompt
        if last_errors:
            p_now += "\n## AST LINT ERRORS FROM PREVIOUS ATTEMPT (MUST FIX ALL):\n" + "\n".join(f"- {e}" for e in last_errors)
        try:
            _run_codex(
                codex_bin=codex_bin,
                model=author_model,
                effort=author_effort,
                workdir=ws,
                prompt=p_now,
                images=ref_images[:2],
                sandbox="workspace-write",
                timeout_s=1200,
                log_path=Path(f"{log_base}_try{attempt}.log"),
                env=env,
            )
        except RuntimeError:
            # If the Author already wrote a lint-clean file before hitting a transient 429 on its closing reply, accept it!
            if target_abs.is_file() and not _fast_lint_file(target_abs, role, c3d_root):
                last_errors = []
                break
            raise
        if not target_abs.is_file():
            last_errors = [f"{target_rel} was not created"]
            continue
        last_errors = _fast_lint_file(target_abs, role, c3d_root)
        if not last_errors:
            break

    return {
        "role": role,
        "name": name,
        "file": target_rel,
        "ok": target_abs.is_file() and len(last_errors) == 0,
        "lint_errors": last_errors,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "lines": len(target_abs.read_text(encoding="utf-8").splitlines()) if target_abs.is_file() else 0,
    }


def _snapshot_src(ws: Path, dst_dir: Path) -> None:
    src_snap = dst_dir / "src_snapshot"
    if src_snap.exists():
        shutil.rmtree(src_snap)
    shutil.copytree(ws / "src", src_snap)


def _restore_src(ws: Path, snap_dir: Path) -> None:
    src_snap = snap_dir / "src_snapshot"
    if not src_snap.is_dir():
        return
    if (ws / "src").exists():
        shutil.rmtree(ws / "src")
    shutil.copytree(src_snap, ws / "src")


def _stitch_mp4(seq_dir: Path, out_mp4: Path, fps: int = 24) -> Path:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", str(seq_dir / "frame_%04d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        str(out_mp4),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return out_mp4


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    t_all = time.monotonic()
    ws = Path(args.workspace).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    c3d_root = Path(args.c3d_root).resolve()
    library_dir = Path(args.library_dir).resolve()
    env = os.environ.copy()

    print(f"[SA-ORCH] workspace={ws} owner={args.owner_model}({args.owner_effort}) author={args.author_model}({args.author_effort}) workers={args.max_workers}")

    # Stage 0: Observations (Reuse precomputed prior OR Phase 2 ViPE+DA3 OR Phase 1 reference prep)
    if args.reuse_observations:
        src_obs = Path(args.reuse_observations).resolve()
        dst_obs = ws / "observations"
        if src_obs != dst_obs:
            if dst_obs.exists():
                shutil.rmtree(dst_obs)
            shutil.copytree(src_obs, dst_obs)
        obs_json = dst_obs / "prior_layout.json"
        if not obs_json.is_file():
            obs_json = dst_obs / "observations.json"
        if not obs_json.is_file():
            raise FileNotFoundError(f"--reuse-observations missing prior_layout.json: {dst_obs}")
        # Rewrite paths in prior_layout.json & cameras_aligned.json if copied from another workspace
        src_str, dst_str = str(src_obs), str(dst_obs)
        if src_str != dst_str:
            obs_txt = obs_json.read_text(encoding="utf-8").replace(src_str, dst_str)
            obs_json.write_text(obs_txt, encoding="utf-8")
            prior_doc = json.loads(obs_txt)
            cams_j = dst_obs / "cameras_aligned.json"
            if cams_j.is_file():
                cams_j.write_text(cams_j.read_text(encoding="utf-8").replace(src_str, dst_str), encoding="utf-8")
        else:
            prior_doc = json.loads(obs_json.read_text(encoding="utf-8"))
        # Also copy contact_sheet.png -> reference_contact_sheet.png so Studio & reviewers find both names
        if (dst_obs / "contact_sheet.png").is_file() and not (dst_obs / "reference_contact_sheet.png").is_file():
            shutil.copy2(dst_obs / "contact_sheet.png", dst_obs / "reference_contact_sheet.png")
        print(f"[SA-ORCH] Stage 0: Reused verified geometric prior from {src_obs} ({len(prior_doc.get('frames', []))} keyframes)", flush=True)
    elif args.geom_backend != "none":
        if not args.video:
            raise ValueError("--video is required when --geom-backend != none")
        geom_py = args.geom_python
        if not geom_py:
            cand_py = c3d_root / ".venv_geom" / "bin" / "python"
            geom_py = str(cand_py) if cand_py.is_file() else sys.executable
        vipe_bin = args.vipe_bin
        if vipe_bin == "vipe":
            cand_vipe = c3d_root / ".venv_geom" / "bin" / "vipe"
            if cand_vipe.is_file():
                vipe_bin = str(cand_vipe)

        if Path(geom_py).resolve() != Path(sys.executable).resolve():
            cmd = [
                geom_py, "-m", "scene_anything.sa_geom_prior",
                "--workspace", str(ws),
                "--video", str(Path(args.video).resolve()),
                "--backend", args.geom_backend,
                "--vipe-bin", vipe_bin,
                "--max-frames", str(args.max_prior_frames),
                "--scale-factor", str(args.scale_factor),
                "--process-res", str(args.da3_process_res),
            ]
            if args.da3_weights:
                cmd += ["--da3-weights", str(args.da3_weights)]
            if args.vipe_dir:
                cmd += ["--vipe-dir", str(Path(args.vipe_dir).resolve())]
            sub_env = env.copy()
            sa_ext_parent = str(Path(__file__).resolve().parent.parent)
            sub_env["PYTHONPATH"] = f"{sa_ext_parent}:{sub_env.get('PYTHONPATH', '')}".rstrip(":")
            print(f"[SA-ORCH] Stage 0: Launching isolated geom-prior via {geom_py} (backend={args.geom_backend})...", flush=True)
            proc = subprocess.run(cmd, env=sub_env)
            if proc.returncode != 0:
                raise RuntimeError(f"sa_geom_prior subprocess failed with exit code {proc.returncode}")
            prior_json_p = ws / "observations" / "prior_layout.json"
            if not prior_json_p.is_file():
                prior_json_p = ws / "observations" / "observations.json"
            prior_doc = json.loads(prior_json_p.read_text(encoding="utf-8"))
        else:
            from scene_anything.sa_geom_prior import run_geom_prior

            prior_doc = run_geom_prior(
                ws,
                video=Path(args.video).resolve(),
                backend=args.geom_backend,
                da3_weights=args.da3_weights,
                vipe_dir=Path(args.vipe_dir).resolve() if args.vipe_dir else None,
                vipe_bin=vipe_bin,
                max_frames=args.max_prior_frames,
                scale_factor=args.scale_factor,
                process_res=args.da3_process_res,
            )
    else:
        prior_doc = prepare_observations(
            ws,
            video=Path(args.video).resolve() if args.video else None,
            references=[Path(r).resolve() for r in args.references],
            num_keyframes=args.num_keyframes,
            duration_s=args.duration,
        )
    # Stage 0.2: Strict SceneAnything Alg. 1 Line 2 Metric Scale Calibration (updates O in place!)
    prior_doc = _run_stage02_metric_calibration(
        ws,
        prior_doc,
        mode=args.metric_scale_mode,
        manual_scale=args.scale_factor,
        codex_bin=args.codex_bin,
        owner_model=args.owner_model,
        env=env,
    )

    # Stage 0.3: Strict SceneAnything Alg. 1 Line 3 & Sec. 3.3 3D Scene Layout + Visibility-Driven LOD
    prior_doc = _run_stage03_layout_extraction(
        ws,
        prior_doc,
        c3d_root=c3d_root,
        geom_python=args.geom_python,
        mask2former_weights=args.mask2former_weights,
        sam_weights=args.sam_weights,
        gdino_weights=args.gdino_weights,
        seg_prompt=args.prompt,
        env=env,
    )

    ref_images = [Path(f["path"]) for f in prior_doc["frames"]]

    # Stage 1: Scene-Owner Plan + Briefs
    sg_path = ws / "briefs" / "scene_graph.json"
    if args.resume_from_plan and sg_path.is_file():
        sg = json.loads(sg_path.read_text(encoding="utf-8"))
        # Re-attach locked cameras if present
        cams_p = ws / "observations" / "cameras_aligned.json"
        if cams_p.is_file():
            cd = json.loads(cams_p.read_text(encoding="utf-8"))
            if cd.get("locked"):
                sg["cameras"] = cd["cameras"]
                sg["camera_track"] = cd["camera_track"]
                sg["exact_frames"] = cd.get("exact_frames") or []
                sg["fps"] = cd.get("fps", sg.get("fps", 24))
                sg["duration_s"] = cd.get("duration_s", sg.get("duration_s", 4.0))
        _write_scene_py_from_graph(ws, sg)
        print(f"[SA-ORCH] Reusing existing briefs/scene_graph.json ({len(sg.get('assets',[]))} assets, {len(sg.get('zones',[]))} zones)")
    else:
        print("[SA-ORCH] Stage 1: Running Scene-Owner planning & brief generation...")
        sg = _run_scene_owner_plan(
            ws,
            prompt_text=args.prompt,
            prior_doc=prior_doc,
            library_dir=library_dir,
            codex_bin=args.codex_bin,
            owner_model=args.owner_model,
            owner_effort=args.owner_effort,
            env=env,
        )
        print(f"[SA-ORCH] Scene-Owner planned {len(sg.get('assets',[]))} assets, {len(sg.get('zones',[]))} zones")

    # Stage 2: Parallel Authors
    # Step 2a: Run `env` + all `assets` in parallel (zones read `src/env.py` for exact `height_at`!)
    author_results: list[dict[str, Any]] = []
    if not args.skip_r00_authors:
        print("[SA-ORCH] Stage 2a: Parallel Authors building env + Family Generators...")
        stage2a_tasks = [("env", "env", "src/env.py", ws / "briefs" / "author_env.md")]
        for a in sg.get("assets", []):
            sn = _to_snake(a["name"])
            stage2a_tasks.append(("asset", a["name"], f"src/assets/{sn}.py", ws / "briefs" / f"author_asset_{sn}.md"))

        todo_2a = []
        for role, name, rel, bp in stage2a_tasks:
            p_abs = ws / rel
            if args.resume_existing_authors and p_abs.is_file() and not _fast_lint_file(p_abs, role, c3d_root):
                print(f"  [AUTHOR:REUSE] {rel} ok=True lines={len(p_abs.read_text(encoding='utf-8').splitlines())}")
            else:
                todo_2a.append((role, name, rel, bp))

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
            futs = [
                pool.submit(
                    _run_single_author,
                    ws=ws, role=role, name=name, target_rel=rel, brief_path=bp,
                    sg=sg, ref_images=ref_images, codex_bin=args.codex_bin, c3d_root=c3d_root,
                    author_model=args.author_model, author_effort=args.author_effort, env=env,
                )
                for role, name, rel, bp in todo_2a
            ]
            for fut in concurrent.futures.as_completed(futs):
                r = fut.result()
                author_results.append(r)
                print(f"  [AUTHOR] {r['file']} ok={r['ok']} lines={r['lines']} ({r['elapsed_s']}s)")

        # Step 2b: Parallel Authors building all Zones (now with `src/env.py` finalized!)
        print("[SA-ORCH] Stage 2b: Parallel Authors building Spatial Zones...")
        stage2b_tasks = []
        for z in sg.get("zones", []):
            sn = _to_snake(z["name"])
            stage2b_tasks.append(("zone", z["name"], f"src/zones/{sn}.py", ws / "briefs" / f"author_zone_{sn}.md"))

        todo_2b = []
        for role, name, rel, bp in stage2b_tasks:
            p_abs = ws / rel
            if args.resume_existing_authors and p_abs.is_file() and not _fast_lint_file(p_abs, role, c3d_root):
                print(f"  [AUTHOR:REUSE] {rel} ok=True lines={len(p_abs.read_text(encoding='utf-8').splitlines())}")
            else:
                todo_2b.append((role, name, rel, bp))

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
            futs = [
                pool.submit(
                    _run_single_author,
                    ws=ws, role=role, name=name, target_rel=rel, brief_path=bp,
                    sg=sg, ref_images=ref_images, codex_bin=args.codex_bin, c3d_root=c3d_root,
                    author_model=args.author_model, author_effort=args.author_effort, env=env,
                )
                for role, name, rel, bp in todo_2b
            ]
            for fut in concurrent.futures.as_completed(futs):
                r = fut.result()
                author_results.append(r)
                print(f"  [AUTHOR] {r['file']} ok={r['ok']} lines={r['lines']} ({r['elapsed_s']}s)")

    # Stage 3: Unified Single-Process Blender Session (Build + Repair + BVH Audit + Cycles Render)
    locked_exposure = float(sg.get("exposure", 0.0))

    def _run_round_session(tag: str, rev_dir: Path, parent_audit_p: Path | None = None) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
        sess, audit, ren = {}, {}, None
        for attempt in range(1, 3):
            sess, audit, ren = _run_unified_blender_session(
                ws, sg, blender_bin=args.blender_bin, c3d_root=c3d_root,
                rev_dir=rev_dir, preset=args.eval_preset, exposure=locked_exposure,
                fog_glow=True, parent_audit_path=parent_audit_p,
            )
            print(
                f"[SESSION:{tag} try={attempt}] build_ok={sess['build_ok']} errors={len(sess['build_errors'])} "
                f"rendered={sess['rendered']} total={sess['total_session_s']}s"
            )
            if audit:
                print(
                    f"[BVH:{tag}] ok={audit.get('ok')} meshes={audit['inventory']['mesh_instances']} "
                    f"tris={audit['inventory']['instanced_triangles']:,} defects={audit['defect_counts']} ({audit['duration_s']}s)"
                )
            if sess["build_ok"] or attempt == 2:
                break
            # Dispatch surgical repair ONLY for failing stages
            bad_stages = sess.get("build_errors") or []
            if not bad_stages:
                break
            repair_jobs = []
            seen_files: set[str] = set()
            for err in bad_stages:
                st = str(err.get("stage", ""))
                nm = str(err.get("name", ""))
                sn = _to_snake(nm)
                if st == "env":
                    rel, bp = "src/env.py", ws / "briefs" / "author_env.md"
                elif st == "asset":
                    rel, bp = f"src/assets/{sn}.py", ws / "briefs" / f"author_asset_{sn}.md"
                elif st == "zone":
                    rel, bp = f"src/zones/{sn}.py", ws / "briefs" / f"author_zone_{sn}.md"
                else:
                    continue
                if rel in seen_files:
                    continue
                seen_files.add(rel)
                fb = f"Blender 5.2 build error in {rel} (line {err.get('error_line')}): {err.get('error_type')}: {err.get('error_message')}\nTraceback:\n{err.get('traceback', '')[-1200:]}"
                repair_jobs.append((st, nm, rel, bp, fb))
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
                futs = [
                    pool.submit(
                        _run_single_author,
                        ws=ws, role=st, name=nm, target_rel=rel, brief_path=bp,
                        sg=sg, ref_images=ref_images, codex_bin=args.codex_bin, c3d_root=c3d_root,
                        author_model=args.author_model, author_effort=args.author_effort, env=env,
                        extra_feedback=fb,
                    )
                    for st, nm, rel, bp, fb in repair_jobs
                ]
                for f in concurrent.futures.as_completed(futs):
                    rr = f.result()
                    print(f"  [REPAIR] {rr['file']} ok={rr['ok']} ({rr['elapsed_s']}s)")
        return sess, audit, ren

    r00_dir = ws / "revisions" / "r00"
    r00_dir.mkdir(parents=True, exist_ok=True)
    if args.resume_from_r00_review and (r00_dir / "bvh_audit.json").is_file() and (r00_dir / "renders" / "render_result.json").is_file():
        audit_r00 = json.loads((r00_dir / "bvh_audit.json").read_text(encoding="utf-8"))
        render_r00 = _compose_render_montages(
            json.loads((r00_dir / "renders" / "render_result.json").read_text(encoding="utf-8")),
            r00_dir / "renders",
            args.eval_preset,
        )
        print(f"[SA-ORCH] Resuming from completed r00 (frames={len(render_r00['frames'])}, defects={audit_r00['defect_counts']})")
    else:
        sess_r00, audit_r00, render_r00 = _run_round_session("r00", r00_dir)
        if render_r00 is None:
            # Partial build fallback: render whatever built so visual debugging works
            render_r00 = _render_views(
                ws, sg, blender_bin=args.blender_bin, out_dir=r00_dir / "renders",
                preset=args.eval_preset, exposure=locked_exposure, fog_glow=True,
            )
        _snapshot_src(ws, r00_dir)
        shutil.copy2(ws / "artifacts" / "scene.blend", r00_dir / "scene.blend")
        print(f"[RENDER:r00] ok={render_r00['ok']} frames={len(render_r00['frames'])} total={render_r00['total_s']}s")

    def _eval_round_alignment(rev_dir: Path, ren_res: dict[str, Any]) -> dict[str, Any]:
        orig_frames = [f for f in ren_res.get("frames", []) if str(f["name"]).startswith("orig_")]
        align_pairs = []
        for idx, rf in enumerate(orig_frames):
            if idx < len(ref_images):
                align_pairs.append({"name": rf["name"], "ref": ref_images[idx], "render": Path(rf["path"])})
        if not align_pairs:
            return {}
        am = evaluate_alignment(align_pairs, rev_dir / "alignment")
        print(
            f"[ALIGN:{rev_dir.name}] EdgeIoU={am['mean_edge_iou']:.3f} SSIM={am['mean_ssim']:.3f} "
            f"RGB_MAE={am['mean_rgb_mae']:.3f} LumaDelta={am['mean_luma_delta']:+.3f} LPIPS={am['mean_lpips']}"
        )
        return am

    parent_align = _eval_round_alignment(r00_dir, render_r00)
    parent_tag = "r00"
    parent_dir = r00_dir
    parent_audit = audit_r00
    parent_render = render_r00
    revision_history: list[dict[str, Any]] = [
        {"round": "r00", "accepted": True, "audit": audit_r00["defect_counts"], "alignment": {k: parent_align.get(k) for k in ("mean_edge_iou", "mean_ssim", "mean_rgb_mae", "mean_lpips")}}
    ]

    # Stage 4: Scene-Owner Multi-Round Quantitative Re-Check Loop -> Targeted Revision -> Monotonic BVH Gate -> Dual-Order Pairwise Judge
    ROUND_FOCUS = {
        1: "ROUND 1 FOCUS (Macro Silhouette, Scale & Camera Alignment): Inspect alignment_diag.png (Red=Ref-Only, Cyan=Render-Only, Green=Aligned). Fix major structural scale, 3D placement, framing/proportion, and ground/horizon layout so hero silhouettes align tightly with the reference!",
        2: "ROUND 2 FOCUS (Missing Elements, Secondary Detail & Volumetrics): Add any missing mid/foreground structures, mechanical detailing, steam/smoke/exhaust plumes, and dense base/environmental dressing.",
        3: "ROUND 3+ FOCUS (Lighting, Sky/Atmosphere, Materials & Final Polish): Match exact daylight/shadow contrast, sky color & cloud banks, metallic/roughness weathering, and clean up remaining visual defects.",
    }
    for rev_idx in range(1, args.refine_rounds + 1):
        tag = f"r{rev_idx:02d}"
        rev_dir = ws / "revisions" / tag
        rev_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[SA-ORCH] Stage 4 ({tag}/{args.refine_rounds}): Scene-Owner quantitative re-check & targeted revision planning...")

        inspect_imgs = [Path(prior_doc["contact_sheet"])] if (prior_doc.get("contact_sheet") and Path(prior_doc["contact_sheet"]).is_file()) else []
        if parent_align.get("alignment_diag_png") and Path(parent_align["alignment_diag_png"]).is_file():
            inspect_imgs.append(Path(parent_align["alignment_diag_png"]))
        elif parent_render.get("montage_orig"):
            inspect_imgs.append(Path(parent_render["montage_orig"]))
        if parent_render.get("montage_novel"):
            inspect_imgs.append(Path(parent_render["montage_novel"]))

        focus_hint = ROUND_FOCUS.get(rev_idx, ROUND_FOCUS[3])
        rev_prompt = f"""You are the **Scene-Owner Agent** performing quantitative multi-round re-check `{tag}` (of `{args.refine_rounds}`) on current accepted scene `{parent_tag}`.

Attached images:
1. Reference observation contact sheet
2. `alignment_diag.png` — Side-by-Side [ORIGINAL MOVIE | 3D RENDER | OVERLAY EDGE DIFF (Green=Aligned, Red=Ref-Only, Cyan=Render-Only)]
3. Current `{parent_tag}` Novel 360 Views montage

## Quantitative Pixel Alignment Metrics (`{parent_tag}`)
```json
{json.dumps(parent_align, indent=2)}
```

## Deterministic BVH Audit Findings (`{parent_tag}`)
```json
{json.dumps({"inventory": parent_audit["inventory"], "lod_coverage": parent_audit["lod_coverage"], "defect_counts": parent_audit["defect_counts"], "findings": parent_audit["findings"]}, indent=2)}
```

## Previous Revision History
```json
{json.dumps(revision_history, indent=2)}
```

## {focus_hint}
Compare `{parent_tag}` renders and `alignment_diag.png` carefully against the reference frames.
Identify the top 2–4 highest-impact remaining defects (do NOT repeat an already-rejected revision identically!).
Declare ONE focused revision targeting ONLY the affected files (`src/env.py`, `src/assets/<snake>.py`, or `src/zones/<snake>.py`).
CRITICAL MONOTONIC GATE RULE: Your revision will be rejected automatically if severe BVH defects (`floating`, `interpenetration`, `missing_material`) increase relative to `{parent_tag}`. If you resize or move a hero asset, ALSO target the placing zone file to adjust nearby objects' clearances so zero new overlaps are introduced!
EFFICIENCY RULE: Inspect the attached images and JSON directly (at most 1-2 quick file reads if needed; do NOT run slow Python scripts) and return ONLY valid JSON promptly:
```json
{{
  "has_defects": true,
  "declared_revision": "One concise sentence describing this revision",
  "targets": [
    {{
      "role": "env" | "asset" | "zone",
      "name": "env or PascalCaseName",
      "file": "src/...",
      "instructions": "Exact surgical Blender geometry/material/lighting/placement instructions in meters and linear RGB"
    }}
  ],
  "lessons": ["One reusable construction lesson distilled from this review"]
}}
```
"""
        rev_plan_p = rev_dir / "revision_plan.json"
        if args.eval_existing_r01 and rev_idx == 1 and rev_plan_p.is_file():
            rev_plan = json.loads(rev_plan_p.read_text(encoding="utf-8"))
            print(f"[SA-ORCH] Reusing already-edited {tag} src/ + revision_plan.json: {rev_plan.get('declared_revision')}")
        else:
            rev_out, _ = _run_codex(
                codex_bin=args.codex_bin,
                model=args.owner_model,
                effort=args.owner_effort,
                workdir=ws,
                prompt=rev_prompt,
                images=inspect_imgs,
                sandbox="read-only",
                timeout_s=1200,
                log_path=ws / "logs" / f"owner_review_{tag}.log",
                env=env,
            )
            rev_plan = _extract_json(rev_out)
            rev_plan_p.write_text(json.dumps(rev_plan, indent=2), encoding="utf-8")
            if not rev_plan.get("has_defects") or not rev_plan.get("targets"):
                print(f"[SA-ORCH] Scene-Owner found no remaining defects at {tag}; stopping revision loop.")
                break

            # Dispatch targeted Authors in parallel
            targets = rev_plan["targets"]
            print(f"[SA-ORCH] {tag} declared revision: {rev_plan.get('declared_revision')} -> {len(targets)} target(s)")
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
                futs = []
                for t in targets:
                    role = str(t["role"])
                    name = str(t["name"])
                    rel = str(t["file"])
                    sn = _to_snake(name)
                    bp = (
                        ws / "briefs" / "author_env.md"
                        if role == "env"
                        else ws / "briefs" / f"author_{role}_{sn}.md"
                    )
                    futs.append(pool.submit(
                        _run_single_author,
                        ws=ws, role=role, name=name, target_rel=rel, brief_path=bp,
                        sg=sg, ref_images=ref_images, codex_bin=args.codex_bin, c3d_root=c3d_root,
                        author_model=args.author_model, author_effort=args.author_effort, env=env,
                        extra_feedback=str(t["instructions"]),
                    ))
                for f in concurrent.futures.as_completed(futs):
                    rr = f.result()
                    print(f"  [REV-AUTHOR:{tag}] {rr['file']} ok={rr['ok']} lines={rr['lines']} ({rr['elapsed_s']}s)")

        # Single-process Re-assemble + BVH audit + Monotonic check + Locked-exposure Render!
        sess_cand, cand_audit, cand_render = _run_round_session(tag, rev_dir, parent_audit_p=parent_dir / "bvh_audit.json")
        mono = sess_cand.get("monotonic") or check_monotonic_audit(parent_audit, cand_audit)
        if not mono["passed"] or cand_render is None:
            print(f"[GATE:{tag}] REJECTED by monotonic BVH audit / build failure: {mono.get('regressions')} -> rolling back to {parent_tag}")
            _restore_src(ws, parent_dir)
            shutil.copy2(parent_dir / "scene.blend", ws / "artifacts" / "scene.blend")
            revision_history.append({"round": tag, "accepted": False, "reason": "monotonic_regression", "mono": mono})
            continue

        # Dual-order anti-bias pairwise blind judge
        pairs: list[dict[str, Any]] = []
        p_by_name = {f["name"]: Path(f["path"]) for f in parent_render["frames"]}
        c_by_name = {f["name"]: Path(f["path"]) for f in cand_render["frames"]}
        for idx, (vname, p_img) in enumerate(p_by_name.items()):
            if vname not in c_by_name:
                continue
            grp = "original" if vname.startswith("orig_") else "novel"
            ref_match = ref_images[idx] if (grp == "original" and idx < len(ref_images)) else None
            pairs.append({
                "name": vname,
                "group": grp,
                "parent": p_img,
                "candidate": c_by_name[vname],
                "ref": ref_match,
            })

        verdict = run_dual_order_pairwise_judge(
            pairs=pairs,
            out_dir=rev_dir / "pairwise_judge",
            codex_bin=args.codex_bin,
            model=args.judge_model or args.owner_model,
            effort="medium",
            scene_goal=args.prompt,
            declared_revision=str(rev_plan.get("declared_revision", "")),
            env=env,
        )
        print(
            f"[PAIRWISE:{tag}] accepted={verdict['accepted']} "
            f"cand_wins={verdict['candidate_wins']} parent_wins={verdict['parent_wins']} "
            f"ties={verdict['ties_or_disagree']} p={verdict['sign_test_p']}"
        )

        cand_align = _eval_round_alignment(rev_dir, cand_render)

        if verdict["accepted"]:
            _snapshot_src(ws, rev_dir)
            shutil.copy2(ws / "artifacts" / "scene.blend", rev_dir / "scene.blend")
            parent_tag, parent_dir, parent_audit, parent_render, parent_align = tag, rev_dir, cand_audit, cand_render, cand_align
            curate_accepted_library(ws, library_dir, scene_name=ws.name, lessons=rev_plan.get("lessons"))
        else:
            print(f"[PAIRWISE:{tag}] REJECTED -> rolling back src/ to {parent_tag}")
            _restore_src(ws, parent_dir)
            shutil.copy2(parent_dir / "scene.blend", ws / "artifacts" / "scene.blend")

        revision_history.append({
            "round": tag,
            "accepted": verdict["accepted"],
            "declared_revision": rev_plan.get("declared_revision"),
            "verdict": {k: verdict[k] for k in ("candidate_wins", "parent_wins", "ties_or_disagree", "sign_test_p")},
            "audit": cand_audit["defect_counts"],
            "alignment": {k: cand_align.get(k) for k in ("mean_edge_iou", "mean_ssim", "mean_rgb_mae", "mean_lpips")},
        })

    # Stage 5: Final Cinema Film Sequence + Side-by-Side Real-vs-3D Compare MP4 + Optional Relighting Demo + Library Curation
    final_outputs: dict[str, Any] = {"accepted_round": parent_tag}
    shutil.copy2(parent_dir / "scene.blend", ws / "artifacts" / "scene.blend")
    curate_accepted_library(ws, library_dir, scene_name=ws.name)

    if args.final_seq_frames > 0:
        has_exact = bool(sg.get("exact_frames"))
        eff_stride = max(1, int(args.seq_stride))
        ef_sel = sg["exact_frames"][::eff_stride] if has_exact else []
        n_target = len(ef_sel) if has_exact else args.final_seq_frames
        if has_exact:
            dur_exact = float(ef_sel[-1].get("t", sg.get("duration_s", 8.0))) - float(ef_sel[0].get("t", 0.0))
            eff_fps = max(1.0, round(len(ef_sel) / max(0.5, dur_exact), 2)) if dur_exact > 0.2 else float(sg.get("fps", 24.0)) / eff_stride
        else:
            eff_fps = float(args.final_fps)
        print(f"[SA-ORCH] Stage 5: Rendering {n_target}-frame cinematic sequence (preset={args.final_preset}, exact_poses={has_exact}, fps={eff_fps:g})...")
        seq_res = _render_views(
            ws, sg, blender_bin=args.blender_bin, out_dir=ws / "artifacts" / "final_film",
            preset=args.final_preset, exposure=locked_exposure, fog_glow=True,
            sequence_frames=max(1, n_target), seq_stride=eff_stride, timeout_s=3600,
        )
        mp4 = _stitch_mp4(ws / "artifacts" / "final_film" / "sequence", ws / "artifacts" / "final_film.mp4", fps=max(1, int(round(eff_fps))))
        final_outputs["final_film_mp4"] = str(mp4)
        final_outputs["final_seq_render_s"] = seq_res["total_s"]
        final_outputs["final_fps"] = eff_fps
        print(f"[SA-ORCH] Final film stitched: {mp4} (render={seq_res['total_s']}s)")

        if has_exact:
            ef_sel = sg["exact_frames"][::eff_stride]
            ref_seq = [Path(e["frame_path"]) for e in ef_sel if e.get("frame_path") and Path(e["frame_path"]).is_file()]
            ren_seq = sorted((ws / "artifacts" / "final_film" / "sequence").glob("frame_*.png"))
            if ref_seq and ren_seq:
                sbs_mp4 = build_side_by_side_mp4(
                    ref_seq, ren_seq, ws / "artifacts" / "side_by_side_compare.mp4", fps=eff_fps,
                )
                final_outputs["side_by_side_compare_mp4"] = str(sbs_mp4)
                print(f"[SA-ORCH] Side-by-side comparison stitched: {sbs_mp4}")

    if args.relight_demo:
        print("[SA-ORCH] Rendering relighting demonstration (cold arctic dusk -> dramatic low golden dawn)...")
        rl_res = _render_views(
            ws, sg, blender_bin=args.blender_bin, out_dir=ws / "artifacts" / "relight_demo",
            preset=args.eval_preset, exposure=locked_exposure, fog_glow=True,
            relight={"azimuth_deg": 125.0, "elevation_deg": 11.0, "energy": 6.5, "color": [1.0, 0.72, 0.45]},
        )
        final_outputs["relight_montage"] = rl_res.get("montage_orig")

    # Auto-export web-ready preview_scene.glb for instant WASD exploration in XM-World Studio
    glb_exporter = Path("/mnt/images-ks3-hd/workspace/chenkaijin/Agent_tryout/Xiaomi-World/studio/export_glb_preview.py")
    if not glb_exporter.is_file():
        glb_exporter = Path(__file__).resolve().parent.parent / "studio" / "export_glb_preview.py"
    if glb_exporter.is_file() and (ws / "artifacts" / "scene.blend").is_file():
        out_glb = ws / "artifacts" / "preview_scene.glb"
        try:
            gproc = subprocess.run(
                [
                    args.blender_bin, "--background", "--factory-startup",
                    str(ws / "artifacts" / "scene.blend"),
                    "--python-exit-code", "1", "--python", str(glb_exporter),
                    "--", "--out", str(out_glb), "--max-tris", "350000",
                ],
                capture_output=True, text=True, timeout=240,
            )
            if gproc.returncode == 0 and out_glb.is_file():
                final_outputs["preview_scene_glb"] = str(out_glb)
                print(f"[SA-ORCH] Exported WebGL WASD preview: {out_glb} ({out_glb.stat().st_size / 1048576:.1f} MB)")
        except Exception as exc:
            print(f"[SA-ORCH] WARN: preview_scene.glb export skipped: {exc}")

    # Exact token aggregation across all Codex JSONL logs in logs/
    from scene_anything.sa_codex import parse_codex_jsonl
    tok_totals = {"input": 0, "uncached_input": 0, "cache_read": 0, "output": 0, "reasoning": 0, "total": 0, "turns": 0, "calls": 0}
    if (ws / "logs").is_dir():
        for lf in sorted((ws / "logs").glob("*.log")):
            try:
                _, t_cnt, t_dict = parse_codex_jsonl(lf.read_text(encoding="utf-8", errors="replace"))
                if t_cnt > 0 or t_dict.get("total", 0) > 0:
                    tok_totals["calls"] += 1
                    tok_totals["turns"] += t_cnt
                    for k in ("input", "uncached_input", "cache_read", "output", "reasoning", "total"):
                        tok_totals[k] += int(t_dict.get(k, 0))
            except Exception:
                pass

    summary = {
        "workspace": str(ws),
        "total_wall_s": round(time.monotonic() - t_all, 2),
        "owner_model": args.owner_model,
        "author_model": args.author_model,
        "tokens": tok_totals,
        "accepted_round": parent_tag,
        "final_inventory": parent_audit["inventory"],
        "final_lod_coverage": parent_audit["lod_coverage"],
        "final_provenance_coverage": parent_audit["provenance_coverage"],
        "final_defects": parent_audit["defect_counts"],
        "final_alignment": {k: parent_align.get(k) for k in ("mean_edge_iou", "mean_ssim", "mean_rgb_mae", "mean_lpips")} if parent_align else {},
        "author_results": author_results,
        "revision_history": revision_history,
        "final_outputs": final_outputs,
    }
    (ws / "sa_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[SA-ORCH] DONE in {summary['total_wall_s']}s -> {ws / 'sa_run_summary.json'}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="SceneVerse-SA Orchestrator (SceneAnything fused into 3DCodeVerse)")
    p.add_argument("--workspace", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--video", default=None)
    p.add_argument("--references", nargs="*", default=[])
    p.add_argument("--num-keyframes", type=int, default=6)
    p.add_argument("--duration", type=float, default=4.0)
    p.add_argument("--c3d-root", required=True, help="Path to 3dcodeverse root directory")
    p.add_argument("--library-dir", default=None, help="Shared Lg/Le reuse library directory")
    p.add_argument("--blender-bin", required=True)
    p.add_argument("--codex-bin", required=True)
    p.add_argument("--owner-model", default="nxai/gpt-6.2-astra")
    p.add_argument("--owner-effort", default="high")
    p.add_argument("--author-model", default="nxai/gpt-6.2-astra")
    p.add_argument("--author-effort", default="medium")
    p.add_argument("--judge-model", default=None)
    p.add_argument("--max-workers", type=int, default=2)
    p.add_argument("--refine-rounds", type=int, default=3)
    p.add_argument("--geom-backend", default="none", choices=["none", "vipe_da3", "da3", "vipe_dir"],
                   help="Phase 2 geometric prior backend: vipe_da3 (Lyra 2.0 1:1), da3 (standalone DA3), vipe_dir (precomputed ViPE)")
    p.add_argument("--da3-weights", default=None, help="Local path or HF id for Depth Anything 3 weights")
    p.add_argument("--vipe-dir", default=None, help="Precomputed ViPE output folder (pose/, intrinsics/, depth/)")
    p.add_argument("--vipe-bin", default="vipe", help="Path to vipe CLI executable")
    p.add_argument("--geom-python", default=None, help="Dedicated Python interpreter for ViPE/DA3 (auto-detects <c3d_root>/.venv_geom/bin/python)")
    p.add_argument("--reuse-observations", default=None, help="Reuse an already-verified observations/ directory (skip Stage 0 re-inference)")
    p.add_argument("--max-prior-frames", type=int, default=96, help="Max consecutive frames to invert per continuous shot")
    p.add_argument("--scale-factor", type=float, default=1.0, help="Optional metric scale multiplier for prior")
    p.add_argument("--metric-scale-mode", default="auto", choices=["auto", "manual", "none"],
                   help="SceneAnything Alg.1 L2 metric scale calibration: auto (VLM 2-ref), manual (--scale-factor), or none")
    p.add_argument("--mask2former-weights", default=None, help="Optional local Mask2Former weights directory (Sec. 3.3 full semantics)")
    p.add_argument("--sam-weights", default=None, help="Optional local SAM 2.1 / SAM 3.1 weights path (Sec. 3.3 instance lifting)")
    p.add_argument("--gdino-weights", default=None, help="Optional local GroundingDINO weights directory (open-vocab boxes for SAM 2.1)")
    p.add_argument("--da3-process-res", type=int, default=504, help="DA3 processing resolution")
    p.add_argument("--seq-stride", type=int, default=1, help="Frame stride for exact-pose Stage 5 video (1=full native 24fps)")
    p.add_argument("--eval-preset", default="draft", choices=["draft", "judge", "final"])
    p.add_argument("--final-preset", default="judge", choices=["draft", "judge", "final"])
    p.add_argument("--final-seq-frames", type=int, default=24)
    p.add_argument("--final-fps", type=int, default=12)
    p.add_argument("--relight-demo", action="store_true")
    p.add_argument("--resume-from-plan", action="store_true")
    p.add_argument("--skip-r00-authors", action="store_true")
    p.add_argument("--resume-from-r00-review", action="store_true")
    p.add_argument("--eval-existing-r01", action="store_true")
    p.add_argument("--resume-existing-authors", action="store_true")
    args = p.parse_args()
    if not args.library_dir:
        args.library_dir = str(Path(args.c3d_root).resolve() / "sa_library")
    run_pipeline(args)


if __name__ == "__main__":
    main()
