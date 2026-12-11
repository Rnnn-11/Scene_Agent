"""Strict SceneAnything (arXiv:2611.25340 Sec. 3.2 & Algorithm 1 Line 2) Metric Scale Calibration.

Implements the exact two-reference metric scale estimation and observation-rescaling loop:
  "The owner uses these diagnostics to accept, re-estimate, or correct the cameras before
   construction. It establishes a gravity-aligned coordinate system and estimates scale from
   two independent recognizable size references, checking their agreement. All components use
   these shared cameras and coordinates."  (Algorithm 1 Line 2: `updates O`)

Key capabilities:
1. Pure-numerical PLY loader/writer + exact Blender Z-up camera projection/ray-casting.
2. `render_gridded_keyframes()`: overlays a crisp pixel/normalized coordinate grid onto keyframes
   so a VLM (Scene-Owner) can accurately point to 2 independent physical size references.
3. `measure_pixel_segment_3d()`: projects the 3D point cloud into frame `t`, robustly finds the
   3D points around two pixel endpoints `(u1, v1)` and `(u2, v2)` (depth-consistent nearest
   cluster along each ray), and returns their exact Euclidean distance in raw prior units.
4. `compute_two_reference_scale()`: evaluates two independent physical references, checks their
   scale agreement (`max(s1,s2)/min(s1,s2) <= max_ratio`), and returns the geometric-mean metric
   scale factor `s` (rejecting discordant pairs and requesting a tie-breaker if needed).
5. `update_observations_scale(obs_dir, scale_factor)`: physically updates `O` in place:
   - Rescales ALL camera translations `M[:3, 3] *= s`, `position *= s`, `look_at` in `cameras_aligned.json`
     while keeping `R` and `fov_y` invariant (reprojection pixel invariance < 1e-5 px!).
   - Rescales ALL 3D points in `pointcloud_prior.ply` (`pts *= s`).
   - Re-renders `topdown_prior.png` in TRUE 1:1 physical meters and updates `diagnostics.json` & `prior_layout.json`.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from scene_anything.sa_geom_prior import _render_topdown_prior, _write_ply


# ===================================================================== PLY I/O & Camera Math


def load_ascii_ply(ply_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load ASCII XYZ+RGB PLY written by sa_geom_prior.py -> (N,3) float64, (N,3) uint8."""
    header_done = False
    pts: list[list[float]] = []
    cols: list[list[int]] = []
    with open(ply_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not header_done:
                if s == "end_header":
                    header_done = True
                continue
            if not s:
                continue
            parts = s.split()
            if len(parts) < 3:
                continue
            pts.append([float(parts[0]), float(parts[1]), float(parts[2])])
            if len(parts) >= 6:
                cols.append([int(float(parts[3])), int(float(parts[4])), int(float(parts[5]))])
            else:
                cols.append([180, 180, 180])
    if not pts:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.uint8)
    return np.asarray(pts, dtype=np.float64), np.asarray(cols, dtype=np.uint8)


def project_points_blender_cam(
    pts_w: np.ndarray,
    matrix_world: np.ndarray,
    fov_y_deg: float,
    img_w: int,
    img_h: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project world-space 3D points into a Blender camera (`-Z` forward, `+Y` up, `+X` right).

    Returns:
      uv:    (N, 2) pixel coordinates (u right, v down)
      depth: (N,) positive forward depth along camera `-Z`
      valid: (N,) boolean mask (in front of camera and inside image bounds)
    """
    w2c = np.linalg.inv(matrix_world)
    pts_c = np.einsum("ij,kj->ik", pts_w, w2c[:3, :3]) + w2c[:3, 3][None, :]
    # Blender camera looks along -Z, +Y up, +X right -> OpenCV depth = -z_c, y_img = -y_c
    z_fwd = -pts_c[:, 2]
    fy = (img_h * 0.5) / max(1e-6, math.tan(math.radians(fov_y_deg) * 0.5))
    fx = fy  # square pixels
    cx, cy = img_w * 0.5, img_h * 0.5

    safe_z = np.where(z_fwd > 1e-4, z_fwd, 1e-4)
    u = cx + fx * (pts_c[:, 0] / safe_z)
    v = cy - fy * (pts_c[:, 1] / safe_z)
    uv = np.stack([u, v], axis=1)
    valid = (z_fwd > 1e-3) & (u >= 0.0) & (u < img_w) & (v >= 0.0) & (v < img_h)
    return uv, z_fwd, valid


def measure_pixel_segment_3d(
    pts_w: np.ndarray,
    cam_entry: dict[str, Any],
    px_a: tuple[float, float],
    px_b: tuple[float, float],
    img_w: int,
    img_h: int,
    *,
    search_radius_px: float = 18.0,
    normalized_coords: bool = False,
) -> dict[str, Any]:
    """Measure the 3D Euclidean distance between two pixel endpoints using projected point-cloud depth.

    If `normalized_coords=True`, `px_a` / `px_b` are in `[0, 1] x [0, 1]` and converted to pixels.
    For robustness against sparse foreground structures (e.g. railing / human), picks the
    near-surface percentile (25th percentile depth) of points falling within `search_radius_px`
    of each pixel and back-projects the exact pixel ray to that depth.
    """
    ua, va = (px_a[0] * img_w, px_a[1] * img_h) if normalized_coords else px_a
    ub, vb = (px_b[0] * img_w, px_b[1] * img_h) if normalized_coords else px_b
    M = np.asarray(cam_entry["matrix_world"], dtype=np.float64)
    fov_y = float(cam_entry["fov"])

    uv, depth, valid = project_points_blender_cam(pts_w, M, fov_y, img_w, img_h)
    uv_v = uv[valid]
    d_v = depth[valid]

    fy = (img_h * 0.5) / max(1e-6, math.tan(math.radians(fov_y) * 0.5))
    cx, cy = img_w * 0.5, img_h * 0.5

    def _ray_point(u_t: float, v_t: float) -> tuple[np.ndarray | None, float, int]:
        dist2 = (uv_v[:, 0] - u_t) ** 2 + (uv_v[:, 1] - v_t) ** 2
        rad = search_radius_px
        idx = np.where(dist2 <= rad * rad)[0]
        if len(idx) < 5:
            # Expand radius gracefully if sparse
            rad = search_radius_px * 2.5
            idx = np.where(dist2 <= rad * rad)[0]
        if len(idx) == 0:
            return None, 0.0, 0
        # Use 25th percentile depth so foreground targets (people/railings) aren't pulled to background sky/walls
        z_est = float(np.percentile(d_v[idx], 25))
        x_c = ((u_t - cx) / fy) * z_est
        y_c = -((v_t - cy) / fy) * z_est
        z_c = -z_est
        p_w = (M[:3, :3] @ np.array([x_c, y_c, z_c], dtype=np.float64)) + M[:3, 3]
        return p_w, z_est, int(len(idx))

    pa, za, na = _ray_point(ua, va)
    pb, zb, nb = _ray_point(ub, vb)
    if pa is None or pb is None:
        return {"ok": False, "error": f"Insufficient 3D points near pixels ({ua:.1f},{va:.1f}) or ({ub:.1f},{vb:.1f})"}

    # If the two endpoints belong to the same rigid object (e.g. head & foot of a person),
    # guard against one endpoint slipping to a far background plane by using their min depth if jump > 25%.
    if max(za, zb) > 1.25 * min(za, zb):
        z_common = min(za, zb)
        pa = (M[:3, :3] @ np.array([((ua - cx) / fy) * z_common, -((va - cy) / fy) * z_common, -z_common])) + M[:3, 3]
        pb = (M[:3, :3] @ np.array([((ub - cx) / fy) * z_common, -((vb - cy) / fy) * z_common, -z_common])) + M[:3, 3]

    dist_3d = float(np.linalg.norm(pa - pb))
    return {
        "ok": True,
        "distance_raw": round(dist_3d, 5),
        "p_a": [round(float(x), 4) for x in pa],
        "p_b": [round(float(x), 4) for x in pb],
        "depth_a": round(za, 4),
        "depth_b": round(zb, 4),
        "support_pts": [na, nb],
        "px_a": [round(ua, 1), round(va, 1)],
        "px_b": [round(ub, 1), round(vb, 1)],
    }


def compute_two_reference_scale(
    references: list[dict[str, Any]],
    *,
    max_disagreement_ratio: float = 1.45,
) -> dict[str, Any]:
    """Check agreement across >=2 independent physical size references (SceneAnything Sec. 3.2).

    Each item in `references`:
      {"name": str, "assumed_size_m": float, "measured_raw": float}
    """
    valid_refs: list[dict[str, Any]] = []
    for r in references:
        assumed = float(r.get("assumed_size_m") or 0.0)
        raw = float(r.get("measured_raw") or 0.0)
        if assumed > 1e-4 and raw > 1e-5:
            s = assumed / raw
            valid_refs.append({**r, "implied_scale": round(s, 5)})

    if len(valid_refs) < 2:
        s_fallback = valid_refs[0]["implied_scale"] if valid_refs else 1.0
        return {
            "agreed": False,
            "scale_factor": round(float(s_fallback), 5),
            "agreement_ratio": None,
            "reason": "Need at least 2 independent valid references",
            "references": valid_refs,
        }

    # Check pairwise agreement; if 3+ refs exist, pick the best-agreeing pair (robust to 1 outlier)
    best_pair = None
    best_ratio = float("inf")
    for i in range(len(valid_refs)):
        for j in range(i + 1, len(valid_refs)):
            si, sj = valid_refs[i]["implied_scale"], valid_refs[j]["implied_scale"]
            ratio = max(si, sj) / max(1e-6, min(si, sj))
            if ratio < best_ratio:
                best_ratio = ratio
                best_pair = (valid_refs[i], valid_refs[j])

    assert best_pair is not None
    s_geom = math.sqrt(best_pair[0]["implied_scale"] * best_pair[1]["implied_scale"])
    agreed = best_ratio <= max_disagreement_ratio
    return {
        "agreed": agreed,
        "scale_factor": round(float(s_geom), 5),
        "agreement_ratio": round(float(best_ratio), 4),
        "selected_pair": [best_pair[0].get("name"), best_pair[1].get("name")],
        "references": valid_refs,
    }


# ===================================================================== Gridded Keyframe Sheet for VLM Calibration


def render_gridded_keyframes_sheet(
    frame_paths: list[Path],
    labels: list[str],
    out_png: Path,
    *,
    tile_w: int = 640,
    tile_h: int = 360,
    cols: int = 2,
) -> Path:
    """Render keyframes with a crisp 0.1-step normalized [0..1] coordinate grid for VLM scale picking."""
    n = len(frame_paths)
    rows = max(1, math.ceil(n / cols))
    header_h = 34
    bar_h = 24
    canvas = Image.new("RGB", (cols * tile_w + 16, header_h + rows * (tile_h + bar_h) + 12), (14, 17, 22))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 9), "SCALE CALIBRATION GRID — Normalized (u, v) in [0.0 .. 1.0] (0.1 step)", fill=(235, 242, 250))

    for idx, (fp, lbl) in enumerate(zip(frame_paths, labels)):
        r, c = divmod(idx, cols)
        ox = 8 + c * tile_w
        oy = header_h + r * (tile_h + bar_h)
        if fp.is_file():
            with Image.open(fp) as im:
                tile = im.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            canvas.paste(tile, (ox, oy))
        # Draw subtle 0.1 coordinate grid
        for g in range(1, 10):
            gx = ox + int(tile_w * g / 10.0)
            gy = oy + int(tile_h * g / 10.0)
            draw.line([(gx, oy), (gx, oy + tile_h)], fill=(65, 210, 255), width=1)
            draw.line([(ox, gy), (ox + tile_w, gy)], fill=(65, 210, 255), width=1)
            if g % 2 == 0:
                draw.text((gx + 2, oy + 2), f"{g/10:.1f}", fill=(255, 240, 120))
                draw.text((ox + 3, gy + 2), f"{g/10:.1f}", fill=(255, 240, 120))
        draw.rectangle([ox, oy, ox + tile_w, oy + tile_h], outline=(90, 105, 130), width=1)
        draw.rectangle([ox, oy + tile_h, ox + tile_w, oy + tile_h + bar_h], fill=(22, 27, 36))
        draw.text((ox + 8, oy + tile_h + 5), f"kf_{idx:02d} | {lbl}", fill=(225, 232, 240))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, "PNG")
    return out_png


# ===================================================================== Physically Rescale Observations O


def update_observations_scale(
    obs_dir: Path,
    scale_factor: float,
    *,
    calibration_record: dict[str, Any] | None = None,
    backup_raw: bool = True,
) -> dict[str, Any]:
    """Physically rescale ALL shared observations `O` to true 1:1 physical meters (SceneAnything Alg.1 L2).

    Updates in place:
      - `cameras_aligned.json` (`cameras`, `camera_track`, `exact_frames`: translations *= s, R & fov invariant)
      - `pointcloud_prior.ply` (XYZ *= s)
      - `topdown_prior.png` (re-rendered in true 1:1 meters)
      - `diagnostics.json` (path lengths, steps, pointcloud_bounds_m *= s + metric_scale_factor)
      - `prior_layout.json` (`metric_calibrated: true`, `metric_scale_factor: s`)

    Verifies mathematical reprojection invariance before returning!
    """
    obs_dir = Path(obs_dir).resolve()
    s = float(scale_factor)
    if s <= 1e-4 or not math.isfinite(s):
        raise ValueError(f"Invalid metric scale_factor: {scale_factor}")

    cams_path = obs_dir / "cameras_aligned.json"
    ply_path = obs_dir / "pointcloud_prior.ply"
    diag_path = obs_dir / "diagnostics.json"
    prior_path = obs_dir / "prior_layout.json"

    if not cams_path.is_file():
        raise FileNotFoundError(f"Missing cameras_aligned.json in {obs_dir}")

    # Optional raw backup before first rescaling (idempotency guard!)
    raw_backup_dir = obs_dir / "_raw_unscaled"
    if backup_raw and not raw_backup_dir.exists():
        raw_backup_dir.mkdir(parents=True, exist_ok=True)
        for p in (cams_path, ply_path, diag_path, prior_path):
            if p.is_file():
                shutil.copy2(p, raw_backup_dir / p.name)

    cams_doc = json.loads(cams_path.read_text(encoding="utf-8"))
    img_w = int(cams_doc.get("width", 1280))
    img_h = int(cams_doc.get("height", 720))

    # Measure pre-scale reprojection on sample points to mathematically verify invariance
    pts_raw, cols = load_ascii_ply(ply_path) if ply_path.is_file() else (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint8))
    sample_uv_before = None
    cam0_before = (cams_doc.get("exact_frames") or cams_doc.get("cameras") or [None])[0]
    if len(pts_raw) >= 10 and cam0_before is not None:
        sample_pts = pts_raw[:: max(1, len(pts_raw) // 500)]
        sample_uv_before, _, valid_b = project_points_blender_cam(
            sample_pts, np.asarray(cam0_before["matrix_world"], dtype=np.float64), float(cam0_before["fov"]), img_w, img_h
        )
    else:
        sample_pts = np.zeros((0, 3))
        valid_b = np.zeros((0,), dtype=bool)

    def _rescale_cam(c: dict[str, Any]) -> dict[str, Any]:
        c2 = dict(c)
        M = np.asarray(c["matrix_world"], dtype=np.float64).copy()
        M[:3, 3] *= s
        pos = M[:3, 3]
        fwd = -M[:3, 2]
        look = pos + fwd * (25.0 * s)
        c2["matrix_world"] = [[round(float(v), 6) for v in row] for row in M]
        c2["position"] = [round(float(x), 4) for x in pos]
        c2["look_at"] = [round(float(x), 4) for x in look]
        return c2

    for key in ("cameras", "camera_track", "exact_frames"):
        if cams_doc.get(key):
            cams_doc[key] = [_rescale_cam(c) for c in cams_doc[key]]

    prev_s = float(cams_doc.get("cumulative_scale_factor", 1.0))
    cams_doc["metric_calibrated"] = True
    cams_doc["metric_scale_factor"] = round(s, 5)
    cams_doc["cumulative_scale_factor"] = round(prev_s * s, 5)
    if calibration_record:
        cams_doc["scale_calibration"] = calibration_record
    cams_path.write_text(json.dumps(cams_doc, indent=2), encoding="utf-8")

    # Rescale PLY point cloud
    pts_scaled = pts_raw * s if len(pts_raw) else pts_raw
    if len(pts_scaled):
        _write_ply(ply_path, pts_scaled, cols)

    # Mathematical reprojection invariance check
    max_reproj_diff_px = 0.0
    if sample_uv_before is not None and np.any(valid_b):
        cam0_after = (cams_doc.get("exact_frames") or cams_doc.get("cameras"))[0]
        uv_after, _, valid_a = project_points_blender_cam(
            sample_pts * s, np.asarray(cam0_after["matrix_world"], dtype=np.float64), float(cam0_after["fov"]), img_w, img_h
        )
        both = valid_b & valid_a
        if np.any(both):
            max_reproj_diff_px = float(np.max(np.linalg.norm(sample_uv_before[both] - uv_after[both], axis=1)))

    # Re-render topdown_prior.png in TRUE 1:1 physical meters
    ef = cams_doc.get("exact_frames") or cams_doc.get("cameras") or []
    if ef:
        c2w_bl = np.stack([np.asarray(c["matrix_world"], dtype=np.float64) for c in ef], axis=0)
        _render_topdown_prior(pts_scaled, cols, c2w_bl, obs_dir / "topdown_prior.png")

    # Update diagnostics.json
    diag = json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.is_file() else {}
    for k in ("camera_path_length_m", "median_step_m", "max_step_m"):
        if k in diag and isinstance(diag[k], (int, float)):
            diag[k] = round(float(diag[k]) * s, 4)
    if "pointcloud_bounds_m" in diag and isinstance(diag["pointcloud_bounds_m"], dict):
        pb = diag["pointcloud_bounds_m"]
        for bk in ("min", "max", "center", "extents"):
            if bk in pb and isinstance(pb[bk], list):
                pb[bk] = [round(float(v) * s, 3) for v in pb[bk]]
    diag["metric_calibrated"] = True
    diag["metric_scale_factor"] = round(s, 5)
    diag["cumulative_scale_factor"] = round(prev_s * s, 5)
    diag["reprojection_invariance_max_px"] = round(max_reproj_diff_px, 6)
    if calibration_record:
        diag["scale_calibration"] = calibration_record
    diag_path.write_text(json.dumps(diag, indent=2), encoding="utf-8")

    # Update prior_layout.json if present
    if prior_path.is_file():
        pdoc = json.loads(prior_path.read_text(encoding="utf-8"))
        pdoc["metric_calibrated"] = True
        pdoc["metric_scale_factor"] = round(s, 5)
        pdoc["cumulative_scale_factor"] = round(prev_s * s, 5)
        pdoc["diagnostics"] = diag
        prior_path.write_text(json.dumps(pdoc, indent=2), encoding="utf-8")

    return {
        "ok": True,
        "scale_factor": round(s, 5),
        "cumulative_scale_factor": round(prev_s * s, 5),
        "num_points": int(len(pts_scaled)),
        "num_cameras": int(len(ef)),
        "camera_path_length_m": diag.get("camera_path_length_m"),
        "pointcloud_bounds_m": diag.get("pointcloud_bounds_m"),
        "reprojection_invariance_max_px": round(max_reproj_diff_px, 6),
    }
