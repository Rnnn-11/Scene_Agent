"""Strict SceneAnything (arXiv:2611.25340 Sec. 3.3, Algorithm 1 Line 3 & Eq. 1-2) 3D Layout & Segmentation.

Builds a structured, metric-scale 3D scene layout (`scene_layout_3d.json`) directly from the
metric-calibrated observations `O` (`cameras_aligned.json` + `pointcloud_prior.ply` + keyframes):

1. **Pure-Geometry Structural Extraction (zero extra checkpoints required)**:
   - RANSAC horizontal ground plane (`ground_z_m`, normal, inlier ratio).
   - Iterative RANSAC dominant vertical architectural facade planes (`F0, F1, ...`):
     automatically recovers dominant facade yaw (`facade_yaw_deg`), orthonormal facade-aligned
     coordinate basis `W(u, v, z)` (with `+v` pointing camera-side, `+u` right along facade, `+z` up),
     anchor origin `F`, and exact metric extents!
   - Sparse 3D voxel connected-component clustering of non-ground structures (`C0..Ck`):
     outputs world AABB, facade-local `(u, v, z)` OBB extents, dominant RGB, per-keyframe 2D
     projected bounding boxes, and **SceneAnything Eq. (1)-(2) Visibility-Driven LOD (`S1`, `S2` -> `L0/L1/L2`)**.
   - **Camera Corridor Safety Clearance Envelope**: exact trajectory bounds in world & facade-local
     coordinates plus minimum clearance to surrounding geometry so Authors NEVER block locked cameras.
   - Visual diagnostics: `layout_blueprint.png` (annotated XY / UV / YZ blueprint with facade axes,
     clusters, and camera corridor) and `layout_anchors_overlay.png` (3D anchors & facade axes
     projected onto keyframes).

2. **Full SceneAnything Sec. 3.3 Segmentation & Occlusion-Filtered 3D Association (pluggable)**:
   - When `--mask2former-weights` is provided: runs local HuggingFace `Mask2FormerForUniversalSegmentation`
     for continuous semantic labeling of far/background & structural regions (sky, ground, building, etc.).
   - When `--sam-weights` is provided: runs local `SAM 2.1 / SAM 3.1` instance segmentation across
     keyframes, then performs **Z-buffer occlusion-filtered 3D point-to-mask association** across views
     to lift 2D masks into 3D instances and compute exact mask-based Eq. (1)-(2) LOD scores.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from scene_anything.sa_metric_calibration import load_ascii_ply, project_points_blender_cam


# ===================================================================== RANSAC Planes (Ground + Vertical Facades)


def _fit_horizontal_ground_plane(
    pts: np.ndarray,
    *,
    seed: int = 42,
    iters: int = 320,
) -> dict[str, Any]:
    """Fit dominant horizontal ground plane (`|n_z| >= cos(15 deg)`) via RANSAC on lower 40% points."""
    if len(pts) < 50:
        z0 = float(np.median(pts[:, 2])) if len(pts) else 0.0
        return {
            "ground_z_m": round(z0, 4),
            "normal": [0.0, 0.0, 1.0],
            "inlier_ratio": 0.0,
            "num_inliers": 0,
            "inlier_mask": np.zeros((len(pts),), dtype=bool),
        }

    z_lo = float(np.percentile(pts[:, 2], 2))
    z_hi = float(np.percentile(pts[:, 2], 98))
    z_span = max(1.0, z_hi - z_lo)
    thr = max(0.08, min(1.5, 0.022 * z_span))

    cand_mask = pts[:, 2] <= float(np.percentile(pts[:, 2], 42))
    cand_pts = pts[cand_mask]
    if len(cand_pts) < 30:
        cand_pts = pts

    rng = np.random.default_rng(seed)
    cos_min = math.cos(math.radians(15.0))
    best_n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    best_d = -float(np.percentile(cand_pts[:, 2], 25))
    best_cnt = int(np.sum(np.abs(cand_pts[:, 2] + best_d) < thr))

    for _ in range(iters):
        tri = cand_pts[rng.choice(len(cand_pts), size=3, replace=False)]
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        nm = float(np.linalg.norm(n))
        if nm < 1e-8:
            continue
        n /= nm
        if n[2] < 0:
            n = -n
        if n[2] < cos_min:
            continue
        d = -float(np.dot(n, tri[0]))
        cnt = int(np.sum(np.abs(np.einsum("ij,j->i", cand_pts, n) + d) < thr))
        if cnt > best_cnt:
            best_cnt = cnt
            best_n = n
            best_d = d

    # Refine normal & offset via PCA on all inliers
    dist_all = np.abs(np.einsum("ij,j->i", pts, best_n) + best_d)
    inlier_mask = dist_all < (thr * 1.35)
    inliers = pts[inlier_mask]
    if len(inliers) >= 20:
        mean_p = inliers.mean(axis=0)
        _, _, vt = np.linalg.svd(inliers - mean_p, full_matrices=False)
        n_ref = vt[-1]
        if n_ref[2] < 0:
            n_ref = -n_ref
        if n_ref[2] >= cos_min:
            best_n = n_ref
            best_d = -float(np.dot(best_n, mean_p))
            inlier_mask = np.abs(np.einsum("ij,j->i", pts, best_n) + best_d) < (thr * 1.35)
            inliers = pts[inlier_mask]

    ground_z = float(np.median(inliers[:, 2])) if len(inliers) else float(-best_d)
    return {
        "ground_z_m": round(ground_z, 4),
        "lowest_surface_z_m": round(z_lo, 4),
        "normal": [round(float(x), 5) for x in best_n],
        "plane_d": round(float(best_d), 5),
        "threshold_m": round(float(thr), 4),
        "inlier_ratio": round(float(np.sum(inlier_mask)) / max(1, len(pts)), 4),
        "num_inliers": int(np.sum(inlier_mask)),
        "inlier_mask": inlier_mask,
    }


def _fit_vertical_facade_planes(
    pts: np.ndarray,
    non_ground_mask: np.ndarray,
    cam_positions: np.ndarray,
    ground_z_m: float,
    *,
    max_planes: int = 3,
    seed: int = 101,
    iters: int = 500,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Iteratively fit up to `max_planes` dominant vertical architectural facades (`|n_z| < 0.22`).

    Constructs the primary facade-aligned orthonormal frame `W(u, v, z)`:
      - `z_axis = [0, 0, 1]` (gravity up)
      - `v_axis`: horizontal unit normal of dominant facade `F0`, oriented TOWARD camera centroid (`+v` = camera side)
      - `u_axis = cross(v_axis, z_axis)` (horizontal tangent along facade, right-handed so `u x v = z`? Wait:
        let's ensure right-handed `(u, v, z)` with `u x v = +z`, so if `+v` points camera-side (roughly `-Y` when camera
        looks `+Y`), then `u = cross(v, z)` points LEFT from camera's perspective; to make `+u` point RIGHT from
        camera's view while keeping right-handedness, `+v_inward = cross(z, u)` points INTO the facade (`+Y`),
        and `v_cam_side = -v_inward`. Let's clearly document BOTH `u_axis` (right along facade as seen from cameras)
        and `v_cam_axis` (normal pointing toward cameras) AND `yaw_deg = atan2(u_y, u_x)`!).
    """
    cam_mean = cam_positions.mean(axis=0) if len(cam_positions) else np.array([0.0, 0.0, ground_z_m + 2.0])
    ng_idx = np.where(non_ground_mask)[0]
    if len(ng_idx) < 80:
        return [], _default_facade_frame(cam_mean, ground_z_m)

    ng_pts = pts[ng_idx]
    span_xy = float(np.linalg.norm(np.percentile(ng_pts[:, :2], 95, axis=0) - np.percentile(ng_pts[:, :2], 5, axis=0)))
    thr = max(0.18, min(2.2, 0.018 * max(5.0, span_xy)))

    # Project vertical plane search onto XY (2D line RANSAC on elevated points is cleaner, faster, and strictly vertical!)
    # Require points to have meaningful vertical span (above ground + 5% of height span)
    z_hi = float(np.percentile(ng_pts[:, 2], 98))
    z_min_facade = ground_z_m + max(0.25, 0.05 * max(1.0, z_hi - ground_z_m))
    elev_local = np.where(ng_pts[:, 2] >= z_min_facade)[0]
    if len(elev_local) < 60:
        elev_local = np.arange(len(ng_pts))

    rem_mask = np.zeros(len(ng_pts), dtype=bool)
    rem_mask[elev_local] = True
    rng = np.random.default_rng(seed)
    facades: list[dict[str, Any]] = []

    for plane_id in range(max_planes):
        avail = np.where(rem_mask)[0]
        if len(avail) < max(80, int(0.03 * len(ng_pts))):
            break
        pts_xy = ng_pts[avail, :2]
        best_cnt = 0
        best_n2 = np.array([0.0, 1.0], dtype=np.float64)
        best_c = 0.0

        # Sample pairs of points with separation >= 3 * thr to fit 2D vertical line n_x * x + n_y * y + c = 0
        for _ in range(iters):
            pair = pts_xy[rng.choice(len(pts_xy), size=2, replace=False)]
            dv = pair[1] - pair[0]
            ln = float(np.linalg.norm(dv))
            if ln < 3.0 * thr:
                continue
            n2 = np.array([-dv[1] / ln, dv[0] / ln], dtype=np.float64)
            c = -float(np.dot(n2, pair[0]))
            cnt = int(np.sum(np.abs(pts_xy[:, 0] * n2[0] + pts_xy[:, 1] * n2[1] + c) < thr))
            if cnt > best_cnt:
                best_cnt = cnt
                best_n2 = n2
                best_c = c

        if best_cnt < max(60, int(0.035 * len(ng_pts))):
            break

        # Refine 2D normal via SVD on inliers
        inl_local = avail[np.abs(pts_xy[:, 0] * best_n2[0] + pts_xy[:, 1] * best_n2[1] + best_c) < (thr * 1.25)]
        inl_pts = ng_pts[inl_local]
        if len(inl_pts) < 40:
            break
        mean_xy = inl_pts[:, :2].mean(axis=0)
        _, _, vt2 = np.linalg.svd(inl_pts[:, :2] - mean_xy, full_matrices=False)
        n2_ref = vt2[-1]
        n2_ref /= max(1e-8, float(np.linalg.norm(n2_ref)))
        c_ref = -float(np.dot(n2_ref, mean_xy))

        # Orient normal n_cam_side pointing TOWARD camera centroid
        if float(np.dot(n2_ref, cam_mean[:2] - mean_xy)) < 0:
            n2_ref = -n2_ref
            c_ref = -c_ref

        # Re-gather all remaining points within 1.4*thr of refined plane
        avail_xy = ng_pts[avail, :2]
        dist_ref = np.abs(avail_xy[:, 0] * n2_ref[0] + avail_xy[:, 1] * n2_ref[1] + c_ref)
        all_inl_local = avail[dist_ref < (thr * 1.4)]
        inl_pts = ng_pts[all_inl_local]

        # Compute tangent u_axis pointing RIGHT as seen from cameras looking AT the facade:
        # Camera looks along (-n2_ref). Right vector = cross(look, +Z) = cross((-nx, -ny, 0), (0, 0, 1)) = (-ny, nx, 0)
        u_axis = np.array([-n2_ref[1], n2_ref[0], 0.0], dtype=np.float64)
        u_axis /= max(1e-8, float(np.linalg.norm(u_axis)))
        v_cam_axis = np.array([n2_ref[0], n2_ref[1], 0.0], dtype=np.float64)
        v_inward_axis = -v_cam_axis

        # Anchor origin F on the plane at median u and ground_z_m
        rel_xy = inl_pts[:, :2] - mean_xy
        u_coords = rel_xy[:, 0] * u_axis[0] + rel_xy[:, 1] * u_axis[1]
        u_med = float(np.median(u_coords))
        origin_xy = mean_xy + u_med * u_axis[:2]
        origin_xyz = np.array([origin_xy[0], origin_xy[1], ground_z_m], dtype=np.float64)

        rel_from_origin = inl_pts - origin_xyz[None, :]
        u_vals = np.einsum("ij,j->i", rel_from_origin, u_axis)
        v_vals = np.einsum("ij,j->i", rel_from_origin, v_cam_axis)
        z_vals = inl_pts[:, 2] - ground_z_m

        u_lo, u_hi = float(np.percentile(u_vals, 3)), float(np.percentile(u_vals, 97))
        z_lo_f, z_hi_f = float(np.percentile(z_vals, 2)), float(np.percentile(z_vals, 98))
        yaw_deg = math.degrees(math.atan2(u_axis[1], u_axis[0]))

        facades.append({
            "id": f"F{plane_id}",
            "num_inliers": int(len(inl_pts)),
            "inlier_ratio_non_ground": round(float(len(inl_pts)) / max(1, len(ng_pts)), 4),
            "origin_xyz": [round(float(x), 4) for x in origin_xyz],
            "u_axis_right": [round(float(x), 5) for x in u_axis],
            "v_axis_toward_camera": [round(float(x), 5) for x in v_cam_axis],
            "v_axis_inward": [round(float(x), 5) for x in v_inward_axis],
            "facade_yaw_deg": round(float(yaw_deg), 2),
            "u_range_m": [round(u_lo, 2), round(u_hi, 2)],
            "width_u_m": round(u_hi - u_lo, 2),
            "height_above_ground_m": [round(z_lo_f, 2), round(z_hi_f, 2)],
            "thickness_v_m": round(float(np.percentile(v_vals, 95) - np.percentile(v_vals, 5)), 2),
            "camera_distance_v_m": round(float(np.dot(cam_mean - origin_xyz, v_cam_axis)), 2),
        })

        # Remove points within 2.5*thr of this plane before finding next facade
        rem_mask[avail[dist_ref < (thr * 2.5)]] = False

    if not facades:
        return [], _default_facade_frame(cam_mean, ground_z_m)

    f0 = facades[0]
    frame = {
        "source_facade_id": f0["id"],
        "origin_xyz": f0["origin_xyz"],
        "u_axis_right": f0["u_axis_right"],
        "v_axis_toward_camera": f0["v_axis_toward_camera"],
        "v_axis_inward": f0["v_axis_inward"],
        "z_axis_up": [0.0, 0.0, 1.0],
        "facade_yaw_deg": f0["facade_yaw_deg"],
        "convention": "W(u, v, z): u=right along dominant facade, v=outward toward camera (+v=camera side, -v=behind facade), z=height above ground_z_m",
    }
    return facades, frame


def _default_facade_frame(cam_mean: np.ndarray, ground_z_m: float) -> dict[str, Any]:
    return {
        "source_facade_id": None,
        "origin_xyz": [round(float(cam_mean[0]), 4), round(float(cam_mean[1]), 4), round(float(ground_z_m), 4)],
        "u_axis_right": [1.0, 0.0, 0.0],
        "v_axis_toward_camera": [0.0, -1.0, 0.0],
        "v_axis_inward": [0.0, 1.0, 0.0],
        "z_axis_up": [0.0, 0.0, 1.0],
        "facade_yaw_deg": 0.0,
        "convention": "Default world-aligned frame (no dominant vertical facade detected)",
    }


# ===================================================================== Visibility-Driven LOD (SceneAnything Eq. 1-2)


def compute_visibility_lod(
    per_frame_area_fracs: list[float],
    per_frame_diag_fracs: list[float],
    total_keyframes: int,
) -> dict[str, Any]:
    """Compute SceneAnything (arXiv:2611.25340 Sec. 3.3, Eq. 1-2) Visibility-Driven LOD (`S1`, `S2` -> `L0/L1/L2`).

    - `S1` (peak screen prominence): `max_t sqrt(area_frac_t)` combined with peak bbox diagonal `max_t diag_frac_t`.
    - `S2` (persistent multi-frame visibility): `mean_t area_frac_t` across all keyframes (including 0 when out of view).
    - Discrete tier assignment:
        * `L2` (Hero / Close-up):   `S1 >= 0.22` (i.e. >= ~4.8% frame area) OR (`max_diag >= 0.32` and `S2 >= 0.015`)
        * `L1` (Midground / Secondary): `S1 >= 0.09` (i.e. >= ~0.8% frame area) OR `max_diag >= 0.14`
        * `L0` (Distant / Context): otherwise
    """
    n_tot = max(1, int(total_keyframes))
    if not per_frame_area_fracs:
        return {"S1": 0.0, "S2": 0.0, "max_area_frac": 0.0, "max_diag_frac": 0.0, "visible_frames": 0, "lod": "L0"}

    max_area = float(max(per_frame_area_fracs))
    max_diag = float(max(per_frame_diag_fracs)) if per_frame_diag_fracs else 0.0
    s1 = math.sqrt(max(0.0, max_area))
    s2 = float(sum(per_frame_area_fracs)) / n_tot
    vis_cnt = sum(1 for a in per_frame_area_fracs if a > 1e-5)

    if s1 >= 0.22 or (max_diag >= 0.32 and s2 >= 0.015):
        lod = "L2"
    elif s1 >= 0.09 or max_diag >= 0.14:
        lod = "L1"
    else:
        lod = "L0"

    return {
        "S1": round(s1, 4),
        "S2": round(s2, 5),
        "max_area_frac": round(max_area, 5),
        "max_diag_frac": round(max_diag, 4),
        "visible_frames": int(vis_cnt),
        "lod": lod,
    }


# ===================================================================== Pure-NumPy Sparse Voxel 3D Clustering


def _cluster_nonground_structures(
    pts: np.ndarray,
    cols: np.ndarray,
    non_ground_mask: np.ndarray,
    facade_frame: dict[str, Any],
    kf_cams: list[dict[str, Any]],
    img_w: int,
    img_h: int,
    *,
    max_clusters: int = 12,
) -> list[dict[str, Any]]:
    """Group non-ground 3D points into coherent architectural/object clusters via 26-connected voxel BFS."""
    ng_idx = np.where(non_ground_mask)[0]
    if len(ng_idx) < 30:
        return []

    ng_pts = pts[ng_idx]
    ng_cols = cols[ng_idx]
    lo = np.percentile(ng_pts, 3, axis=0)
    hi = np.percentile(ng_pts, 97, axis=0)
    scene_span = max(3.0, float(np.linalg.norm(hi - lo)))
    # Adaptive voxel resolution: fine enough to separate foreground marshals/vehicles from background towers
    voxel_m = max(0.35, min(3.0, scene_span / 55.0))

    # Quantize to integer voxel keys
    vcoords = np.floor(ng_pts / voxel_m).astype(np.int64)
    voxel_to_pts: dict[tuple[int, int, int], list[int]] = {}
    for i, (vx, vy, vz) in enumerate(vcoords):
        key = (int(vx), int(vy), int(vz))
        if key not in voxel_to_pts:
            voxel_to_pts[key] = [i]
        else:
            voxel_to_pts[key].append(i)

    # Filter isolated 1-point noise voxels
    min_vox_pts = 2 if len(ng_pts) > 500 else 1
    active_voxels = {k for k, v in voxel_to_pts.items() if len(v) >= min_vox_pts}

    # 26-connected BFS
    visited: set[tuple[int, int, int]] = set()
    components: list[list[int]] = []
    offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if not (dx == 0 and dy == 0 and dz == 0)]

    for vk in active_voxels:
        if vk in visited:
            continue
        q = deque([vk])
        visited.add(vk)
        pt_indices: list[int] = []
        while q:
            cur = q.popleft()
            pt_indices.extend(voxel_to_pts[cur])
            cx, cy, cz = cur
            for dx, dy, dz in offsets:
                nb = (cx + dx, cy + dy, cz + dz)
                if nb in active_voxels and nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        if len(pt_indices) >= max(25, int(0.004 * len(ng_pts))):
            components.append(pt_indices)

    components.sort(key=len, reverse=True)
    components = components[: max_clusters * 2]

    origin = np.asarray(facade_frame["origin_xyz"], dtype=np.float64)
    u_ax = np.asarray(facade_frame["u_axis_right"], dtype=np.float64)
    v_ax = np.asarray(facade_frame["v_axis_toward_camera"], dtype=np.float64)
    z_ax = np.asarray(facade_frame["z_axis_up"], dtype=np.float64)
    img_diag = math.hypot(img_w, img_h)
    img_area = float(img_w * img_h)

    clusters: list[dict[str, Any]] = []
    for raw_idx, pt_idxs in enumerate(components):
        c_pts = ng_pts[pt_idxs]
        c_cols = ng_cols[pt_idxs]

        # Robust 2%-98% bounds to reject stray depth fringes
        p_lo = np.percentile(c_pts, 2, axis=0)
        p_hi = np.percentile(c_pts, 98, axis=0)
        p_ctr = 0.5 * (p_lo + p_hi)
        p_ext = p_hi - p_lo

        # Facade-local (u, v, z) bounds
        rel = c_pts - origin[None, :]
        uvz = np.stack([
            np.einsum("ij,j->i", rel, u_ax),
            np.einsum("ij,j->i", rel, v_ax),
            np.einsum("ij,j->i", rel, z_ax),
        ], axis=1)
        uvz_lo = np.percentile(uvz, 2, axis=0)
        uvz_hi = np.percentile(uvz, 98, axis=0)
        uvz_ctr = 0.5 * (uvz_lo + uvz_hi)
        uvz_ext = uvz_hi - uvz_lo

        # Project cluster into each keyframe for Eq. (1)-(2) visibility LOD & 2D boxes
        area_fracs: list[float] = []
        diag_fracs: list[float] = []
        kf_boxes: dict[str, list[float]] = {}
        sample_c = c_pts[:: max(1, len(c_pts) // 800)]
        for k_i, cam in enumerate(kf_cams):
            M = np.asarray(cam["matrix_world"], dtype=np.float64)
            uv, depth, valid = project_points_blender_cam(sample_c, M, float(cam["fov"]), img_w, img_h)
            if int(np.sum(valid)) < 8:
                area_fracs.append(0.0)
                diag_fracs.append(0.0)
                continue
            uv_v = uv[valid]
            u1, v1 = float(np.percentile(uv_v[:, 0], 3)), float(np.percentile(uv_v[:, 1], 3))
            u2, v2 = float(np.percentile(uv_v[:, 0], 97)), float(np.percentile(uv_v[:, 1], 97))
            bw = max(0.0, u2 - u1)
            bh = max(0.0, v2 - v1)
            af = (bw * bh) / max(1.0, img_area)
            df = math.hypot(bw, bh) / max(1.0, img_diag)
            area_fracs.append(af)
            diag_fracs.append(df)
            kf_boxes[cam.get("name", f"kf_{k_i:02d}")] = [
                round(u1 / img_w, 4),
                round(v1 / img_h, 4),
                round(u2 / img_w, 4),
                round(v2 / img_h, 4),
                round(float(np.median(depth[valid])), 2),
            ]

        vis = compute_visibility_lod(area_fracs, diag_fracs, len(kf_cams))
        mean_rgb = [int(round(float(x))) for x in c_cols.mean(axis=0)]

        clusters.append({
            "id": f"C{raw_idx}",
            "point_count": int(len(c_pts)),
            "dominant_rgb": mean_rgb,
            "world_aabb": {
                "min": [round(float(x), 2) for x in p_lo],
                "max": [round(float(x), 2) for x in p_hi],
                "center": [round(float(x), 2) for x in p_ctr],
                "extents": [round(float(x), 2) for x in p_ext],
            },
            "facade_uvz_obb": {
                "min_uvz": [round(float(x), 2) for x in uvz_lo],
                "max_uvz": [round(float(x), 2) for x in uvz_hi],
                "center_uvz": [round(float(x), 2) for x in uvz_ctr],
                "extents_uvz": [round(float(x), 2) for x in uvz_ext],
            },
            "visibility_lod": vis,
            "kf_boxes_norm_uv_depth": kf_boxes,
        })

    # Rank by visual prominence (S1) * log(point_count) and keep top `max_clusters`
    clusters.sort(key=lambda c: (c["visibility_lod"]["S1"] + 0.05) * math.log1p(c["point_count"]), reverse=True)
    clusters = clusters[:max_clusters]
    for i, c in enumerate(clusters):
        c["id"] = f"C{i}"
    return clusters


# ===================================================================== Camera Corridor Safety Envelope


def _compute_camera_corridor(
    pts: np.ndarray,
    exact_cams: list[dict[str, Any]],
    facade_frame: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact camera corridor bounds & minimum clearance to point cloud (prevents camera blockage!)."""
    if not exact_cams:
        return {}
    cam_pos = np.asarray([c["position"] for c in exact_cams], dtype=np.float64)
    origin = np.asarray(facade_frame["origin_xyz"], dtype=np.float64)
    u_ax = np.asarray(facade_frame["u_axis_right"], dtype=np.float64)
    v_ax = np.asarray(facade_frame["v_axis_toward_camera"], dtype=np.float64)
    z_ax = np.asarray(facade_frame["z_axis_up"], dtype=np.float64)

    rel_c = cam_pos - origin[None, :]
    cam_uvz = np.stack([rel_c @ u_ax, rel_c @ v_ax, rel_c @ z_ax], axis=1)

    # Nearest point distance to each camera sample (subsampled point cloud for speed)
    min_clear = None
    p05_clear = None
    if len(pts) >= 20:
        sub_pts = pts[:: max(1, len(pts) // 8000)]
        dists = []
        for cp in cam_pos[:: max(1, len(cam_pos) // 24)]:
            d = np.linalg.norm(sub_pts - cp[None, :], axis=1)
            dists.append(float(np.percentile(d, 0.5)))  # robust near-surface distance
        min_clear = round(min(dists), 3)
        p05_clear = round(float(np.median(dists)), 3)

    step_len = float(np.sum(np.linalg.norm(np.diff(cam_pos, axis=0), axis=1))) if len(cam_pos) > 1 else 0.0
    no_build_rad = round(max(1.2, min(4.0, (min_clear * 0.55) if min_clear else 2.0)), 2)

    return {
        "num_frames": int(len(cam_pos)),
        "path_length_m": round(step_len, 3),
        "start_xyz": [round(float(x), 3) for x in cam_pos[0]],
        "mid_xyz": [round(float(x), 3) for x in cam_pos[len(cam_pos) // 2]],
        "end_xyz": [round(float(x), 3) for x in cam_pos[-1]],
        "world_xyz_min": [round(float(x), 3) for x in cam_pos.min(axis=0)],
        "world_xyz_max": [round(float(x), 3) for x in cam_pos.max(axis=0)],
        "facade_uvz_min": [round(float(x), 3) for x in cam_uvz.min(axis=0)],
        "facade_uvz_max": [round(float(x), 3) for x in cam_uvz.max(axis=0)],
        "min_pointcloud_clearance_m": min_clear,
        "median_near_clearance_m": p05_clear,
        "recommended_no_build_radius_m": no_build_rad,
        "safety_rule": (
            f"KEEP CAMERA CORRIDOR CLEAR: Do NOT place solid foreground catwalks, walls, or pillars within "
            f"{no_build_rad}m of the camera trajectory polyline (u in [{cam_uvz[:,0].min():.1f}, {cam_uvz[:,0].max():.1f}]m, "
            f"v in [{cam_uvz[:,1].min():.1f}, {cam_uvz[:,1].max():.1f}]m, z in [{cam_uvz[:,2].min():.1f}, {cam_uvz[:,2].max():.1f}]m)."
        ),
    }


# ===================================================================== Pluggable Mask2Former + SAM (Sec. 3.3 Full Parity)


def _run_optional_mask2former(frame_paths: list[Path], weights_dir: str) -> dict[str, Any]:
    """Optional local Mask2Former semantic segmentation (SceneAnything Sec. 3.3)."""
    import torch
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(weights_dir, local_files_only=True)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(weights_dir, local_files_only=True).to(device)
    model.eval()
    id2label = getattr(model.config, "id2label", {}) or {}

    seg_maps: list[np.ndarray] = []
    class_counts: dict[str, int] = {}
    with torch.no_grad():
        for fp in frame_paths:
            with Image.open(fp) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
                inputs = processor(images=rgb, return_tensors="pt").to(device)
                outputs = model(**inputs)
                sem = processor.post_process_semantic_segmentation(outputs, target_sizes=[(h, w)])[0]
                arr = sem.detach().cpu().numpy().astype(np.int32)
                seg_maps.append(arr)
                vals, cnts = np.unique(arr, return_counts=True)
                for v, c in zip(vals.tolist(), cnts.tolist()):
                    lbl = str(id2label.get(v, id2label.get(str(v), f"class_{v}")))
                    class_counts[lbl] = class_counts.get(lbl, 0) + int(c)

    return {"id2label": {int(k): str(v) for k, v in id2label.items()}, "seg_maps": seg_maps, "class_pixel_counts": class_counts}


def _associate_3d_points_to_semantic_maps(
    pts: np.ndarray,
    kf_cams: list[dict[str, Any]],
    seg_maps: list[np.ndarray],
    id2label: dict[int, str],
    img_w: int,
    img_h: int,
    *,
    depth_occ_tol_ratio: float = 0.08,
) -> dict[str, Any]:
    """SceneAnything Sec. 3.3 Z-buffer occlusion-filtered 3D point-to-mask association."""
    n_pts = len(pts)
    if n_pts == 0 or not seg_maps:
        return {"labeled_ratio": 0.0, "semantic_objects": []}

    # Vote per 3D point across keyframes with Z-buffer occlusion filtering (downsample Z-buffer 4x for speed)
    ds = 4
    zw, zh = max(1, img_w // ds), max(1, img_h // ds)
    votes: dict[int, list[int]] = {}
    per_class_area: dict[str, list[float]] = {}
    per_class_diag: dict[str, list[float]] = {}
    img_area = float(img_w * img_h)
    img_diag = math.hypot(img_w, img_h)

    for k_i, (cam, smap) in enumerate(zip(kf_cams, seg_maps)):
        sh, sw = smap.shape[:2]
        M = np.asarray(cam["matrix_world"], dtype=np.float64)
        uv, depth, valid = project_points_blender_cam(pts, M, float(cam["fov"]), sw, sh)
        v_idx = np.where(valid)[0]
        if len(v_idx) == 0:
            continue

        # Build coarse Z-buffer (min depth per 4x4 cell) to filter occluded background points
        u_int = np.clip(uv[v_idx, 0].astype(np.int32), 0, sw - 1)
        v_int = np.clip(uv[v_idx, 1].astype(np.int32), 0, sh - 1)
        zu = np.clip(u_int // ds, 0, max(1, sw // ds) - 1)
        zv = np.clip(v_int // ds, 0, max(1, sh // ds) - 1)
        zbuf = np.full((max(1, sh // ds), max(1, sw // ds)), np.inf, dtype=np.float64)
        np.minimum.at(zbuf, (zv, zu), depth[v_idx])

        # Keep only unoccluded points within (1 + tol) of front-most Z-buffer depth
        front_d = zbuf[zv, zu]
        unocc = depth[v_idx] <= front_d * (1.0 + depth_occ_tol_ratio)
        vis_idx = v_idx[unocc]
        labels_k = smap[v_int[unocc], u_int[unocc]]
        for p_id, lbl_id in zip(vis_idx.tolist(), labels_k.tolist()):
            votes.setdefault(p_id, []).append(int(lbl_id))

        # Also compute exact 2D mask area/diag per class for Eq. (1)-(2)
        for cls_id in np.unique(smap).tolist():
            cname = id2label.get(int(cls_id), f"class_{cls_id}")
            ys, xs = np.where(smap == cls_id)
            if len(xs) < 16:
                continue
            af = float(len(xs)) / max(1.0, float(sw * sh))
            df = math.hypot(float(xs.max() - xs.min()), float(ys.max() - ys.min())) / max(1.0, math.hypot(sw, sh))
            per_class_area.setdefault(cname, []).append(af)
            per_class_diag.setdefault(cname, []).append(df)

    # Majority label per 3D point -> summarize 3D semantic regions
    cls_to_pts: dict[str, list[int]] = {}
    for p_id, lv in votes.items():
        maj = max(set(lv), key=lv.count)
        cname = id2label.get(maj, f"class_{maj}")
        cls_to_pts.setdefault(cname, []).append(p_id)

    sem_objs: list[dict[str, Any]] = []
    for cname, p_idxs in sorted(cls_to_pts.items(), key=lambda kv: len(kv[1]), reverse=True)[:16]:
        if len(p_idxs) < 25:
            continue
        sub = pts[p_idxs]
        lo = np.percentile(sub, 3, axis=0)
        hi = np.percentile(sub, 97, axis=0)
        vis = compute_visibility_lod(per_class_area.get(cname, []), per_class_diag.get(cname, []), len(seg_maps))
        sem_objs.append({
            "semantic_class": cname,
            "point_count": int(len(p_idxs)),
            "world_aabb": {
                "min": [round(float(x), 2) for x in lo],
                "max": [round(float(x), 2) for x in hi],
                "extents": [round(float(hi[i] - lo[i]), 2) for i in range(3)],
            },
            "visibility_lod": vis,
        })

    return {
        "labeled_ratio": round(float(len(votes)) / max(1, n_pts), 4),
        "semantic_objects": sem_objs,
    }


def _extract_default_seg_queries(prompt_text: str | None) -> list[str]:
    """Derive clean open-vocab noun phrases for GroundingDINO from the scene prompt."""
    base = ["car", "vehicle", "person", "building", "tree", "bush", "road", "fence", "sign", "pole", "table", "chair"]
    if not prompt_text:
        return base
    low = prompt_text.lower()
    extras = []
    for kw in (
        "rally car", "race car", "car", "truck", "driver", "person", "crowd", "parasol", "umbrella",
        "dust", "shrub", "bush", "tree", "dirt road", "road", "pool", "lounge chair", "daybed",
        "flamingo", "fire pit", "planter", "fountain", "office tower", "building", "streetlight",
        "tower", "bridge", "crane", "tank", "container", "ship", "boat", "house", "statue",
    ):
        if kw in low and kw not in extras:
            extras.append(kw)
    return (extras + [b for b in base if b not in extras])[:14]


def _run_optional_gdino_sam2(
    frame_paths: list[Path],
    gdino_weights: str,
    sam2_weights: str,
    *,
    text_queries: list[str] | None = None,
    box_threshold: float = 0.28,
    text_threshold: float = 0.24,
) -> dict[str, Any]:
    """Run local GroundingDINO + SAM 2.1 via native HuggingFace transformers (SceneAnything Sec. 3.3)."""
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    queries = text_queries or _extract_default_seg_queries(None)
    # GroundingDINO expects lowercase dot-separated string: "car . person . tree ."
    prompt_str = " . ".join(q.strip().lower() for q in queries if q.strip()) + " ."

    gd_proc = AutoProcessor.from_pretrained(gdino_weights, local_files_only=True)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(gdino_weights, local_files_only=True).to(device)
    gd_model.eval()

    detections_per_frame: list[list[dict[str, Any]]] = []
    with torch.no_grad():
        for fp in frame_paths:
            with Image.open(fp) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
                inp = gd_proc(images=rgb, text=prompt_str, return_tensors="pt").to(device)
                out = gd_model(**inp)
                res = gd_proc.post_process_grounded_object_detection(
                    out,
                    inp.input_ids,
                    threshold=box_threshold,
                    text_threshold=text_threshold,
                    target_sizes=[(h, w)],
                )[0]
                boxes = res["boxes"].detach().cpu().numpy()
                scores = res["scores"].detach().cpu().numpy()
                labels = res.get("text_labels") or res.get("labels") or []
                frame_dets: list[dict[str, Any]] = []
                order = np.argsort(-scores)[:10]
                for idx in order:
                    x1, y1, x2, y2 = [float(v) for v in boxes[idx]]
                    if (x2 - x1) < 8 or (y2 - y1) < 8:
                        continue
                    frame_dets.append({
                        "label": str(labels[idx]).strip() if idx < len(labels) else "object",
                        "score": round(float(scores[idx]), 3),
                        "box_xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    })
                detections_per_frame.append(frame_dets)

    del gd_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Run SAM 2.1 prompted by GroundingDINO boxes for crisp pixel-accurate instance silhouettes
    sam_proc = Sam2Processor.from_pretrained(sam2_weights, local_files_only=True)
    sam_model = Sam2Model.from_pretrained(sam2_weights, local_files_only=True).to(device)
    sam_model.eval()

    masks_per_frame: list[list[dict[str, Any]]] = []
    with torch.no_grad():
        for fp, dets in zip(frame_paths, detections_per_frame):
            if not dets:
                masks_per_frame.append([])
                continue
            with Image.open(fp) as im:
                rgb = im.convert("RGB")
                box_list = [[d["box_xyxy"] for d in dets]]
                sinp = sam_proc(images=rgb, input_boxes=box_list, return_tensors="pt").to(device)
                sout = sam_model(**sinp, multimask_output=False)
                post = sam_proc.post_process_masks(sout.pred_masks.cpu(), sinp["original_sizes"])[0]
                # post shape: (num_boxes, 1, H, W)
                frame_masks: list[dict[str, Any]] = []
                for di, det in enumerate(dets):
                    m_arr = post[di, 0].numpy() > 0.0
                    frame_masks.append({**det, "mask": m_arr})
                masks_per_frame.append(frame_masks)

    del sam_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {"queries": queries, "masks_per_frame": masks_per_frame}


def _associate_3d_points_to_instances(
    pts: np.ndarray,
    kf_cams: list[dict[str, Any]],
    masks_per_frame: list[list[dict[str, Any]]],
    *,
    depth_occ_tol_ratio: float = 0.10,
) -> list[dict[str, Any]]:
    """Lift GroundingDINO + SAM 2.1 instance masks to 3D with Z-buffer occlusion filtering & Eq.(1)-(2) LOD."""
    if len(pts) == 0 or not masks_per_frame:
        return []

    ds = 4
    # Aggregate per-label across keyframes + record per-frame 3D centroids (captures moving objects!)
    by_label: dict[str, dict[str, Any]] = {}
    n_kf = len(kf_cams)

    for k_i, (cam, fmasks) in enumerate(zip(kf_cams, masks_per_frame)):
        if not fmasks:
            continue
        sh, sw = fmasks[0]["mask"].shape[:2]
        M = np.asarray(cam["matrix_world"], dtype=np.float64)
        uv, depth, valid = project_points_blender_cam(pts, M, float(cam["fov"]), sw, sh)
        v_idx = np.where(valid)[0]
        if len(v_idx) == 0:
            continue

        u_int = np.clip(uv[v_idx, 0].astype(np.int32), 0, sw - 1)
        v_int = np.clip(uv[v_idx, 1].astype(np.int32), 0, sh - 1)
        zu = np.clip(u_int // ds, 0, max(1, sw // ds) - 1)
        zv = np.clip(v_int // ds, 0, max(1, sh // ds) - 1)
        zbuf = np.full((max(1, sh // ds), max(1, sw // ds)), np.inf, dtype=np.float64)
        np.minimum.at(zbuf, (zv, zu), depth[v_idx])
        unocc = depth[v_idx] <= zbuf[zv, zu] * (1.0 + depth_occ_tol_ratio)
        vis_idx = v_idx[unocc]
        vu = u_int[unocc]
        vv = v_int[unocc]

        img_area = float(sw * sh)
        img_diag = math.hypot(sw, sh)
        for inst in fmasks:
            m = inst["mask"]
            ys, xs = np.where(m)
            if len(xs) < 24:
                continue
            af = float(len(xs)) / max(1.0, img_area)
            df = math.hypot(float(xs.max() - xs.min()), float(ys.max() - ys.min())) / max(1.0, img_diag)
            in_m = m[vv, vu]
            m_pts_idx = vis_idx[in_m]
            lbl = inst["label"]
            rec = by_label.setdefault(lbl, {
                "label": lbl,
                "max_score": 0.0,
                "area_fracs": [],
                "diag_fracs": [],
                "pt_indices": [],
                "frame_tracks": [],
            })
            rec["max_score"] = max(rec["max_score"], float(inst["score"]))
            rec["area_fracs"].append(af)
            rec["diag_fracs"].append(df)
            if len(m_pts_idx) >= 10:
                sub = pts[m_pts_idx]
                med_p = np.median(sub, axis=0)
                rec["pt_indices"].extend(m_pts_idx.tolist())
                rec["frame_tracks"].append({
                    "kf": cam.get("name", f"kf_{k_i:02d}"),
                    "t": cam.get("t", 0.0),
                    "centroid_xyz": [round(float(x), 3) for x in med_p],
                    "area_frac": round(af, 5),
                })

    out: list[dict[str, Any]] = []
    for lbl, rec in by_label.items():
        uniq_idx = sorted(set(rec["pt_indices"]))
        if len(uniq_idx) < 15:
            continue
        sub = pts[uniq_idx]
        lo = np.percentile(sub, 4, axis=0)
        hi = np.percentile(sub, 96, axis=0)
        vis = compute_visibility_lod(rec["area_fracs"], rec["diag_fracs"], n_kf)
        out.append({
            "label": lbl,
            "max_score": round(rec["max_score"], 3),
            "point_count": len(uniq_idx),
            "world_aabb": {
                "min": [round(float(x), 2) for x in lo],
                "max": [round(float(x), 2) for x in hi],
                "center": [round(float(0.5 * (lo[i] + hi[i])), 2) for i in range(3)],
                "extents": [round(float(hi[i] - lo[i]), 2) for i in range(3)],
            },
            "visibility_lod": vis,
            "frame_tracks": rec["frame_tracks"],
        })
    out.sort(key=lambda x: (x["visibility_lod"]["S1"], x["point_count"]), reverse=True)
    return out[:14]


# ===================================================================== Visual Blueprint & Keyframe Anchor Overlay


_CLUSTER_PALETTE = [
    (255, 95, 85),
    (75, 225, 255),
    (120, 255, 130),
    (255, 210, 65),
    (235, 120, 255),
    (255, 145, 70),
    (115, 170, 255),
    (185, 255, 95),
]


def _render_layout_blueprint(
    pts: np.ndarray,
    cols: np.ndarray,
    exact_cams: list[dict[str, Any]],
    facade_frame: dict[str, Any],
    clusters: list[dict[str, Any]],
    out_png: Path,
) -> Path:
    """Render 2-panel annotated metric blueprint: Top-Down World (X-Y) + Facade-Aligned (U-V) with clusters & cameras."""
    pw, ph = 640, 640
    canvas = Image.new("RGB", (pw * 2 + 24, ph + 64), (13, 16, 22))
    draw = ImageDraw.Draw(canvas)

    cam_xyz = np.asarray([c["position"] for c in exact_cams], dtype=np.float64) if exact_cams else np.zeros((1, 3))
    origin = np.asarray(facade_frame["origin_xyz"], dtype=np.float64)
    u_ax = np.asarray(facade_frame["u_axis_right"], dtype=np.float64)
    v_ax = np.asarray(facade_frame["v_axis_toward_camera"], dtype=np.float64)

    rel_pts = pts - origin[None, :] if len(pts) else np.zeros((0, 3))
    pts_uv = np.stack([
        np.einsum("ij,j->i", rel_pts, u_ax),
        np.einsum("ij,j->i", rel_pts, v_ax),
    ], axis=1) if len(pts) else np.zeros((0, 2))
    rel_cam = cam_xyz - origin[None, :]
    cam_uv = np.stack([
        np.einsum("ij,j->i", rel_cam, u_ax),
        np.einsum("ij,j->i", rel_cam, v_ax),
    ], axis=1)

    def _draw_panel(pts_2d: np.ndarray, cam_2d: np.ndarray, box_key: str, ox: int, title: str, xl: str, yl: str, draw_axes: bool = False) -> None:
        all_2d = np.vstack([pts_2d, cam_2d]) if len(pts_2d) else cam_2d
        lo = np.percentile(all_2d, 2, axis=0) if len(all_2d) > 10 else all_2d.min(axis=0)
        hi = np.percentile(all_2d, 98, axis=0) if len(all_2d) > 10 else all_2d.max(axis=0)
        lo = np.minimum(lo, cam_2d.min(axis=0))
        hi = np.maximum(hi, cam_2d.max(axis=0))
        span = max(4.0, float(np.max(hi - lo)) * 1.18)
        mid = 0.5 * (lo + hi)
        pad = 38

        def _p(xy: np.ndarray | list[float]) -> tuple[int, int]:
            px = ox + pad + int(((float(xy[0]) - (mid[0] - span / 2)) / span) * (pw - 2 * pad))
            py = 48 + ph - pad - int(((float(xy[1]) - (mid[1] - span / 2)) / span) * (ph - 2 * pad))
            return px, py

        draw.rectangle([ox, 48, ox + pw, 48 + ph], outline=(58, 70, 88), fill=(18, 22, 30))
        draw.text((ox + 10, 14), f"{title} | span={span:.1f}m ({xl} vs {yl})", fill=(235, 242, 250))

        # Plot point cloud
        if len(pts_2d):
            step = max(1, len(pts_2d) // 22000)
            for p, c in zip(pts_2d[::step], cols[::step]):
                px, py = _p(p)
                if ox < px < ox + pw and 48 < py < 48 + ph:
                    canvas.putpixel((px, py), (int(c[0] * 0.72), int(c[1] * 0.72), int(c[2] * 0.72)))

        # Draw facade axes on world XY panel
        if draw_axes:
            o2 = _p(origin[:2])
            u_end = _p(origin[:2] + u_ax[:2] * (span * 0.22))
            v_end = _p(origin[:2] + v_ax[:2] * (span * 0.16))
            draw.line([o2, u_end], fill=(255, 80, 80), width=3)
            draw.line([o2, v_end], fill=(80, 255, 140), width=3)
            draw.text((u_end[0] + 4, u_end[1] - 6), f"+u (yaw={facade_frame['facade_yaw_deg']}deg)", fill=(255, 120, 120))
            draw.text((v_end[0] + 4, v_end[1] - 6), "+v (cam-side)", fill=(120, 255, 160))

        # Draw top clusters
        for ci, cl in enumerate(clusters[:8]):
            col = _CLUSTER_PALETTE[ci % len(_CLUSTER_PALETTE)]
            if box_key == "world":
                bmin = cl["world_aabb"]["min"][:2]
                bmax = cl["world_aabb"]["max"][:2]
            else:
                bmin = cl["facade_uvz_obb"]["min_uvz"][:2]
                bmax = cl["facade_uvz_obb"]["max_uvz"][:2]
            p1 = _p([bmin[0], bmax[1]])
            p2 = _p([bmax[0], bmin[1]])
            x1, x2 = min(p1[0], p2[0]), max(p1[0], p2[0])
            y1, y2 = min(p1[1], p2[1]), max(p1[1], p2[1])
            draw.rectangle([x1, y1, x2, y2], outline=col, width=2)
            lod = cl["visibility_lod"]["lod"]
            draw.text((x1 + 3, max(50, y1 - 12)), f"{cl['id']}[{lod}]", fill=col)

        # Draw camera trajectory corridor
        cpx = [_p(c) for c in cam_2d]
        if len(cpx) >= 2:
            draw.line(cpx, fill=(255, 210, 50), width=3)
        for idx in (0, len(cpx) // 2, len(cpx) - 1):
            if 0 <= idx < len(cpx):
                cx, cy = cpx[idx]
                draw.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=(255, 70, 60))
                draw.text((cx + 6, cy - 6), f"f{idx}", fill=(255, 235, 145))

    _draw_panel(pts[:, :2] if len(pts) else np.zeros((0, 2)), cam_xyz[:, :2], "world", 8, "WORLD METRIC TOP-DOWN (X-Y)", "X(m)", "Y(m)", draw_axes=True)
    _draw_panel(pts_uv, cam_uv, "facade", pw + 16, f"FACADE FRAME W(U,V) yaw={facade_frame['facade_yaw_deg']}deg", "U-right(m)", "V-cam(m)")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, "PNG")
    return out_png


def _render_keyframe_anchor_overlay(
    kf_cams: list[dict[str, Any]],
    frame_paths: list[Path],
    facade_frame: dict[str, Any],
    clusters: list[dict[str, Any]],
    img_w: int,
    img_h: int,
    out_png: Path,
) -> Path | None:
    """Project discovered 3D cluster boxes and facade coordinate origin onto keyframes."""
    existing = [(cam, fp) for cam, fp in zip(kf_cams, frame_paths) if fp and fp.is_file()]
    if not existing:
        return None

    tw, th = 640, 360
    cols = 2
    rows = max(1, math.ceil(len(existing) / cols))
    hdr, bar = 32, 22
    canvas = Image.new("RGB", (cols * tw + 16, hdr + rows * (th + bar) + 12), (14, 17, 22))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), "3D LAYOUT ANCHOR PROJECTION — Facade Origin F(u,v,z) & Top Metric Clusters (L2/L1/L0)", fill=(235, 242, 250))

    origin = np.asarray(facade_frame["origin_xyz"], dtype=np.float64)
    u_ax = np.asarray(facade_frame["u_axis_right"], dtype=np.float64)
    v_ax = np.asarray(facade_frame["v_axis_toward_camera"], dtype=np.float64)
    z_ax = np.asarray(facade_frame["z_axis_up"], dtype=np.float64)
    axis_len = 10.0

    for idx, (cam, fp) in enumerate(existing):
        r, c = divmod(idx, cols)
        ox = 8 + c * tw
        oy = hdr + r * (th + bar)
        with Image.open(fp) as im:
            canvas.paste(im.convert("RGB").resize((tw, th), Image.Resampling.LANCZOS), (ox, oy))

        cname = cam.get("name", f"kf_{idx:02d}")
        # Draw cluster projected 2D boxes
        for ci, cl in enumerate(clusters[:6]):
            box = cl.get("kf_boxes_norm_uv_depth", {}).get(cname)
            if not box:
                continue
            col = _CLUSTER_PALETTE[ci % len(_CLUSTER_PALETTE)]
            x1 = ox + int(box[0] * tw)
            y1 = oy + int(box[1] * th)
            x2 = ox + int(box[2] * tw)
            y2 = oy + int(box[3] * th)
            draw.rectangle([x1, y1, x2, y2], outline=col, width=2)
            ext = cl["facade_uvz_obb"]["extents_uvz"]
            lbl = f"{cl['id']}[{cl['visibility_lod']['lod']}] {ext[0]:.0f}x{ext[2]:.0f}m d={box[4]:.0f}m"
            draw.text((x1 + 3, max(oy + 2, y1 + 2)), lbl, fill=col)

        # Project facade origin + axes
        axis_pts = np.stack([origin, origin + u_ax * axis_len, origin + v_ax * axis_len, origin + z_ax * axis_len], axis=0)
        M = np.asarray(cam["matrix_world"], dtype=np.float64)
        uv, _, valid = project_points_blender_cam(axis_pts, M, float(cam["fov"]), tw, th)
        if valid[0]:
            p0 = (ox + int(uv[0, 0]), oy + int(uv[0, 1]))
            for ai, (acol, albl) in enumerate([( (255, 70, 70), "+u"), ((70, 255, 130), "+v"), ((80, 170, 255), "+z")], start=1):
                if valid[ai]:
                    p1 = (ox + int(uv[ai, 0]), oy + int(uv[ai, 1]))
                    draw.line([p0, p1], fill=acol, width=3)
                    draw.text((p1[0] + 2, p1[1] - 6), albl, fill=acol)

        draw.rectangle([ox, oy + th, ox + tw, oy + th + bar], fill=(22, 27, 36))
        draw.text((ox + 8, oy + th + 4), f"{cname} | t={cam.get('t', 0.0)}s", fill=(220, 230, 240))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, "PNG")
    return out_png


# ===================================================================== Main Entrypoint


def build_3d_layout(
    obs_dir: Path,
    *,
    mask2former_weights: str | None = None,
    sam_weights: str | None = None,
    gdino_weights: str | None = None,
    seg_prompt: str | None = None,
    max_clusters: int = 10,
) -> dict[str, Any]:
    """Run SceneAnything Sec. 3.3 3D Layout + Visibility-Driven LOD extraction on calibrated `obs_dir`."""
    obs_dir = Path(obs_dir).resolve()
    cams_path = obs_dir / "cameras_aligned.json"
    ply_path = obs_dir / "pointcloud_prior.ply"
    if not cams_path.is_file():
        raise FileNotFoundError(f"Missing cameras_aligned.json in {obs_dir}")

    cams_doc = json.loads(cams_path.read_text(encoding="utf-8"))
    img_w = int(cams_doc.get("width", 1280))
    img_h = int(cams_doc.get("height", 720))
    kf_cams = cams_doc.get("cameras") or cams_doc.get("camera_track") or []
    exact_cams = cams_doc.get("exact_frames") or kf_cams
    cam_positions = np.asarray([c["position"] for c in exact_cams], dtype=np.float64) if exact_cams else np.zeros((1, 3))

    pts, cols = load_ascii_ply(ply_path) if ply_path.is_file() else (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint8))

    # 1. Ground plane & vertical architectural facade frame W(u, v, z)
    ground_raw = _fit_horizontal_ground_plane(pts)
    ground_inlier_mask = ground_raw.pop("inlier_mask")
    non_ground_mask = (~ground_inlier_mask) & (pts[:, 2] > ground_raw["ground_z_m"] + 0.15) if len(pts) else np.zeros((0,), dtype=bool)
    facades, facade_frame = _fit_vertical_facade_planes(pts, non_ground_mask, cam_positions, ground_raw["ground_z_m"])

    # 2. Pure-geometry 3D structural clusters + SceneAnything Eq. (1)-(2) Visibility LOD
    clusters = _cluster_nonground_structures(
        pts, cols, non_ground_mask, facade_frame, kf_cams, img_w, img_h, max_clusters=max_clusters,
    )

    # 3. Camera corridor safety envelope
    corridor = _compute_camera_corridor(pts, exact_cams, facade_frame)

    # 4. Resolve keyframe image paths (if present on disk)
    kf_track = cams_doc.get("camera_track") or kf_cams
    kf_frame_paths = [Path(c["frame_path"]) if c.get("frame_path") else Path("") for c in kf_track]

    # 5. Optional Mask2Former + SAM Sec. 3.3 semantic/instance 3D lifting
    segmentation_info: dict[str, Any] = {
        "mode": "pure_geometry",
        "mask2former_enabled": False,
        "sam_enabled": False,
        "notes": "Using pure-geometry RANSAC facade + sparse-voxel 3D clustering + Eq.(1)-(2) projected visibility LOD.",
    }
    valid_kf_imgs = [p for p in kf_frame_paths if p and p.is_file()]
    if mask2former_weights and valid_kf_imgs and len(valid_kf_imgs) == len(kf_cams):
        try:
            m2f = _run_optional_mask2former(valid_kf_imgs, mask2former_weights)
            assoc = _associate_3d_points_to_semantic_maps(pts, kf_cams, m2f["seg_maps"], m2f["id2label"], img_w, img_h)
            segmentation_info["mode"] = "mask2former_3d_lifted"
            segmentation_info["mask2former_enabled"] = True
            segmentation_info["mask2former_3d"] = assoc
            segmentation_info["notes"] = "Mask2Former semantic masks lifted to 3D via Z-buffer occlusion filtering."
        except Exception as exc:
            segmentation_info["mask2former_error"] = str(exc)

    if sam_weights and gdino_weights and valid_kf_imgs and len(valid_kf_imgs) == len(kf_cams):
        try:
            queries = _extract_default_seg_queries(seg_prompt)
            gs = _run_optional_gdino_sam2(valid_kf_imgs, gdino_weights, sam_weights, text_queries=queries)
            inst_3d = _associate_3d_points_to_instances(pts, kf_cams, gs["masks_per_frame"])
            segmentation_info["sam_enabled"] = True
            segmentation_info["gdino_queries"] = gs["queries"]
            segmentation_info["sam_instances_3d"] = inst_3d
            segmentation_info["mode"] = (
                "mask2former_gdino_sam2_3d_lifted" if segmentation_info["mask2former_enabled"] else "gdino_sam2_3d_lifted"
            )
            segmentation_info["notes"] = "Mask2Former semantics + GroundingDINO & SAM 2.1 instance masks lifted to 3D with Z-buffer occlusion filtering."
        except Exception as exc:
            segmentation_info["sam_error"] = str(exc)
    elif sam_weights:
        segmentation_info["sam_weights_requested"] = str(sam_weights)
        segmentation_info["sam_note"] = "Pass --gdino-weights alongside --sam-weights to enable open-vocab GroundingDINO + SAM 2.1 3D instance lifting."

    # 6. Visual diagnostics
    blueprint_png = _render_layout_blueprint(pts, cols, exact_cams, facade_frame, clusters, obs_dir / "layout_blueprint.png")
    overlay_png = _render_keyframe_anchor_overlay(
        kf_cams, kf_frame_paths, facade_frame, clusters, img_w, img_h, obs_dir / "layout_anchors_overlay.png"
    )

    layout_doc = {
        "schema_version": "sceneverse-sa-layout3d-v1",
        "units": "meters" if cams_doc.get("metric_calibrated") else "raw_prior_units_UNSCALED",
        "metric_calibrated": bool(cams_doc.get("metric_calibrated", False)),
        "metric_scale_factor": cams_doc.get("cumulative_scale_factor", 1.0),
        "ground_plane": ground_raw,
        "dominant_facade_frame": facade_frame,
        "detected_vertical_facades": facades,
        "camera_corridor": corridor,
        "structural_clusters": clusters,
        "segmentation": segmentation_info,
        "visuals": {
            "layout_blueprint": str(blueprint_png),
            "layout_anchors_overlay": str(overlay_png) if overlay_png else None,
        },
    }
    out_json = obs_dir / "scene_layout_3d.json"
    out_json.write_text(json.dumps(layout_doc, indent=2), encoding="utf-8")

    # Also register into prior_layout.json if it exists
    prior_p = obs_dir / "prior_layout.json"
    if prior_p.is_file():
        pdoc = json.loads(prior_p.read_text(encoding="utf-8"))
        pdoc["scene_layout_3d_path"] = str(out_json)
        pdoc["layout_blueprint"] = str(blueprint_png)
        if overlay_png:
            pdoc["layout_anchors_overlay"] = str(overlay_png)
        prior_p.write_text(json.dumps(pdoc, indent=2), encoding="utf-8")

    print(
        f"[SA-LAYOUT3D] DONE ground_z={ground_raw['ground_z_m']}m "
        f"facade_yaw={facade_frame['facade_yaw_deg']}deg facades={len(facades)} "
        f"clusters={len(clusters)} blueprint={blueprint_png}"
    )
    return layout_doc


def format_layout_brief_for_owner(layout_doc: dict[str, Any]) -> str:
    """Format a compact, high-signal Markdown block for Scene-Owner Stage 1 prompt."""
    gp = layout_doc.get("ground_plane") or {}
    ff = layout_doc.get("dominant_facade_frame") or {}
    cc = layout_doc.get("camera_corridor") or {}
    facades = layout_doc.get("detected_vertical_facades") or []
    clusters = layout_doc.get("structural_clusters") or []

    lines = [
        "### Automatic 3D Scene Layout & Dominant Facade Frame (`scene_layout_3d.json` — SceneAnything Sec. 3.3)",
        f"- **Coordinate Units**: `{layout_doc.get('units')}` (metric_calibrated={layout_doc.get('metric_calibrated')}, scale={layout_doc.get('metric_scale_factor')}x)",
        f"- **Ground / Horizontal Deck Datum**: `dominant_horizontal_z = {gp.get('ground_z_m')} m` (inlier_ratio={gp.get('inlier_ratio')}), `lowest_surface_z = {gp.get('lowest_surface_z_m')} m`",
        f"- **Dominant Architectural Facade Frame `W(u, v, z)`**:",
        f"  - `facade_yaw_deg = {ff.get('facade_yaw_deg')}°` (align hero facades & parallel structures to this EXACT yaw — do NOT assume world +X/+Y!)",
        f"  - `origin_xyz = {ff.get('origin_xyz')}`",
        f"  - `u_axis_right = {ff.get('u_axis_right')}` (right along facade as seen from cameras)",
        f"  - `v_axis_toward_camera = {ff.get('v_axis_toward_camera')}` (`+v` = camera side, `-v` = behind facade)",
    ]
    if facades:
        f0 = facades[0]
        lines.append(
            f"  - Primary Facade `F0`: width_u=`{f0['width_u_m']}m` (u in {f0['u_range_m']}), "
            f"height_z=`{f0['height_above_ground_m']}m`, camera_distance_v=`{f0['camera_distance_v_m']}m`"
        )
    if cc:
        lines.append(f"- **CAMERA CORRIDOR SAFETY ENVELOPE**: {cc.get('safety_rule')}")
        lines.append(
            f"  - Trajectory: start={cc.get('start_xyz')}, mid={cc.get('mid_xyz')}, end={cc.get('end_xyz')} "
            f"(path={cc.get('path_length_m')}m, min_clearance={cc.get('min_pointcloud_clearance_m')}m)"
        )
    lines.append("- **Top Detected 3D Structural Clusters (with SceneAnything Eq. 1-2 Visibility LOD)**:")
    for cl in clusters[:8]:
        wb = cl["world_aabb"]
        fb = cl["facade_uvz_obb"]
        vl = cl["visibility_lod"]
        lines.append(
            f"  - `{cl['id']}` [**{vl['lod']}** | S1={vl['S1']}, S2={vl['S2']}, vis={vl['visible_frames']}f]: "
            f"world_center={wb['center']}, world_extents={wb['extents']}m | "
            f"facade_uvz_center={fb['center_uvz']}, uvz_extents={fb['extents_uvz']}m, rgb={cl['dominant_rgb']}"
        )
    seg = layout_doc.get("segmentation") or {}
    m2f_objs = (seg.get("mask2former_3d") or {}).get("semantic_objects") or []
    if m2f_objs:
        lines.append("- **Mask2Former 3D Semantic Regions (Sec. 3.3 Z-Buffer Lifted)**:")
        for so in m2f_objs[:10]:
            vl = so["visibility_lod"]
            wb = so["world_aabb"]
            lines.append(
                f"  - `{so['semantic_class']}` [**{vl['lod']}** | S1={vl['S1']}, pts={so['point_count']}]: "
                f"bounds={wb['min']}..{wb['max']}, extents={wb['extents']}m"
            )
    sam_objs = seg.get("sam_instances_3d") or []
    if sam_objs:
        lines.append("- **GroundingDINO + SAM 2.1 Open-Vocab 3D Instances & Motion Tracks (Sec. 3.3)**:")
        for io in sam_objs[:10]:
            vl = io["visibility_lod"]
            wb = io["world_aabb"]
            tr = io.get("frame_tracks") or []
            motion_s = f", track={tr[0]['centroid_xyz']} -> {tr[-1]['centroid_xyz']}" if len(tr) >= 2 else ""
            lines.append(
                f"  - `{io['label']}` [**{vl['lod']}** | score={io['max_score']}, S1={vl['S1']}]: "
                f"center={wb['center']}, extents={wb['extents']}m{motion_s}"
            )
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Build SceneAnything Sec. 3.3 metric 3D scene layout & LOD from observations/.")
    p.add_argument("--obs-dir", required=True, help="Path to observations/ directory")
    p.add_argument("--mask2former-weights", default=None, help="Optional local HuggingFace Mask2Former directory")
    p.add_argument("--sam-weights", default=None, help="Optional local SAM 2.1 / SAM 3.1 weights path")
    p.add_argument("--gdino-weights", default=None, help="Optional local GroundingDINO weights directory")
    p.add_argument("--seg-prompt", default=None, help="Scene description prompt used to seed open-vocab GroundingDINO queries")
    p.add_argument("--max-clusters", type=int, default=10)
    args = p.parse_args()
    build_3d_layout(
        Path(args.obs_dir).resolve(),
        mask2former_weights=args.mask2former_weights,
        sam_weights=args.sam_weights,
        gdino_weights=args.gdino_weights,
        seg_prompt=args.seg_prompt,
        max_clusters=args.max_clusters,
    )


if __name__ == "__main__":
    main()
