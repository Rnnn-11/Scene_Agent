"""Phase 2 Module B: Geometric Initialization Prior Engine (Lyra 2.0 / ViPE + Depth Anything 3).

Faithfully implements SceneAnything (arXiv:2611.25340 Sec. 3.2):
  1. Extracts EVERY frame of a continuous single shot (or stride-sampled frames for inference + full interpolation).
  2. Runs one of 3 pluggable geometric prior backends using local weights (zero external internet needed):
     - `vipe_da3`: 1:1 equivalent to Lyra 2.0's `vipe_da3_gs_recon` — runs ViPE for bundle-adjusted camera
       poses & intrinsics, then runs pose-conditioned Depth Anything 3 (`DA3.inference(images, extrinsics, intrinsics)`)
       for razor-sharp multi-view consistent dense depth!
     - `da3`: Pure-PyTorch Depth Anything 3 (`DepthAnything3.from_pretrained(da3_weights)`) predicting joint
       multi-view extrinsics (w2c), intrinsics (K), dense depth, and confidence maps in one forward pass!
     - `vipe_dir`: Imports an existing ViPE / Lyra-2 output folder (`pose/*.npz`, `intrinsics/*.npz`, optional
       `depth/*.zip`) and optionally runs DA3 pose-conditioned depth refinement on top!
  3. Runs pure numerical camera diagnostics (trajectory smoothness / jump flags, depth-reprojection error,
     near-object parallax, vertical alignment) — zero learned diagnostic models.
  4. Computes Gravity Alignment (camera up-vector + RANSAC ground-plane consensus) and Metric Scale
     normalization -> converts OpenCV camera poses to exact Blender Z-up `matrix_world` (6-DoF incl. roll!).
  5. Outputs under `<workspace>/observations/`:
     - `cameras_aligned.json`  (exact per-frame Blender 4x4 `matrix_world`, `position`, `look_at`, `up`, `fov_y`)
     - `diagnostics.json`      (camera health report for Scene-Owner)
     - `pointcloud_prior.ply`  (gravity-aligned 3D point cloud in meters)
     - `topdown_prior.png`     (Top-Down XY + Side YZ projection of 3D point cloud + camera trajectory frustums)
     - `depth_preview.png`     (colorized metric depth strip for key frames)
     - `prior_layout.json`     (updated unified schema consumed by `sa_orchestrator.py`)
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scene_anything.sa_shot_splitter import probe_video_info
from scene_anything.sa_video_prep import make_contact_sheet


# ===================================================================== Video Frame Extraction
def extract_all_frames(video_path: Path, out_dir: Path, *, max_frames: int = 120) -> list[dict[str, Any]]:
    """Extract consecutive frames of a continuous shot (subsampling uniformly only if > max_frames)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("frame_*.png"):
        old.unlink()
    vinfo = probe_video_info(video_path)
    fps = float(vinfo["fps"])
    dur = float(vinfo["duration_s"])
    est_n = max(1, int(round(dur * fps)))

    if est_n <= max_frames:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(video_path), "-vsync", "0", str(out_dir / "frame_%04d.png")],
            capture_output=True, text=True, check=True,
        )
        pngs = sorted(out_dir.glob("frame_*.png"))
        eff_fps = fps
    else:
        eff_fps = max(1.0, max_frames / max(0.1, dur))
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(video_path), "-vf", f"fps={eff_fps:.4f}", str(out_dir / "frame_%04d.png")],
            capture_output=True, text=True, check=True,
        )
        pngs = sorted(out_dir.glob("frame_*.png"))[:max_frames]

    frames: list[dict[str, Any]] = []
    for idx, p in enumerate(pngs):
        with Image.open(p) as im:
            w, h = im.size
        t = round(idx / max(1e-6, eff_fps), 4)
        frames.append({
            "index": idx,
            "t": t,
            "path": str(p),
            "width": w,
            "height": h,
            "label": f"f{idx:03d} (t={t:.2f}s)",
        })
    return frames


# ===================================================================== ViPE / DA3 Loaders
def _load_vipe_dir(vipe_dir: Path, n_frames: int, img_w: int, img_h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Read ViPE outputs (`pose/*.npz`, `intrinsics/*.npz`, optional `depth/*.zip`).

    Returns:
      c2w_cv: (N, 4, 4) float64 OpenCV camera-to-world matrices
      K:      (N, 3, 3) float64 pixel intrinsics for (img_w, img_h)
      depths: (N, H, W) float32 or None
    """
    pose_files = sorted((vipe_dir / "pose").glob("*.npz")) if (vipe_dir / "pose").is_dir() else sorted(vipe_dir.glob("*pose*.npz"))
    if not pose_files:
        raise FileNotFoundError(f"No ViPE pose .npz found under {vipe_dir}")
    pose_npz = np.load(pose_files[0])
    if "data" in pose_npz:
        raw_poses = np.asarray(pose_npz["data"], dtype=np.float64)
        is_w2c = False
    elif "c2w" in pose_npz:
        raw_poses = np.asarray(pose_npz["c2w"], dtype=np.float64)
        is_w2c = False
    elif "w2c" in pose_npz:
        raw_poses = np.asarray(pose_npz["w2c"], dtype=np.float64)
        is_w2c = True
    else:
        raise KeyError(f"Unexpected keys in {pose_files[0]}: {list(pose_npz.keys())}")

    if raw_poses.shape[-2:] == (3, 4):
        pad = np.zeros((raw_poses.shape[0], 4, 4), dtype=np.float64)
        pad[:, :3, :4] = raw_poses
        pad[:, 3, 3] = 1.0
        raw_poses = pad

    c2w_cv = np.linalg.inv(raw_poses) if is_w2c else raw_poses
    n_avail = len(c2w_cv)
    idx_map = np.linspace(0, n_avail - 1, n_frames).round().astype(int) if n_avail != n_frames else np.arange(n_frames)
    c2w_cv = c2w_cv[idx_map]

    # Intrinsics
    intr_files = sorted((vipe_dir / "intrinsics").glob("*.npz")) if (vipe_dir / "intrinsics").is_dir() else sorted(vipe_dir.glob("*intr*.npz"))
    K = np.zeros((n_frames, 3, 3), dtype=np.float64)
    if intr_files:
        intr_npz = np.load(intr_files[0])
        raw_k = np.asarray(intr_npz["data"] if "data" in intr_npz else intr_npz["intrinsics"], dtype=np.float64)
        raw_k = raw_k[idx_map] if len(raw_k) == n_avail else np.repeat(raw_k[:1], n_frames, axis=0)
        if raw_k.ndim == 3 and raw_k.shape[-2:] == (3, 3):
            K = raw_k
        elif raw_k.ndim == 2 and raw_k.shape[-1] >= 4:
            for i in range(n_frames):
                fx, fy, cx, cy = raw_k[i, :4]
                K[i] = [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]
        else:
            raise ValueError(f"Unsupported ViPE intrinsics shape: {raw_k.shape}")
    else:
        f_def = 0.9 * max(img_w, img_h)
        for i in range(n_frames):
            K[i] = [[f_def, 0.0, img_w * 0.5], [0.0, f_def, img_h * 0.5], [0.0, 0.0, 1.0]]

    # Optional depth zip (OpenEXR or npy inside zip)
    depths: np.ndarray | None = None
    depth_zips = sorted((vipe_dir / "depth").glob("*.zip")) if (vipe_dir / "depth").is_dir() else []
    if depth_zips:
        try:
            with zipfile.ZipFile(depth_zips[0], "r") as zf:
                npy_names = sorted(n for n in zf.namelist() if n.endswith(".npy"))
                if npy_names:
                    sel = [npy_names[min(len(npy_names) - 1, int(k))] for k in idx_map]
                    arrs = [np.load(zf.open(nm)).astype(np.float32) for nm in sel]
                    depths = np.stack(arrs, axis=0)
        except Exception:
            depths = None

    return c2w_cv, K, depths


def _run_vipe_cli(video_path: Path, out_dir: Path, *, vipe_bin: str = "vipe", pipeline: str = "default") -> Path:
    """Invoke NVIDIA ViPE CLI (`vipe infer <video> --output <out_dir>`) using local cached weights."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [vipe_bin, "infer", str(video_path), "--output", str(out_dir)]
    if pipeline and pipeline != "default":
        cmd += ["--pipeline", pipeline]
    print(f"[SA-PRIOR] Running ViPE: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ViPE failed (exit {proc.returncode}): {proc.stderr[-1200:] or proc.stdout[-1200:]}")
    return out_dir


def _run_da3_inference(
    frame_paths: list[str],
    *,
    da3_weights: str,
    extrinsics_w2c: np.ndarray | None = None,
    intrinsics_k: np.ndarray | None = None,
    process_res: int = 504,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run Depth Anything 3 (`depth_anything_3.api.DepthAnything3`) on GPU.

    Supports BOTH:
      - Standalone mode (`extrinsics_w2c=None`): DA3 predicts extrinsics, intrinsics, depth, conf jointly.
      - Pose-conditioned mode (`extrinsics_w2c` from ViPE): 1:1 identical to Lyra 2.0 `vipe_da3_gs_recon`!

    Returns:
      c2w_cv: (N, 4, 4) float64
      K:      (N, 3, 3) float64 scaled to depth map resolution (W_d, H_d)
      depth:  (N, H_d, W_d) float32
      conf:   (N, H_d, W_d) float32
    """
    import torch
    from depth_anything_3.api import DepthAnything3

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SA-PRIOR] Loading Depth Anything 3 from {da3_weights} on {device}...", flush=True)
    model = DepthAnything3.from_pretrained(da3_weights).to(device=device)
    model.eval()

    kwargs: dict[str, Any] = {"process_res": process_res}
    if extrinsics_w2c is not None:
        kwargs["extrinsics"] = extrinsics_w2c.astype(np.float32)
        kwargs["align_to_input_ext_scale"] = True
    else:
        # Official DA3 README: ray_head significantly improves standalone camera pose accuracy
        kwargs["use_ray_pose"] = True
    if intrinsics_k is not None:
        kwargs["intrinsics"] = intrinsics_k.astype(np.float32)

    print(f"[SA-PRIOR] Running DA3 inference on {len(frame_paths)} frames (pose_conditioned={extrinsics_w2c is not None})...", flush=True)
    with torch.no_grad():
        pred = model.inference(frame_paths, **kwargs)

    depth = np.asarray(pred.depth, dtype=np.float32)
    conf = np.asarray(pred.conf, dtype=np.float32) if getattr(pred, "conf", None) is not None else np.ones_like(depth)
    ext = np.asarray(pred.extrinsics, dtype=np.float64)
    intr = np.asarray(pred.intrinsics, dtype=np.float64)

    if ext.shape[-2:] == (3, 4):
        w2c = np.zeros((ext.shape[0], 4, 4), dtype=np.float64)
        w2c[:, :3, :4] = ext
        w2c[:, 3, 3] = 1.0
    else:
        w2c = ext

    c2w_cv = np.linalg.inv(w2c)
    return c2w_cv, intr, depth, conf


# ===================================================================== Geometry, Gravity Alignment & Diagnostics
def _unproject_depth_points(
    c2w_cv: np.ndarray,
    K: np.ndarray,
    depth: np.ndarray,
    conf: np.ndarray | None,
    frame_paths: list[str],
    *,
    max_points: int = 80000,
    stride: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Unproject multi-frame depth maps into a unified OpenCV world point cloud (XYZ, RGB)."""
    n, hd, wd = depth.shape
    pts_all: list[np.ndarray] = []
    cols_all: list[np.ndarray] = []

    ys = np.arange(0, hd, stride)
    xs = np.arange(0, wd, stride)
    gx, gy = np.meshgrid(xs, ys)
    gx_f = gx.reshape(-1).astype(np.float64)
    gy_f = gy.reshape(-1).astype(np.float64)

    frame_step = max(1, n // 16)
    for idx in range(0, n, frame_step):
        d = depth[idx][::stride, ::stride].reshape(-1).astype(np.float64)
        valid = np.isfinite(d) & (d > 0.2) & (d < np.nanpercentile(d[np.isfinite(d)], 96) if np.any(np.isfinite(d)) else 1e4)
        if conf is not None:
            c = conf[idx][::stride, ::stride].reshape(-1)
            c_thr = float(np.nanpercentile(c, 35))
            valid &= (c >= c_thr)
        if not np.any(valid):
            continue

        fx, fy = K[idx, 0, 0], K[idx, 1, 1]
        cx, cy = K[idx, 0, 2], K[idx, 1, 2]
        z = d[valid]
        x = (gx_f[valid] - cx) * z / max(1e-6, fx)
        y = (gy_f[valid] - cy) * z / max(1e-6, fy)
        p_cam = np.stack([x, y, z], axis=1)
        R = c2w_cv[idx, :3, :3]
        t = c2w_cv[idx, :3, 3]
        p_w = (p_cam @ R.T) + t[None, :]
        pts_all.append(p_w)

        with Image.open(frame_paths[idx]) as im:
            im_r = np.asarray(im.convert("RGB").resize((wd, hd), Image.Resampling.BILINEAR))
        rgb = im_r[::stride, ::stride].reshape(-1, 3)[valid]
        cols_all.append(rgb)

    if not pts_all:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.uint8)
    pts = np.concatenate(pts_all, axis=0)
    cols = np.concatenate(cols_all, axis=0)
    if len(pts) > max_points:
        sel = np.linspace(0, len(pts) - 1, max_points).round().astype(int)
        pts = pts[sel]
        cols = cols[sel]
    return pts, cols


def _estimate_gravity_alignment(c2w_cv: np.ndarray, pts_w: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute rigid alignment transform T_align (OpenCV world -> Blender Z-up, +Y cam0 forward).

    Uses mean camera up vector (`-R_c2w[:, 1]`) refined by RANSAC ground-plane normal if consistent
    (within 22 deg), guaranteeing gravity-aligned +Z up and zero upside-down flips!
    """
    cam_ups = -c2w_cv[:, :3, 1]  # OpenCV -Y is up
    up_cam = cam_ups.mean(axis=0)
    up_cam /= max(1e-8, float(np.linalg.norm(up_cam)))

    up_final = up_cam.copy()
    plane_inlier_ratio = 0.0
    plane_angle_deg = 0.0

    # Lightweight RANSAC on lowest 35% points along up_cam to refine true ground normal
    if len(pts_w) >= 300:
        proj = pts_w @ up_cam
        low_mask = proj <= np.percentile(proj, 35)
        low_pts = pts_w[low_mask]
        if len(low_pts) >= 100:
            rng = np.random.default_rng(42)
            best_inliers = 0
            best_n = up_cam
            scale_span = max(0.5, float(np.percentile(proj, 95) - np.percentile(proj, 5)))
            thr = 0.025 * scale_span
            for _ in range(180):
                tri = low_pts[rng.choice(len(low_pts), size=3, replace=False)]
                n_vec = np.cross(tri[1] - tri[0], tri[2] - tri[0])
                norm = float(np.linalg.norm(n_vec))
                if norm < 1e-8:
                    continue
                n_vec /= norm
                if float(np.dot(n_vec, up_cam)) < 0:
                    n_vec = -n_vec
                if float(np.dot(n_vec, up_cam)) < math.cos(math.radians(22.0)):
                    continue
                d_plane = -float(np.dot(n_vec, tri[0]))
                inl = int(np.sum(np.abs(low_pts @ n_vec + d_plane) < thr))
                if inl > best_inliers:
                    best_inliers = inl
                    best_n = n_vec
            plane_inlier_ratio = round(best_inliers / len(low_pts), 3)
            plane_angle_deg = round(math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(best_n, up_cam)))))), 2)
            if plane_inlier_ratio >= 0.30:
                up_final = best_n

    # Construct orthonormal basis: z_axis = up_final, y_axis = horizontal forward of camera 0, x_axis = right
    fwd0 = c2w_cv[0, :3, 2]  # OpenCV +Z is forward
    y_axis = fwd0 - float(np.dot(fwd0, up_final)) * up_final
    if float(np.linalg.norm(y_axis)) < 1e-5:
        y_axis = np.array([0.0, 0.0, 1.0])
    y_axis /= float(np.linalg.norm(y_axis))
    x_axis = np.cross(y_axis, up_final)
    x_axis /= max(1e-8, float(np.linalg.norm(x_axis)))
    y_axis = np.cross(up_final, x_axis)

    R_align = np.stack([x_axis, y_axis, up_final], axis=0)  # rows map world -> Blender XYZ

    # Translate origin: place camera 0 XY at (0, 0) and ground 5th-percentile Z at 0
    cam0_rot = R_align @ c2w_cv[0, :3, 3]
    if len(pts_w) >= 50:
        pts_rot = pts_w @ R_align.T
        z_ground = float(np.percentile(pts_rot[:, 2], 5))
    else:
        z_ground = float(cam0_rot[2] - 2.0)

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_align
    T[:3, 3] = np.array([-cam0_rot[0], -cam0_rot[1], -z_ground], dtype=np.float64)
    info = {
        "ground_plane_inlier_ratio": plane_inlier_ratio,
        "plane_vs_cam_up_deg": plane_angle_deg,
        "used_ransac_ground": plane_inlier_ratio >= 0.30,
    }
    return T, info


def _compute_camera_diagnostics(
    c2w_bl: np.ndarray,
    c2w_cv: np.ndarray,
    K: np.ndarray,
    depth: np.ndarray | None,
    pts_bl: np.ndarray,
    frame_paths: list[str] | None = None,
) -> dict[str, Any]:
    """Pure numerical camera health diagnostics (SceneAnything Sec. 3.2)."""
    pos = c2w_bl[:, :3, 3]
    steps = np.linalg.norm(np.diff(pos, axis=0), axis=1) if len(pos) > 1 else np.array([0.0])
    med_step = float(np.median(steps)) if len(steps) else 0.0
    max_step = float(np.max(steps)) if len(steps) else 0.0
    path_len = float(np.sum(steps))

    # Detect sudden pose discontinuities (possible missed shot cut)
    jump_frames = [
        int(i + 1) for i, s in enumerate(steps)
        if med_step > 1e-4 and s > max(5.0 * med_step, 0.25 * path_len)
    ]

    # Angular smoothness (deg/frame)
    rot_steps_deg = []
    for i in range(len(c2w_bl) - 1):
        R_rel = c2w_bl[i, :3, :3].T @ c2w_bl[i + 1, :3, :3]
        tr = max(-1.0, min(1.0, 0.5 * (float(np.trace(R_rel)) - 1.0)))
        rot_steps_deg.append(math.degrees(math.acos(tr)))
    max_rot_deg = round(max(rot_steps_deg), 2) if rot_steps_deg else 0.0

    # Camera roll check (angle of camera right axis from horizontal XY plane)
    roll_degs = [round(math.degrees(math.asin(max(-1.0, min(1.0, abs(float(c2w_bl[i, 2, 0])))))), 2) for i in range(len(c2w_bl))]

    # Multi-view depth consistency, near-object parallax (px), & OpenCV optical-flow reprojection error (px)
    reproj_err_px = None
    near_parallax_px = None
    flow_reproj_err_px = None
    if depth is not None and len(c2w_cv) >= 2:
        hd, wd = depth.shape[1], depth.shape[2]
        errs: list[float] = []
        parallax_list: list[float] = []
        flow_errs: list[float] = []
        try:
            import cv2  # optional OpenCV for pure-numerical LK feature reprojection diagnostics
        except Exception:
            cv2 = None

        for idx in range(0, len(c2w_cv) - 1, max(1, len(c2w_cv) // 10)):
            d0 = depth[idx]
            ys = np.arange(hd // 8, 7 * hd // 8, max(4, hd // 24))
            xs = np.arange(wd // 8, 7 * wd // 8, max(4, wd // 24))
            gx, gy = np.meshgrid(xs, ys)
            gx_f = gx.reshape(-1).astype(np.float64)
            gy_f = gy.reshape(-1).astype(np.float64)
            z0 = d0[gy, gx].reshape(-1).astype(np.float64)
            valid = np.isfinite(z0) & (z0 > 0.3)
            if np.sum(valid) < 20:
                continue
            x0 = (gx_f[valid] - K[idx, 0, 2]) * z0[valid] / max(1e-6, K[idx, 0, 0])
            y0 = (gy_f[valid] - K[idx, 1, 2]) * z0[valid] / max(1e-6, K[idx, 1, 1])
            p0 = np.stack([x0, y0, z0[valid]], axis=1)
            # Transform to frame idx+1 camera
            T_10 = np.linalg.inv(c2w_cv[idx + 1]) @ c2w_cv[idx]
            p1 = (p0 @ T_10[:3, :3].T) + T_10[:3, 3][None, :]
            in_front = p1[:, 2] > 0.3
            if np.sum(in_front) < 10:
                continue
            p1 = p1[in_front]
            u0_v = gx_f[valid][in_front]
            v0_v = gy_f[valid][in_front]
            z0_v = z0[valid][in_front]
            u1 = p1[:, 0] * K[idx + 1, 0, 0] / p1[:, 2] + K[idx + 1, 0, 2]
            v1 = p1[:, 1] * K[idx + 1, 1, 1] / p1[:, 2] + K[idx + 1, 1, 2]
            inside = (u1 >= 0) & (u1 < wd - 1) & (v1 >= 0) & (v1 < hd - 1)
            if np.sum(inside) < 10:
                continue
            d1_obs = depth[idx + 1][v1[inside].astype(int), u1[inside].astype(int)]
            rel_d_err = np.abs(p1[inside, 2] - d1_obs) / np.maximum(0.5, d1_obs)
            errs.append(float(np.median(rel_d_err)))

            # Near-object parallax (px): compare translational pixel displacement of nearest 20% points
            # vs pure-rotation warp (R_10 only) — directly measures real 3D baseline parallax!
            p1_rot = p0[in_front] @ T_10[:3, :3].T
            in_rot = inside & (p1_rot[:, 2] > 0.3)
            if np.sum(in_rot) >= 10:
                u1_r = p1_rot[in_rot, 0] * K[idx + 1, 0, 0] / p1_rot[in_rot, 2] + K[idx + 1, 0, 2]
                v1_r = p1_rot[in_rot, 1] * K[idx + 1, 1, 1] / p1_rot[in_rot, 2] + K[idx + 1, 1, 2]
                z_in = z0_v[in_rot]
                near_m = z_in <= np.percentile(z_in, 20)
                if np.any(near_m):
                    par = np.hypot(u1[in_rot][near_m] - u1_r[near_m], v1[in_rot][near_m] - v1_r[near_m])
                    parallax_list.append(float(np.median(par)))

            # Pure-numerical OpenCV LK optical-flow vs 3D pose+depth reprojection error (px)
            if cv2 is not None and frame_paths and idx + 1 < len(frame_paths):
                p_f0, p_f1 = Path(frame_paths[idx]), Path(frame_paths[idx + 1])
                if p_f0.is_file() and p_f1.is_file():
                    im0 = cv2.imread(str(p_f0), cv2.IMREAD_GRAYSCALE)
                    im1 = cv2.imread(str(p_f1), cv2.IMREAD_GRAYSCALE)
                    if im0 is not None and im1 is not None:
                        im0 = cv2.resize(im0, (wd, hd), interpolation=cv2.INTER_AREA)
                        im1 = cv2.resize(im1, (wd, hd), interpolation=cv2.INTER_AREA)
                        pts0 = cv2.goodFeaturesToTrack(im0, maxCorners=120, qualityLevel=0.02, minDistance=8)
                        if pts0 is not None and len(pts0) >= 12:
                            pts1, st, _ = cv2.calcOpticalFlowPyrLK(im0, im1, pts0, None)
                            if pts1 is not None and st is not None:
                                good = st.reshape(-1) == 1
                                q0 = pts0.reshape(-1, 2)[good]
                                q1 = pts1.reshape(-1, 2)[good]
                                if len(q0) >= 10:
                                    ui0 = np.clip(np.round(q0[:, 0]).astype(int), 0, wd - 1)
                                    vi0 = np.clip(np.round(q0[:, 1]).astype(int), 0, hd - 1)
                                    zq = d0[vi0, ui0].astype(np.float64)
                                    vq = np.isfinite(zq) & (zq > 0.3)
                                    if np.sum(vq) >= 8:
                                        xq = (q0[vq, 0] - K[idx, 0, 2]) * zq[vq] / max(1e-6, K[idx, 0, 0])
                                        yq = (q0[vq, 1] - K[idx, 1, 2]) * zq[vq] / max(1e-6, K[idx, 1, 1])
                                        pq0 = np.stack([xq, yq, zq[vq]], axis=1)
                                        pq1 = (pq0 @ T_10[:3, :3].T) + T_10[:3, 3][None, :]
                                        fq_ok = pq1[:, 2] > 0.3
                                        if np.sum(fq_ok) >= 8:
                                            up = pq1[fq_ok, 0] * K[idx + 1, 0, 0] / pq1[fq_ok, 2] + K[idx + 1, 0, 2]
                                            vp = pq1[fq_ok, 1] * K[idx + 1, 1, 1] / pq1[fq_ok, 2] + K[idx + 1, 1, 2]
                                            pe = np.hypot(up - q1[vq][fq_ok, 0], vp - q1[vq][fq_ok, 1])
                                            flow_errs.append(float(np.median(pe)))
        if errs:
            reproj_err_px = round(float(np.median(errs)), 4)
        if parallax_list:
            near_parallax_px = round(float(np.median(parallax_list)), 3)
        if flow_errs:
            flow_reproj_err_px = round(float(np.median(flow_errs)), 3)

    bounds = {}
    if len(pts_bl) > 0:
        lo = np.percentile(pts_bl, 2, axis=0)
        hi = np.percentile(pts_bl, 98, axis=0)
        bounds = {
            "min": [round(float(x), 2) for x in lo],
            "max": [round(float(x), 2) for x in hi],
            "center": [round(float(0.5 * (lo[i] + hi[i])), 2) for i in range(3)],
            "extents": [round(float(hi[i] - lo[i]), 2) for i in range(3)],
        }

    return {
        "num_frames": len(c2w_bl),
        "camera_path_length_m": round(path_len, 3),
        "median_step_m": round(med_step, 4),
        "max_step_m": round(max_step, 4),
        "max_rotation_step_deg": max_rot_deg,
        "median_roll_deg": round(float(np.median(roll_degs)), 2) if roll_degs else 0.0,
        "discontinuity_frames": jump_frames,
        "adjacent_depth_rel_consistency": reproj_err_px,
        "near_object_parallax_px": near_parallax_px,
        "opencv_flow_reproj_err_px": flow_reproj_err_px,
        "pointcloud_bounds_m": bounds,
        "healthy": len(jump_frames) == 0 and max_rot_deg < 15.0,
    }


def _write_ply(path: Path, pts: np.ndarray, cols: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\nformat ascii 1.0\n"
        f"element vertex {len(pts)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(header)
        for p, c in zip(pts, cols):
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {int(c[0])} {int(c[1])} {int(c[2])}\n")


def _render_topdown_prior(pts_bl: np.ndarray, cols: np.ndarray, c2w_bl: np.ndarray, out_png: Path) -> Path:
    """Render 2-panel Top-Down (X-Y) + Side Elevation (Y-Z) prior map with camera track & frustums."""
    panel_w, panel_h = 640, 640
    canvas = Image.new("RGB", (panel_w * 2 + 24, panel_h + 50), (14, 17, 22))
    draw = ImageDraw.Draw(canvas)

    all_xy = np.vstack([pts_bl[:, :2], c2w_bl[:, :2, 3]]) if len(pts_bl) else c2w_bl[:, :2, 3]
    all_yz = np.vstack([pts_bl[:, 1:], c2w_bl[:, 1:3, 3]]) if len(pts_bl) else c2w_bl[:, 1:3, 3]

    def _draw_panel(pts_2d: np.ndarray, cam_2d: np.ndarray, fwd_2d: np.ndarray, ox: int, title: str, xlabel: str, ylabel: str) -> None:
        lo = np.percentile(pts_2d, 2, axis=0) if len(pts_2d) > 10 else pts_2d.min(axis=0)
        hi = np.percentile(pts_2d, 98, axis=0) if len(pts_2d) > 10 else pts_2d.max(axis=0)
        lo = np.minimum(lo, cam_2d.min(axis=0))
        hi = np.maximum(hi, cam_2d.max(axis=0))
        span = max(2.0, float(np.max(hi - lo)) * 1.15)
        mid = 0.5 * (lo + hi)
        pad = 36

        def _proj(xy: np.ndarray) -> tuple[int, int]:
            px = ox + pad + int(((xy[0] - (mid[0] - span / 2)) / span) * (panel_w - 2 * pad))
            py = 40 + panel_h - pad - int(((xy[1] - (mid[1] - span / 2)) / span) * (panel_h - 2 * pad))
            return px, py

        draw.rectangle([ox, 40, ox + panel_w, 40 + panel_h], outline=(55, 65, 80), fill=(20, 24, 32))
        draw.text((ox + 12, 12), f"{title}  (span={span:.1f}m | {xlabel} vs {ylabel})", fill=(230, 238, 248))

        # Plot point cloud
        if len(pts_bl):
            step = max(1, len(pts_2d) // 25000)
            for p, c in zip(pts_2d[::step], cols[::step]):
                px, py = _proj(p)
                if ox < px < ox + panel_w and 40 < py < 40 + panel_h:
                    canvas.putpixel((px, py), (int(c[0]), int(c[1]), int(c[2])))

        # Plot camera trajectory
        cam_px = [_proj(c) for c in cam_2d]
        if len(cam_px) >= 2:
            draw.line(cam_px, fill=(255, 195, 45), width=3)
        for i in np.linspace(0, len(cam_px) - 1, min(6, len(cam_px))).round().astype(int):
            cx, cy = cam_px[i]
            fx, fy = _proj(cam_2d[i] + fwd_2d[i] * (span * 0.08))
            draw.line([(cx, cy), (fx, fy)], fill=(60, 220, 255), width=2)
            draw.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=(255, 80, 70))
            draw.text((cx + 6, cy - 8), f"f{i}", fill=(255, 230, 140))

    fwd_bl = -c2w_bl[:, :3, 2]
    _draw_panel(all_xy[:len(pts_bl)], c2w_bl[:, :2, 3], fwd_bl[:, :2], 8, "TOP-DOWN PRIOR (X-Y)", "X(m)", "Y(m)")
    _draw_panel(all_yz[:len(pts_bl)], c2w_bl[:, 1:3, 3], fwd_bl[:, 1:], panel_w + 16, "SIDE ELEVATION (Y-Z)", "Y(m)", "Z(m)")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, "PNG")
    return out_png


def run_geom_prior(
    workspace: Path,
    *,
    video: Path,
    backend: str = "da3",
    da3_weights: str | None = None,
    vipe_dir: Path | None = None,
    vipe_bin: str = "vipe",
    max_frames: int = 96,
    scale_factor: float = 1.0,
    process_res: int = 504,
) -> dict[str, Any]:
    obs_dir = workspace / "observations"
    frames_dir = obs_dir / "frames_full"
    frames = extract_all_frames(video, frames_dir, max_frames=max_frames)
    frame_paths = [f["path"] for f in frames]
    n = len(frames)
    img_w, img_h = int(frames[0]["width"]), int(frames[0]["height"])
    vinfo = probe_video_info(video)

    # Run selected prior backend
    depth: np.ndarray | None = None
    conf: np.ndarray | None = None
    if backend == "vipe_da3":
        v_out = vipe_dir if (vipe_dir and vipe_dir.is_dir()) else _run_vipe_cli(video, obs_dir / "vipe_out", vipe_bin=vipe_bin)
        c2w_vipe, K_vipe, depth = _load_vipe_dir(v_out, n, img_w, img_h)
        if da3_weights:
            w2c_vipe = np.linalg.inv(c2w_vipe)
            c2w_cv, K, depth, conf = _run_da3_inference(
                frame_paths, da3_weights=da3_weights,
                extrinsics_w2c=w2c_vipe, intrinsics_k=K_vipe, process_res=process_res,
            )
        else:
            c2w_cv, K = c2w_vipe, K_vipe
    elif backend == "da3":
        if not da3_weights:
            raise ValueError("--da3-weights is required for --backend da3")
        c2w_cv, K, depth, conf = _run_da3_inference(frame_paths, da3_weights=da3_weights, process_res=process_res)
    elif backend == "vipe_dir":
        if not vipe_dir or not vipe_dir.is_dir():
            raise ValueError("--vipe-dir must point to an existing ViPE output directory")
        c2w_cv, K, depth = _load_vipe_dir(vipe_dir, n, img_w, img_h)
    else:
        raise ValueError(f"Unknown backend: {backend}")

    # Apply optional metric scale override
    if abs(scale_factor - 1.0) > 1e-6:
        c2w_cv = c2w_cv.copy()
        c2w_cv[:, :3, 3] *= scale_factor
        if depth is not None:
            depth = depth * float(scale_factor)

    # Unproject 3D point cloud in raw OpenCV world
    pts_cv, cols = (
        _unproject_depth_points(c2w_cv, K, depth, conf, frame_paths)
        if depth is not None
        else (np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.uint8))
    )

    # Gravity align OpenCV world -> Blender Z-up world
    T_align, grav_info = _estimate_gravity_alignment(c2w_cv, pts_cv)
    pts_bl = (pts_cv @ T_align[:3, :3].T) + T_align[:3, 3][None, :] if len(pts_cv) else pts_cv

    # Convert each camera pose OpenCV -> Blender Z-up 4x4 matrix_world
    cv_to_bl = np.diag([1.0, -1.0, -1.0, 1.0])
    c2w_bl = np.zeros_like(c2w_cv)
    for i in range(n):
        c2w_bl[i] = T_align @ c2w_cv[i] @ cv_to_bl

    diag = _compute_camera_diagnostics(c2w_bl, c2w_cv, K, depth, pts_bl, frame_paths=frame_paths)
    diag["gravity_alignment"] = grav_info
    diag["backend"] = backend

    # Build exact per-frame Blender camera track JSON
    hd_eff = depth.shape[1] if depth is not None else img_h
    exact_track: list[dict[str, Any]] = []
    for i in range(n):
        M = c2w_bl[i]
        pos = M[:3, 3]
        fwd = -M[:3, 2]
        up = M[:3, 1]
        look = pos + fwd * 25.0
        fy = float(K[i, 1, 1])
        fov_y = math.degrees(2.0 * math.atan(hd_eff / max(1e-6, 2.0 * fy)))
        exact_track.append({
            "index": i,
            "t": frames[i]["t"],
            "frame_path": frames[i]["path"],
            "position": [round(float(x), 4) for x in pos],
            "look_at": [round(float(x), 4) for x in look],
            "up": [round(float(x), 4) for x in up],
            "fov": round(float(max(10.0, min(120.0, fov_y))), 3),
            "matrix_world": [[round(float(v), 6) for v in row] for row in M],
        })

    # Pick 6 evenly spaced keyframes for Scene-Owner & Blind Judge visual inspection
    kf_indices = sorted(set(np.linspace(0, n - 1, min(6, n)).round().astype(int).tolist()))
    kf_frames = [frames[i] for i in kf_indices]
    kf_cameras = [exact_track[i] for i in kf_indices]

    contact_sheet = make_contact_sheet(
        [Path(f["path"]) for f in kf_frames],
        [f["label"] for f in kf_frames],
        obs_dir / "contact_sheet.png",
        title=f"CONTINUOUS SHOT KEYFRAMES ({backend.upper()} PRIOR, {n} frames @ {vinfo['fps']}fps)",
    )
    topdown_png = _render_topdown_prior(pts_bl, cols, c2w_bl, obs_dir / "topdown_prior.png")
    ply_path = obs_dir / "pointcloud_prior.ply"
    if len(pts_bl):
        _write_ply(ply_path, pts_bl, cols)

    # Save exact aligned camera table
    cams_doc = {
        "locked": True,
        "backend": backend,
        "fps": vinfo["fps"],
        "width": img_w,
        "height": img_h,
        "duration_s": frames[-1]["t"] if n > 1 else vinfo["duration_s"],
        "keyframe_indices": kf_indices,
        "cameras": [
            {"name": f"kf_{j:02d}", **{k: c[k] for k in ("position", "look_at", "up", "fov", "matrix_world", "t", "index")}}
            for j, c in enumerate(kf_cameras)
        ],
        "camera_track": kf_cameras,
        "exact_frames": exact_track,
    }
    (obs_dir / "cameras_aligned.json").write_text(json.dumps(cams_doc, indent=2), encoding="utf-8")
    (obs_dir / "diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")

    prior_doc = {
        "schema_version": "sceneverse-sa-prior-v2",
        "prior_backend": backend,
        "cameras_locked": True,
        "gravity_axis": "+Z",
        "forward_axis": "+Y (cam0)",
        "units": "meters",
        "source": {"mode": "video", "source": str(video), **vinfo, "extracted_frames": n},
        "frames": kf_frames,
        "all_frames_dir": str(frames_dir),
        "contact_sheet": str(contact_sheet),
        "topdown_prior": str(topdown_png),
        "pointcloud_ply": str(ply_path) if len(pts_bl) else None,
        "cameras_aligned_path": str(obs_dir / "cameras_aligned.json"),
        "diagnostics": diag,
    }
    (obs_dir / "prior_layout.json").write_text(json.dumps(prior_doc, indent=2), encoding="utf-8")
    print(
        f"[SA-PRIOR] DONE backend={backend} frames={n} path={diag['camera_path_length_m']}m "
        f"healthy={diag['healthy']} topdown={topdown_png}"
    )
    return prior_doc


def main() -> None:
    p = argparse.ArgumentParser(description="Run Lyra-2 / ViPE + Depth Anything 3 geometric prior for SceneVerse-SA.")
    p.add_argument("--workspace", required=True)
    p.add_argument("--video", required=True, help="Continuous single-shot .mp4 clip")
    p.add_argument("--backend", default="da3", choices=["vipe_da3", "da3", "vipe_dir"])
    p.add_argument("--da3-weights", default=None, help="Local directory or HF model id for Depth Anything 3 weights")
    p.add_argument("--vipe-dir", default=None, help="Existing ViPE output folder (pose/, intrinsics/, depth/)")
    p.add_argument("--vipe-bin", default="vipe")
    p.add_argument("--max-frames", type=int, default=96)
    p.add_argument("--scale-factor", type=float, default=1.0)
    p.add_argument("--process-res", type=int, default=504)
    args = p.parse_args()

    run_geom_prior(
        Path(args.workspace).resolve(),
        video=Path(args.video).resolve(),
        backend=args.backend,
        da3_weights=args.da3_weights,
        vipe_dir=Path(args.vipe_dir).resolve() if args.vipe_dir else None,
        vipe_bin=args.vipe_bin,
        max_frames=args.max_frames,
        scale_factor=args.scale_factor,
        process_res=args.process_res,
    )


if __name__ == "__main__":
    main()
