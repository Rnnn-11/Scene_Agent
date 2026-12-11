"""Phase 2 Module C: Quantitative Alignment Metrics, Overlay Diff Diagnostics & Side-by-Side MP4 Builder.

Compares rendered Blender frames at exact camera poses against original movie frames:
  - Pure NumPy structural metrics (always available, zero extra deps):
      * SSIM (global + local patch mean)
      * Soft Edge-Alignment IoU (dilated Sobel edges: directly measures silhouette & camera framing alignment!)
      * Luminance & RGB mean/std delta (catches dark sky / wrong sun contrast immediately)
  - Optional LPIPS (auto-enabled when `lpips` + `torch` are installed in the GPU vision venv).
  - Generates `alignment_diag.png`: [ORIGINAL] | [3D RENDER] | [OVERLAY + EDGE DIFF (Red=Ref, Cyan=Render)]
    so Scene-Owner can perform surgical multi-round re-checks (r01 -> r02 -> r03).
  - Generates `side_by_side_compare.mp4` (`LEFT: Real Movie | RIGHT: 3D Reconstruction`) at native FPS.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def _load_font(size: int = 16) -> Any:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _sobel_edges(gray: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy Sobel edge magnitude normalized to [0, 1]."""
    p = np.pad(gray, 1, mode="edge")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    )
    mag = np.hypot(gx, gy)
    hi = float(np.percentile(mag, 98))
    return np.clip(mag / max(1e-5, hi), 0.0, 1.0)


def _dilate_binary(mask: np.ndarray, radius: int = 3) -> np.ndarray:
    im = Image.fromarray((mask.astype(np.uint8) * 255))
    dil = im.filter(ImageFilter.MaxFilter(2 * radius + 1))
    return np.asarray(dil) > 127


def _ssim_simple(a: np.ndarray, b: np.ndarray) -> float:
    """Fast block-averaged SSIM in [0, 1] on luminance arrays in [0, 1]."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    h, w = a.shape
    bh, bw = max(1, h // 12), max(1, w // 16)
    vals = []
    for y in range(0, h - bh + 1, bh):
        for x in range(0, w - bw + 1, bw):
            pa = a[y : y + bh, x : x + bw]
            pb = b[y : y + bh, x : x + bw]
            ma, mb = float(pa.mean()), float(pb.mean())
            va, vb = float(pa.var()), float(pb.var())
            cov = float(((pa - ma) * (pb - mb)).mean())
            num = (2 * ma * mb + c1) * (2 * cov + c2)
            den = (ma * ma + mb * mb + c1) * (va + vb + c2)
            vals.append(num / max(1e-8, den))
    return float(np.mean(vals)) if vals else 0.0


def _try_lpips(pairs_rgb: list[tuple[np.ndarray, np.ndarray]]) -> list[float | None]:
    try:
        import lpips
        import torch

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        fn = lpips.LPIPS(net="alex").to(dev).eval()
        out: list[float | None] = []
        with torch.no_grad():
            for a, b in pairs_rgb:
                ta = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).float().to(dev) * 2.0 - 1.0
                tb = torch.from_numpy(b).permute(2, 0, 1).unsqueeze(0).float().to(dev) * 2.0 - 1.0
                out.append(round(float(fn(ta, tb).item()), 4))
        return out
    except Exception:
        return [None] * len(pairs_rgb)


def evaluate_alignment(
    pairs: list[dict[str, Any]],
    out_dir: Path,
    *,
    tile_w: int = 480,
    tile_h: int = 270,
) -> dict[str, Any]:
    """Compute quantitative metrics & visual overlay/edge-diff diagnostic sheet.

    Each item in `pairs`: {"name": "orig_00", "ref": Path, "render": Path}
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_pairs_rgb: list[tuple[np.ndarray, np.ndarray]] = []
    per_frame: list[dict[str, Any]] = []
    rows_imgs: list[tuple[Image.Image, Image.Image, Image.Image, str]] = []

    for item in pairs:
        name = str(item["name"])
        ref_p, ren_p = Path(item["ref"]), Path(item["render"])
        if not (ref_p.is_file() and ren_p.is_file()):
            continue
        with Image.open(ref_p) as ir, Image.open(ren_p) as inr:
            im_ref = ir.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            im_ren = inr.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)

        a = np.asarray(im_ref, dtype=np.float32) / 255.0
        b = np.asarray(im_ren, dtype=np.float32) / 255.0
        eval_pairs_rgb.append((a, b))

        la = 0.2126 * a[:, :, 0] + 0.7152 * a[:, :, 1] + 0.0722 * a[:, :, 2]
        lb = 0.2126 * b[:, :, 0] + 0.7152 * b[:, :, 1] + 0.0722 * b[:, :, 2]

        ea = _sobel_edges(la) > 0.25
        eb = _sobel_edges(lb) > 0.25
        ea_d = _dilate_binary(ea, radius=3)
        eb_d = _dilate_binary(eb, radius=3)
        inter = int(np.sum((ea & eb_d) | (eb & ea_d)))
        union = int(np.sum(ea | eb))
        edge_iou = round(inter / max(1, union), 4)
        ssim = round(_ssim_simple(la, lb), 4)
        luma_diff = round(float(lb.mean() - la.mean()), 4)
        rgb_mae = round(float(np.abs(a - b).mean()), 4)

        # Build diagnostic overlay: 50/50 blend + Red (Ref-only edges) + Cyan (Render-only edges) + Green (matched)
        blend = (0.45 * a + 0.45 * b)
        diff_vis = blend.copy()
        matched = ea & eb_d
        ref_only = ea & (~eb_d)
        ren_only = eb & (~ea_d)
        diff_vis[ref_only] = [1.0, 0.2, 0.15]   # Red: missing/shifted reference structure
        diff_vis[ren_only] = [0.1, 0.85, 1.0]   # Cyan: misplaced render structure
        diff_vis[matched] = [0.2, 1.0, 0.35]    # Green: aligned silhouette edge
        im_ov = Image.fromarray(np.clip(diff_vis * 255.0, 0, 255).astype(np.uint8))

        per_frame.append({
            "name": name,
            "edge_iou": edge_iou,
            "ssim": ssim,
            "rgb_mae": rgb_mae,
            "luma_delta": luma_diff,
        })
        rows_imgs.append((im_ref, im_ren, im_ov, name))

    lpips_vals = _try_lpips(eval_pairs_rgb)
    for pf, lv in zip(per_frame, lpips_vals):
        pf["lpips"] = lv

    # Compose multi-row alignment_diag.png
    diag_png = out_dir / "alignment_diag.png"
    if rows_imgs:
        pad = 10
        bar_h = 26
        header_h = 34
        canvas_w = 3 * tile_w + 4 * pad
        canvas_h = header_h + len(rows_imgs) * (tile_h + bar_h + pad) + pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), (14, 17, 22))
        draw = ImageDraw.Draw(canvas)
        font = _load_font(15)
        draw.text(
            (pad, 8),
            "ALIGNMENT DIAGNOSTIC  |  LEFT: ORIGINAL MOVIE  |  MID: 3D RENDER (EXACT POSE)  |  RIGHT: OVERLAY (Green=Aligned, Red=Ref-Only, Cyan=Render-Only)",
            fill=(235, 240, 248), font=font,
        )
        for idx, ((im_ref, im_ren, im_ov, nm), pf) in enumerate(zip(rows_imgs, per_frame)):
            y0 = header_h + idx * (tile_h + bar_h + pad)
            for col, im in enumerate((im_ref, im_ren, im_ov)):
                x0 = pad + col * (tile_w + pad)
                canvas.paste(im, (x0, y0))
            draw.rectangle([pad, y0 + tile_h, canvas_w - pad, y0 + tile_h + bar_h], fill=(28, 32, 42))
            lp_s = f" | LPIPS={pf['lpips']:.3f}" if pf.get("lpips") is not None else ""
            stat = (
                f"{nm}: EdgeIoU={pf['edge_iou']:.3f} | SSIM={pf['ssim']:.3f} | "
                f"RGB_MAE={pf['rgb_mae']:.3f} | LumaDelta={pf['luma_delta']:+.3f}{lp_s}"
            )
            draw.text((pad + 8, y0 + tile_h + 5), stat, fill=(230, 238, 246), font=font)
        canvas.save(diag_png, "PNG")

    valid_lp = [x["lpips"] for x in per_frame if x.get("lpips") is not None]
    summary = {
        "num_frames": len(per_frame),
        "mean_edge_iou": round(float(np.mean([x["edge_iou"] for x in per_frame])), 4) if per_frame else 0.0,
        "mean_ssim": round(float(np.mean([x["ssim"] for x in per_frame])), 4) if per_frame else 0.0,
        "mean_rgb_mae": round(float(np.mean([x["rgb_mae"] for x in per_frame])), 4) if per_frame else 1.0,
        "mean_luma_delta": round(float(np.mean([x["luma_delta"] for x in per_frame])), 4) if per_frame else 0.0,
        "mean_lpips": round(float(np.mean(valid_lp)), 4) if valid_lp else None,
        "alignment_diag_png": str(diag_png) if rows_imgs else None,
        "per_frame": per_frame,
    }
    (out_dir / "alignment_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_side_by_side_mp4(
    ref_frame_paths: list[Path],
    ren_frame_paths: list[Path],
    out_mp4: Path,
    *,
    fps: float = 24.0,
    tile_w: int = 640,
    tile_h: int = 360,
) -> Path:
    """Stitch synchronized LEFT=Original Movie | RIGHT=3D Reconstruction comparison video."""
    n = min(len(ref_frame_paths), len(ren_frame_paths))
    if n == 0:
        raise ValueError("No frames to stitch for side_by_side_compare.mp4")
    tmp_dir = out_mp4.parent / "_sbs_frames"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    font = _load_font(18)

    for i in range(n):
        with Image.open(ref_frame_paths[i]) as ir, Image.open(ren_frame_paths[i]) as inr:
            a = ir.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            b = inr.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (tile_w * 2 + 4, tile_h + 30), (14, 16, 22))
        canvas.paste(a, (0, 30))
        canvas.paste(b, (tile_w + 4, 30))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 5), f"ORIGINAL MOVIE (f{i:03d})", fill=(235, 240, 248), font=font)
        draw.text((tile_w + 16, 5), f"3D PROCEDURAL RECONSTRUCTION (f{i:03d})", fill=(120, 230, 255), font=font)
        canvas.save(tmp_dir / f"sbs_{i:04d}.png", "PNG")

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-framerate", f"{fps:g}",
            "-i", str(tmp_dir / "sbs_%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            str(out_mp4),
        ],
        capture_output=True, text=True, check=True,
    )
    return out_mp4
