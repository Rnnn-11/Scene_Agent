"""Module 1 (Phase 1): Observation Preprocessor for SceneVerse-SA.

Accepts either:
  - A continuous single-shot video (`--video clip.mp4`) via ffmpeg frame extraction, OR
  - One or more reference keyframe images (`--references img0.png img1.png ...`).

Produces under `<workspace>/observations/`:
  - `frames/frame_0000.png ...`
  - `timestamps.json`
  - `contact_sheet.png` (labeled grid with frame index & timestamp for Scene-Owner & Blind Judge)
  - `prior_layout.json` (Phase 1 stub schema seamlessly upgraded by Phase 2 VGGT-1B + SAM 2.1)
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int = 20) -> Any:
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


def make_contact_sheet(
    image_paths: list[Path],
    labels: list[str],
    out_path: Path,
    *,
    tile_w: int = 640,
    tile_h: int = 360,
    cols: int | None = None,
    title: str = "",
) -> Path:
    """Create a crisp labeled montage PNG from a list of images."""
    n = len(image_paths)
    if n == 0:
        raise ValueError("make_contact_sheet requires at least one image")
    if cols is None:
        cols = 1 if n == 1 else (2 if n <= 4 else 3)
    rows = math.ceil(n / cols)
    pad = 12
    bar_h = 30
    header_h = 38 if title else 0

    canvas_w = cols * tile_w + (cols + 1) * pad
    canvas_h = header_h + rows * (tile_h + bar_h) + (rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(18)
    title_font = _load_font(22)

    if title:
        draw.text((pad, 8), title, fill=(235, 240, 248), font=title_font)

    for idx, (img_p, label) in enumerate(zip(image_paths, labels)):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = header_h + pad + r * (tile_h + bar_h + pad)
        with Image.open(img_p) as im:
            im = im.convert("RGB")
            im.thumbnail((tile_w, tile_h), Image.Resampling.LANCZOS)
            ox = x0 + (tile_w - im.width) // 2
            oy = y0 + (tile_h - im.height) // 2
            canvas.paste(im, (ox, oy))
        draw.rectangle([x0, y0 + tile_h, x0 + tile_w, y0 + tile_h + bar_h], fill=(32, 36, 46))
        draw.text((x0 + 10, y0 + tile_h + 5), label[:80], fill=(230, 235, 242), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, "PNG")
    return out_path


def _probe_video(video_path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,duration,nb_frames",
        "-show_entries", "format=duration",
        "-of", "json", str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(proc.stdout)
    stream = (info.get("streams") or [{}])[0]
    fmt = info.get("format") or {}
    dur = float(stream.get("duration") or fmt.get("duration") or 4.0)
    rate_s = str(stream.get("r_frame_rate") or "24/1")
    num, den = (rate_s.split("/") + ["1"])[:2]
    fps = float(num) / max(1.0, float(den))
    return {
        "width": int(stream.get("width") or 1280),
        "height": int(stream.get("height") or 720),
        "fps": round(fps, 3),
        "duration_s": round(dur, 3),
    }


def prepare_observations(
    workspace: Path,
    *,
    video: Path | None = None,
    references: list[Path] | None = None,
    num_keyframes: int = 8,
    duration_s: float = 4.0,
) -> dict[str, Any]:
    obs_dir = workspace / "observations"
    frames_dir = obs_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    frames_meta: list[dict[str, Any]] = []
    source_meta: dict[str, Any] = {}

    if video is not None:
        if not video.is_file():
            raise FileNotFoundError(f"Video not found: {video}")
        vinfo = _probe_video(video)
        source_meta = {"mode": "video", "source": str(video), **vinfo}
        dur = float(vinfo["duration_s"])
        usable_dur = max(0.05, dur - 0.25)
        times = [round((usable_dur * i) / max(1, num_keyframes - 1), 3) for i in range(num_keyframes)] if num_keyframes > 1 else [0.0]
        for idx, t in enumerate(times):
            out_png = frames_dir / f"frame_{idx:04d}.png"
            subprocess.run(
                ["ffmpeg", "-y", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1", "-q:v", "2", str(out_png)],
                capture_output=True, text=True, check=True,
            )
            with Image.open(out_png) as im:
                w, h = im.size
            frames_meta.append({
                "index": idx,
                "t": t,
                "path": str(out_png),
                "width": w,
                "height": h,
                "label": f"ref_{idx:02d} (t={t:.2f}s)",
            })
    elif references:
        valid_refs = [p.resolve() for p in references if p.is_file()]
        if not valid_refs:
            raise FileNotFoundError("No valid reference images provided")
        n = len(valid_refs)
        source_meta = {"mode": "references", "sources": [str(p) for p in valid_refs], "duration_s": duration_s, "fps": 24.0}
        for idx, src in enumerate(valid_refs):
            t = round((duration_s * idx) / max(1, n - 1), 3) if n > 1 else 0.0
            out_png = frames_dir / f"frame_{idx:04d}.png"
            with Image.open(src) as im:
                im = im.convert("RGB")
                w, h = im.size
                im.save(out_png, "PNG")
            frames_meta.append({
                "index": idx,
                "t": t,
                "path": str(out_png),
                "width": w,
                "height": h,
                "label": f"ref_{idx:02d} (t={t:.2f}s) - {src.name}",
            })
    else:
        # Pure text-only mode (e.g. BlenderWorld text-only benchmark tasks)
        source_meta = {"mode": "text_only", "sources": [], "duration_s": duration_s, "fps": 24.0}
        obs_dir.mkdir(parents=True, exist_ok=True)
        prior_doc = {
            "schema_version": "sceneverse-sa-prior-v1",
            "prior_backend": "text_only_phase1",
            "gravity_axis": "+Z",
            "forward_axis": "-Y",
            "units": "meters",
            "source": source_meta,
            "frames": [],
            "contact_sheet": None,
            "cameras_aligned": None,
            "instances_3d": [],
            "notes": "Text-only mode: Scene-Owner designs the complete 3D layout, cameras, and briefs directly from the user prompt.",
        }
        (obs_dir / "prior_layout.json").write_text(json.dumps(prior_doc, indent=2), encoding="utf-8")
        return prior_doc

    contact_sheet = make_contact_sheet(
        [Path(f["path"]) for f in frames_meta],
        [f["label"] for f in frames_meta],
        obs_dir / "contact_sheet.png",
        title="OBSERVATION REFERENCE KEYFRAMES",
    )

    timestamps_doc = {
        "source": source_meta,
        "frames": frames_meta,
        "contact_sheet": str(contact_sheet),
    }
    (obs_dir / "timestamps.json").write_text(json.dumps(timestamps_doc, indent=2), encoding="utf-8")

    # Phase 1 prior schema (seamlessly populated with VGGT-1B + SAM 2.1 geometry in Phase 2)
    prior_doc = {
        "schema_version": "sceneverse-sa-prior-v1",
        "prior_backend": "reference_keyframes_phase1",
        "gravity_axis": "+Z",
        "forward_axis": "-Y",
        "units": "meters",
        "source": source_meta,
        "frames": frames_meta,
        "contact_sheet": str(contact_sheet),
        "cameras_aligned": None,
        "instances_3d": [],
        "notes": (
            "Phase 1 keyframe observation bundle. Scene-Owner establishes gravity-aligned metric world "
            "coordinates using 2 independent physical size references and emits cameras_aligned.json."
        ),
    }
    (obs_dir / "prior_layout.json").write_text(json.dumps(prior_doc, indent=2), encoding="utf-8")
    return prior_doc


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare SceneVerse-SA observations from video or reference frames.")
    p.add_argument("--workspace", required=True)
    p.add_argument("--video", default=None)
    p.add_argument("--references", nargs="*", default=[])
    p.add_argument("--num-keyframes", type=int, default=8)
    p.add_argument("--duration", type=float, default=4.0)
    args = p.parse_args()

    res = prepare_observations(
        Path(args.workspace).resolve(),
        video=Path(args.video).resolve() if args.video else None,
        references=[Path(r).resolve() for r in args.references],
        num_keyframes=args.num_keyframes,
        duration_s=args.duration,
    )
    print(f"[SA-PREP] mode={res['source']['mode']} frames={len(res['frames'])} sheet={res['contact_sheet']}")


if __name__ == "__main__":
    main()
