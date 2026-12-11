"""Phase 2 Module A: Continuous Single-Shot Detector & Slicer for SceneVerse-SA.

Follows SceneAnything (arXiv:2611.25340 Sec. 3.2):
  "The harness extracts timestamped frames and detects shot boundaries;
   each run reconstructs one continuous shot."

Detects hard cuts in edited movie clips (via ffmpeg scene-score + histogram fallback),
writes `shots.json` + labeled `shots_overview.png`, and slices a chosen continuous shot
into a clean native-FPS `shot_NN.mp4` + full frame sequence for ViPE / DA3 camera inversion.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import Any

from scene_anything.sa_video_prep import make_contact_sheet


def probe_video_info(video_path: Path) -> dict[str, Any]:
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
    dur = float(stream.get("duration") or fmt.get("duration") or 0.0)
    rate_s = str(stream.get("r_frame_rate") or "24/1")
    num, den = (rate_s.split("/") + ["1"])[:2]
    fps = float(num) / max(1.0, float(den))
    return {
        "width": int(stream.get("width") or 1280),
        "height": int(stream.get("height") or 720),
        "fps": round(fps, 3),
        "duration_s": round(dur, 3),
        "nb_frames": int(stream.get("nb_frames") or round(dur * fps)),
    }


def detect_shots(
    video_path: Path,
    *,
    threshold: float = 0.25,
    min_shot_s: float = 1.0,
) -> dict[str, Any]:
    """Detect shot boundaries using ffmpeg's scene-change detector."""
    vinfo = probe_video_info(video_path)
    dur = float(vinfo["duration_s"])
    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-vf", f"select='gt(scene,{threshold})',showinfo",
        "-f", "null", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    raw_cuts: list[float] = []
    for line in proc.stderr.splitlines():
        m = re.search(r"pts_time:([0-9.]+)", line)
        if m:
            t = float(m.group(1))
            if 0.2 < t < dur - 0.2:
                raw_cuts.append(t)

    # Deduplicate cuts closer than min_shot_s
    cuts: list[float] = [0.0]
    for t in sorted(raw_cuts):
        if t - cuts[-1] >= min_shot_s:
            cuts.append(round(t, 3))
    if dur - cuts[-1] < 0.35 and len(cuts) > 1:
        cuts[-1] = round(dur, 3)
    else:
        cuts.append(round(dur, 3))

    shots: list[dict[str, Any]] = []
    for idx in range(len(cuts) - 1):
        s0, s1 = cuts[idx], cuts[idx + 1]
        shots.append({
            "shot_id": idx,
            "start_s": round(s0, 3),
            "end_s": round(s1, 3),
            "duration_s": round(s1 - s0, 3),
            "mid_s": round(0.5 * (s0 + s1), 3),
        })
    return {"video": str(video_path), "info": vinfo, "threshold": threshold, "shots": shots}


def render_shots_overview(video_path: Path, shots_doc: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir = out_dir / "shot_thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    labels: list[str] = []
    dur = float(shots_doc["info"]["duration_s"])
    # If the clip is a long continuous single-take oner (>15s, 1 shot), sample a 12-frame
    # timeline storyboard so the user can visually pick any --start-s / --end-s window.
    if len(shots_doc["shots"]) == 1 and dur > 15.0:
        n_samples = 12
        for idx in range(n_samples):
            t_s = 0.5 + (max(0.5, dur - 1.0)) * (idx / max(1, n_samples - 1))
            t_s = max(0.0, min(dur - 0.15, t_s))
            png = thumbs_dir / f"oner_t{idx:02d}.png"
            subprocess.run(
                ["ffmpeg", "-y", "-ss", f"{t_s:.3f}", "-i", str(video_path), "-frames:v", "1", "-q:v", "2", str(png)],
                capture_output=True, text=True, check=True,
            )
            paths.append(png)
            labels.append(f"t = {t_s:6.2f}s / {dur:.1f}s (continuous oner)")
        return make_contact_sheet(
            paths, labels, out_dir / "shots_overview.png",
            tile_w=480, tile_h=270, cols=3,
            title=f"SINGLE CONTINUOUS ONER ({dur:.1f}s @ {shots_doc['info']['fps']}fps) — PICK --start-s / --end-s",
        )

    for sh in shots_doc["shots"]:
        sid = sh["shot_id"]
        t_mid = max(0.0, min(dur - 0.15, float(sh["mid_s"])))
        png = thumbs_dir / f"shot_{sid:02d}.png"
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{t_mid:.3f}", "-i", str(video_path), "-frames:v", "1", "-q:v", "2", str(png)],
            capture_output=True, text=True, check=True,
        )
        paths.append(png)
        labels.append(f"shot_{sid:02d}: {sh['start_s']:.2f}s-{sh['end_s']:.2f}s ({sh['duration_s']:.2f}s)")
    sheet = make_contact_sheet(
        paths, labels, out_dir / "shots_overview.png",
        tile_w=480, tile_h=270, cols=3, title=f"DETECTED CONTINUOUS SHOTS ({len(paths)} shots)",
    )
    return sheet


def extract_continuous_shot(
    video_path: Path,
    out_mp4: Path,
    *,
    start_s: float,
    end_s: float,
    fps: float | None = None,
) -> dict[str, Any]:
    """Slice a continuous single shot cleanly with frame-accurate re-encode (no keyframe drift)."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    dur = max(0.2, float(end_s) - float(start_s))
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start_s:.3f}",
        "-i", str(video_path),
        "-t", f"{dur:.3f}",
        "-an",
        "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
    ]
    if fps is not None:
        cmd += ["-r", f"{fps:g}"]
    cmd.append(str(out_mp4))
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = probe_video_info(out_mp4)
    return {"out_mp4": str(out_mp4), "start_s": start_s, "end_s": end_s, **info}


def main() -> None:
    p = argparse.ArgumentParser(description="Detect continuous shots and slice a single shot for SceneVerse-SA.")
    p.add_argument("--video", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--threshold", type=float, default=0.25)
    p.add_argument("--min-shot-s", type=float, default=1.0)
    p.add_argument("--select-shot", type=int, default=None, help="Extract this shot_id to shot_NN.mp4")
    p.add_argument("--start-s", type=float, default=None, help="Manual start timestamp (overrides --select-shot)")
    p.add_argument("--end-s", type=float, default=None, help="Manual end timestamp")
    p.add_argument("--fps", type=float, default=None, help="Optional target FPS (default: keep native)")
    args = p.parse_args()

    vid = Path(args.video).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    doc = detect_shots(vid, threshold=args.threshold, min_shot_s=args.min_shot_s)
    sheet = render_shots_overview(vid, doc, out_dir)
    doc["overview_sheet"] = str(sheet)
    (out_dir / "shots.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"[SA-SHOTS] detected {len(doc['shots'])} continuous shots -> {out_dir / 'shots.json'}")
    for sh in doc["shots"]:
        print(f"  shot_{sh['shot_id']:02d}: {sh['start_s']:6.2f}s -> {sh['end_s']:6.2f}s  ({sh['duration_s']:.2f}s)")

    if args.start_s is not None and args.end_s is not None:
        res = extract_continuous_shot(
            vid, out_dir / f"shot_custom_{args.start_s:.1f}_{args.end_s:.1f}.mp4",
            start_s=args.start_s, end_s=args.end_s, fps=args.fps,
        )
        print(f"[SA-SHOTS] sliced custom shot -> {res['out_mp4']} ({res['nb_frames']} frames @ {res['fps']}fps)")
    elif args.select_shot is not None:
        matches = [s for s in doc["shots"] if s["shot_id"] == args.select_shot]
        if not matches:
            raise SystemExit(f"shot_id {args.select_shot} not found")
        sh = matches[0]
        res = extract_continuous_shot(
            vid, out_dir / f"shot_{sh['shot_id']:02d}.mp4",
            start_s=sh["start_s"], end_s=sh["end_s"], fps=args.fps,
        )
        print(f"[SA-SHOTS] sliced shot_{sh['shot_id']:02d} -> {res['out_mp4']} ({res['nb_frames']} frames @ {res['fps']}fps)")


if __name__ == "__main__":
    main()
