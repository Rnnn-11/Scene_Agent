"""Common, source-blind timing evidence for independently submitted canal scenes."""

import re
import subprocess
from pathlib import Path

from .workspace import read, write


def canal_timing(workspace, out, cfg):
    out.mkdir(parents=True, exist_ok=True)
    report = out / "trajectory.json"
    probe = out / "probe.json"
    write(probe, {"duration_s": 1.5, "fps": 60, "discover_canal": True})
    if not report.exists():
        runtime = Path(cfg["verse"]) / "harness/runtime_js"
        with (out / "capture.log").open("w") as log:
            process = subprocess.run(
                ["node", "runtime/capture/trajectory.mjs", workspace.resolve(), runtime.resolve(), out, probe],
                stdout=log, stderr=subprocess.STDOUT, timeout=240, check=False,
            )
        if process.returncode or not report.is_file():
            write(report, {"status": "unverified", "reason": "The timing capture did not complete.",
                           "frames": [], "exit": process.returncode})
    trace = read(report)
    # Sample object bounds at 0, 0.5, 1.0 and 1.5 seconds for the judge. Keep full
    # sampled object poses and intersections in the archived trace.
    poses = trace.get("object_tracks", [])
    indices = (0, len(poses) // 3, 2 * len(poses) // 3, len(poses) - 1)
    compact = {k: v for k, v in trace.items() if k not in {"object_tracks", "trajectory", "frames"}}
    compact["sampled_object_poses"] = [poses[i] for i in indices] if poses else []
    compact["camera_intersections"] = [
        r for r in trace.get("trajectory", []) if r["swept_intersection"] or r["proximity"]
    ][:12]
    frames = [out / name for name in trace.get("frames", []) if re.fullmatch(r"route-\d+\.png", name)]
    compact["timing_frame_count"] = len(frames)
    return {"report": compact, "frames": frames}
