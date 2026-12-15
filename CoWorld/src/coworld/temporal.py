"""Common, source-blind timing evidence for general animated scenes (plus legacy canal-v2)."""

import math
import re
import subprocess
from pathlib import Path

from .workspace import Failure, describe, filehash, read, write


def scene_timing(workspace, out, cfg, *, duration_s=1.5, fps=60):
    """Scene-agnostic timing evidence: discovers moving objects by measured displacement and update hooks."""
    out.mkdir(parents=True, exist_ok=True)
    report = out / "trajectory.json"
    probe = out / "probe.json"
    params = {"duration_s": float(duration_s), "fps": int(fps), "discover_motion": True}
    if (probe.exists() and read(probe) != params) or (report.exists() and not probe.exists()):
        raise Failure("stale_revision", "Use a new timing folder for changed inputs")
    write(probe, params)
    if not report.exists():
        runtime = Path(cfg["verse"]) / "harness/runtime_js"
        with (out / "capture.log").open("w") as log:
            process = subprocess.run(
                ["node", "runtime/capture/trajectory.mjs", workspace.resolve(), runtime.resolve(), out, probe],
                stdout=log, stderr=subprocess.STDOUT, timeout=240, check=False,
            )
        if process.returncode or not report.is_file():
            write(report, {"status": "unverified", "reason": "The general timing capture did not complete.",
                           "frames": [], "exit": process.returncode})
    trace = read(report)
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


def canal_timing(workspace, out, cfg):
    out.mkdir(parents=True, exist_ok=True)
    report = out / "trajectory.json"
    probe = out / "probe.json"
    params = {"duration_s": 1.5, "fps": 60, "discover_canal": True}
    enhanced = cfg.get("canal_evidence") == "canal-v2"
    if enhanced:
        params.update(survey=survey(read(workspace / "plan.json")), source=describe(workspace),
                      capture_sha256=filehash(Path("runtime/capture/trajectory.mjs")))
    if (probe.exists() and read(probe) != params) or (report.exists() and not probe.exists()):
        raise Failure("stale_revision", "Use a new timing folder for changed inputs")
    write(probe, params)
    if not report.exists():
        runtime = Path(cfg["verse"]) / "harness/runtime_js"
        with (out / "capture.log").open("w") as log:
            process = subprocess.run(
                ["node", "runtime/capture/trajectory.mjs", workspace.resolve(), runtime.resolve(), out, probe],
                stdout=log, stderr=subprocess.STDOUT, timeout=600 if enhanced else 240, check=False,
            )
        if process.returncode or not report.is_file():
            if enhanced:
                raise Failure("capture_error", f"Canal evidence failed before scoring. See {out / 'capture.log'}")
            write(report, {"status": "unverified", "reason": "The timing capture did not complete.",
                           "frames": [], "exit": process.returncode})
    trace = read(report)
    if enhanced:
        return evidence_packet(out, trace, params["survey"])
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


PASSAGE = [0, 1.5, 2.5, 3, 3.5, 4, 5, 6]


def survey(plan):
    """Plan boxes only frame the additional cameras. They never establish content."""
    def box(pattern):
        for zone in plan.get("zones", []):
            if re.search(pattern, zone.get("name", ""), re.I):
                b = zone.get("bbox", {})
                if all(len(b.get(k, [])) == 3 and all(math.isfinite(v) for v in b[k])
                       for k in ("center", "extents")) and min(b["extents"]) > 0:
                    return b
        return None

    canal, bridge = box("canal|channel|waterway"), box("bridge|span")
    center = (canal or plan["bounds"])["center"]
    width, _, length = canal["extents"] if canal else [14, 1, plan["bounds"]["extents"][2]]
    return dict(x=center[0], y=0, z=center[2], length=length, width=width,
                crossing=bridge["center"][2] if bridge else center[2], passage_s=PASSAGE,
                framing="Z channel, Y up, water near zero. Plan is a framing hint only.")


def evidence_packet(out, trace, survey):
    from PIL import Image
    rows = trace.get("trajectory", [])
    route = trace.get("frames", [])
    expected = [f"route-{i:04}.png" for i in (0, 30, 60, 90)]
    if (route or rows or trace.get("camera")) and (route != expected or len(rows) != 91):
        raise Failure("capture_error", "Incomplete authored route")
    banks = [[f"bank-{side}-{i}.png" for i in range(4)] for side in ("a", "b")]
    spans = [f"span-{int(t*60)}.png" for t in PASSAGE]
    aux = ["channel.png", *banks[0], *banks[1], *spans]
    if [f["name"] for f in trace.get("auxiliary", [])] != aux:
        raise Failure("capture_error", "Missing or reordered survey frames")
    manifest = out / "evidence.json"
    inputs = {f: filehash(out / f) for f in [*route, *aux, "trajectory.json", "probe.json"]}
    if manifest.exists() and read(manifest)["sources"] != inputs:
        raise Failure("stale_revision", "Canal evidence changed after capture")
    for name in route + aux:
        with Image.open(out / name) as im:
            if im.size != (960, 540):
                raise Failure("capture_error", f"Unexpected image dimensions: {name}")
            im.verify()
    frames = [out / f for f in route + ["channel.png"]]
    panels = {}
    for i, group in enumerate([*banks, spans[:4], spans[4:]]):
        dest = out / f"panel-{i}.png"
        sheet = Image.new("RGB", (1920, 1080))
        for j, name in enumerate(group):
            with Image.open(out / name) as image:
                sheet.paste(image, (960*(j % 2), 540*(j // 2)))
        sheet.save(dest)
        panels[dest.name] = group
        frames.append(dest)

    clashes = [r for r in rows if r["swept_intersection"] or r["proximity"]]
    compact = {k: trace.get(k) for k in ("status", "duration_s", "samples", "nominal_fps",
               "net_elevation_gain_m", "probe_radius_m", "method", "near_plane_grid",
               "limits", "update_present", "meshes_considered")}
    compact["route_samples"] = [rows[i]["eye_m"] for i in (0, 30, 60, 90)] if rows else []
    compact["possible_contact_count"] = len(clashes)
    compact["possible_contact_times_s"] = [r["t_s"] for r in clashes[:12]]
    tracks = {}
    for item in trace.get("overhead", []):
        track = tracks.setdefault(item["name"], [])
        track.append([item["t_s"], *[round(v, 3) for v in item["origin"]],
                      None if item["hit_m"] is None else round(item["hit_m"], 3)])
    compact["possible_hull_tracks"] = list(tracks.values())
    compact["image_order"] = (
        (["authored camera at 0, 0.5, 1, 1.5 seconds (four separate frames)"] if route else [])
        + ["channel overview at t=0", "negative X bank", "positive X bank",
           "fixed span at 0, 1.5, 2.5, 3 seconds", "same span at 3.5, 4, 5, 6 seconds"])
    compact["interpretation"] = (
        "Read timing_*.png in order. Each bank and span panel is a 2x2 grid in reading order. "
        "Bank tiles advance along +Z with overlap. Count distinct visible objects once. Check ropes "
        "to bollards and bicycles against railings. Auxiliary orthographic views use plan framing only, "
        "never count them for authored camera movement, exposure, composition or clipping. "
        "Judge the crane and clearance over 0–1.5 s only. Empty route means no camera evidence. "
        "Use the longer sequence only for boat passage. Track rows are [seconds,x,y,z,upward hit m "
        "or null within 15m] from just above each possible hull's bounding box. Names are heuristics. "
        "An overhead hit need not be a bridge. Corroborate with the views and before/after movement. "
        "Neither a name nor a planned location proves presence. Leave ambiguous requirements unverified.")
    write(manifest, dict(version="canal-v2", survey=survey, sources=inputs, panels=panels,
                         attachments=[dict(file=f.name, sha256=filehash(f)) for f in frames],
                         report=compact))
    return {"report": compact, "frames": frames}
