import mimetypes
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image

from .workspace import Failure, canonical, digest, filehash, read, write


def media_ref(root, path, **metadata):
    return dict(
        path=str(path.relative_to(root)),
        sha256=filehash(path),
        bytes=path.stat().st_size,
        mime=mimetypes.guess_type(path)[0] or "application/octet-stream",
        metadata=metadata,
    )


def video_probe(path, profile):
    import json

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-count_frames",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate,r_frame_rate,nb_read_frames",
        "-of",
        "json",
        str(path),
    ]
    meta = json.loads(subprocess.check_output(cmd, timeout=90))["streams"][0]
    expected = (
        profile["width"],
        profile["height"],
        profile["frames"],
        profile["fps"],
        profile["fps"],
    )
    actual = (
        meta["width"],
        meta["height"],
        int(meta["nb_read_frames"]),
        Fraction(meta["avg_frame_rate"]),
        Fraction(meta["r_frame_rate"]),
    )
    if actual != expected:
        raise Failure("invalid_video", str(actual))
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-f",
            "null",
            "-",
        ],
        check=True,
        timeout=90,
    )
    return meta


class Capture:
    def __init__(self, cfg):
        self.cfg = cfg

    def export(self, ws, out, revision, profile=None, object_id=None):
        profile = profile or self.cfg["solar_profile"]
        out.mkdir(parents=True, exist_ok=True)
        plan = {k: profile[k] for k in ("width", "height", "fps", "frames")}
        plan["object_id"] = object_id
        survey = profile.get("mode") == "survey"
        if survey:
            plan["mode"] = "survey"
        if profile.get("measure_mesh_shape"):
            plan["measure_mesh_shape"] = True
        write(out / "plan.json", plan)
        rt = (Path(self.cfg["verse"]) / "harness/runtime_js").resolve()
        subprocess.run(
            [
                "node",
                "runtime/capture/capture.mjs",
                ws.resolve(),
                out.resolve(),
                rt,
                (out / "plan.json").resolve(),
            ],
            check=True,
            timeout=420,
        )
        data = read(out / "frames.json")
        target = next(r for r in data["registry"] if r["object_id"] == data["target"])
        coverage = []
        for f in data["frames"]:
            if "depth" not in f["passes"]:
                continue
            path = out / f["passes"]["depth"]
            rgb = np.asarray(Image.open(path)).astype(np.uint16)
            mm = rgb[:, :, 0] + 256 * rgb[:, :, 1]
            Image.fromarray(mm).save(path)
            ids = np.asarray(Image.open(out / f["passes"]["instance"])).astype(
                np.uint32
            )
            instance_codes = ids[:, :, 0] + 256 * ids[:, :, 1] + 65536 * ids[:, :, 2]
            visible = (
                instance_codes > 0
                if survey
                else instance_codes == target["instance_id"]
            )
            y, x = np.where(visible)
            coverage.append(
                dict(
                    frame=f["index"],
                    pixels=len(x),
                    bbox_px=[int(x.min()), int(y.min()), int(x.max()), int(y.max())]
                    if len(x)
                    else None,
                    nearest_m=float(mm[mm > 0].min() / 1000) if mm.any() else None,
                )
            )
        if not survey and not all(
            c["pixels"] and c["nearest_m"] is not None and c["nearest_m"] >= 0.45
            for c in coverage
        ):
            raise Failure("invalid_trajectory", str(coverage))
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-framerate",
                str(plan["fps"]),
                "-i",
                str(out / "gray-%03d.png"),
                "-c:v",
                "libx264",
                "-threads",
                "4",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "18",
                str(out / "structure.mp4"),
            ],
            check=True,
            timeout=180,
        )
        meta = video_probe(out / "structure.mp4", plan)
        shutil.copyfile(out / "rgb-000.png", out / "first.png")
        frames = data.pop("frames")
        write(out / "frames.json", frames)
        write(out / "registry.json", data)
        refs = {p.name: media_ref(out, p) for p in sorted(out.glob("*.png"))}
        refs["structure.mp4"] = media_ref(out, out / "structure.mp4", **meta)
        manifest = dict(
            schema_version=1,
            revision=revision,
            region_id=target["zone_id"],
            object_ids=[data["target"]],
            capture_id=digest(canonical([revision, plan, frames])),
            passes=refs,
            frame_plan_sha256=digest(canonical(frames)),
            frames_ref="frames.json",
            registry_ref="registry.json",
            fps=plan["fps"],
            coverage=coverage,
            depth={"unit": "mm", "invalid": 0, "max_mm": 65535, "axis": "camera -Z"},
            tool_versions={
                "three": data["three"],
                "renderer": data["renderer"],
                **({"capture_mode": "authored_survey"} if survey else {}),
            },
        )
        write(out / "manifest.json", manifest)
        return manifest
