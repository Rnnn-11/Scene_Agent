"""Conservative path polish within a fixed camera contract and edit budget."""

import itertools
import math
import shutil
import tempfile
from pathlib import Path

from pydantic import Field

from ..contracts import Strict
from ..optimization.hero_refine import RefinementOutcome, _blind
from ..workspace import Failure, write
from .p4_judge import weights
from .p4_views import compact, formal_losses, regression


class Curve(Strict):
    track: int = Field(ge=0)
    points: list[list[float]] = Field(min_length=3)
    reason: str


class Choices(Strict):
    candidates: list[Curve] = Field(default_factory=list, max_length=3)


def revised(ir, curve):
    if curve.track >= len(ir.camera_graph):
        return None
    track = ir.camera_graph[curve.track]
    old, new = track["points"], curve.points
    if (
        len(old) != len(new)
        or any(len(p) != 3 for p in new)
        or old == new
        or old[0] != new[0]
        or old[-1] != new[-1]
        or track["target"] in new
    ):
        return None
    for a, b, c, d in zip(old, old[1:], new, new[1:]):
        length = math.dist(a, b)
        if max(math.dist(a, c), math.dist(b, d)) > 0.2 * length:
            return None
        # Keep rise, approach, pauses and axis directions including locked axes.
        old_delta = [y - x for x, y in zip(a, b)] + [
            math.dist(b, track["target"]) - math.dist(a, track["target"])
        ]
        new_delta = [y - x for x, y in zip(c, d)] + [
            math.dist(d, track["target"]) - math.dist(c, track["target"])
        ]
        if any((x * y <= 0 and (x or y)) for x, y in zip(old_delta, new_delta)):
            return None
    tracks = list(ir.camera_graph)
    tracks[curve.track] = dict(track, points=new)
    return ir.model_copy(update={"camera_graph": tracks})


def cameras(ir, idx):
    track = ir.camera_graph[idx]
    frames = track.get("frames") or [1 + 24 * i for i in range(len(track["points"]))]
    frames = sorted(set(frames + [(a + b) // 2 for a, b in itertools.pairwise(frames)]))
    if len(frames) > 12:
        frames = [frames[round(i * (len(frames) - 1) / 11)] for i in range(12)]
    seed = regression(ir)[0]
    return [
        seed.model_copy(
            update={
                "name": f"shot_{idx}_{f}",
                "track": idx,
                "frame": f,
                "position": track["points"][0],
                "target": track["target"],
                "fov": track.get("fov", 50.0),
            }
        )
        for f in frames
    ]


def unchanged_scene(parent, trial, track):
    for key in ("signatures", "environment"):
        if parent.get(key) != trial.get(key):
            return False
    if not parent.get("signatures") or not parent.get("samples"):
        return False

    def fixed_samples(data):
        return [
            (
                sample["frame"],
                sample.get("motion"),
                {
                    key: camera
                    for key, camera in sample["cameras"].items()
                    if key != str(track)
                },
            )
            for sample in data["samples"]
        ]

    return fixed_samples(parent) == fixed_samples(trial)


def refine(ir, backend, ws, root, brief, call, judge, limit, promote):
    before = backend.capture_views_and_masks(
        ws, root / "overview", ir=ir, cameras=regression(ir)
    )
    ctx = {
        "scene": compact(ir),
        "tracks": ir.camera_graph,
        "brief": brief,
        "views": list(before.rgb_paths),
        "poses": before.temporal,
        "maximum": limit,
    }
    choices = call("p4_camera", ctx, Choices, list(before.rgb_paths.values()))
    write(root / "curves.json", choices.model_dump())
    if not choices.candidates or limit <= 0:
        return []
    baseline = backend.validate_gates(ws, root / "parent-gates", ir=ir)
    if not baseline.passed:
        raise Failure("invalid_capture", "camera baseline failed validation")
    parent_data = baseline.checks["blender_reopen_and_bvh"]
    outcomes = []
    for index, curve in enumerate(choices.candidates[:limit]):
        dest = root / f"curve-{index}"
        proposal = revised(ir, curve)
        outcome = RefinementOutcome(
            stage="global_refine",
            target_id=f"camera/{curve.track}",
            status="reverted_gate",
            reverted=True,
            accepted=False,
        )
        outcomes.append(outcome)
        if proposal is None:
            outcome.gate_errors = ["path contract"]
            continue
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            trial = Path(tmp) / "scene"
            shutil.copytree(ws, trial)
            # Rebuild metadata and .blend from the exact committed sources, including customized modules.
            gate = backend.validate_gates(
                trial, dest / "gates", ir=proposal, use_cache=False
            )
            if not gate.passed:
                outcome.gate_errors = gate.errors
                continue
            data = gate.checks["blender_reopen_and_bvh"]
            if not unchanged_scene(parent_data, data, curve.track):
                outcome.status = "reverted_diffusion"
                outcome.gate_errors = ["non-camera change"]
                continue
            samples = data["samples"]
            track = proposal.camera_graph[curve.track]
            floor = max(0.35, float(track.get("clearance_m") or 0))
            if any(
                s["cameras"][str(curve.track)]["clearance_m"] < floor for s in samples
            ):
                outcome.gate_errors = ["camera clearance"]
                continue
            try:
                parent, candidate = [
                    backend.capture_views_and_masks(
                        path, dest / tag, ir=scene, cameras=cameras(scene, curve.track)
                    )
                    for scene, path, tag in (
                        (ir, ws, "parent"),
                        (proposal, trial, "candidate"),
                    )
                ]
            except Failure as exc:
                if exc.code != "invalid_capture":
                    raise
                outcome.gate_errors = [str(exc)]
                continue
            if formal_losses(parent, candidate) or any(
                row["verified_views"] and not candidate.coverage[nid]["verified_views"]
                for nid, row in parent.coverage.items()
            ):
                outcome.gate_errors = ["lost subject"]
                continue
            verdict, reasons = _blind(
                parent,
                candidate,
                judge,
                dest,
                audit=True,
                importance=weights("spatial"),
                camera_track=curve.track,
            )
            outcome.ab_verdict = verdict
            outcome.decision_reasons = reasons
            if reasons:
                outcome.status = "reverted_ab"
                continue
            outcome.accepted, outcome.reverted, outcome.status = True, False, "accepted"
            promote(trial, proposal)
            break
    return outcomes
