"""Optional diagnostic photography. Nothing here selects delivery or holdout views."""

import math
from pathlib import Path
from typing import Literal

from PIL import Image
from pydantic import Field

from ..backends import build_inspection_cameras
from ..backends.base import CameraSpec
from ..contracts import Strict
from ..workspace import Failure, write
from .evidence import _apply_post_render_gate, _merge


class Shot(Strict):
    subject: str
    position: list[float] = Field(min_length=3, max_length=3)
    target: list[float] = Field(min_length=3, max_length=3)
    fov: float = Field(ge=18, le=100)
    frame: int = Field(default=1, ge=1)
    purpose: Literal["geometry", "material", "spatial", "context", "motion", "count"]
    reason: str = Field(min_length=1, max_length=300)


class Observation(Strict):
    shots: list[Shot] = Field(default_factory=list, max_length=16)
    priority: Literal["geometry", "material", "spatial", "motion", "balanced"] = (
        "balanced"
    )


class Review(Strict):
    action: Literal[
        "accept",
        "refine",
        "capture_more",
        "change_camera",
        "inspect_motion",
        "inspect_context",
    ]
    issues: list[str] = Field(default_factory=list, max_length=8)
    shots: list[Shot] = Field(default_factory=list, max_length=6)


def compact(ir, ids=None):
    return {
        "nodes": [
            [n.id, n.prototype_id, n.region, n.base, n.size, n.yaw]
            for n in ir.nodes
            if n.prototype_id and (ids is None or n.id in ids)
        ],
        "columns": ["id", "prototype", "region", "base", "size", "yaw"],
        "prototypes": {p.id: p.category for p in ir.prototypes},
        "motion": ir.motion_graph,
        "interior": ir.interior,
    }


def regression(ir, *, overviews=None):
    """Overview plus chronological start, middle and end poses from authored tracks."""
    cameras = (
        [c.model_copy(deep=True) for c in overviews]
        if overviews
        else build_inspection_cameras(ir, interior=ir.interior)[1][:4]
    )
    for i, track in enumerate(ir.camera_graph[:4]):
        frames = track.get("frames") or [
            1 + i * 24 for i in range(len(track["points"]))
        ]
        for frame in sorted({frames[0], frames[len(frames) // 2], frames[-1]}):
            cameras.append(
                CameraSpec(
                    name=f"shot_{i}_{frame}",
                    frame=frame,
                    track=i,
                    position=track["points"][0],
                    target=track.get("target", cameras[0].target),
                    fov=track.get("fov", 50.0),
                )
            )
    if not ir.camera_graph and ir.motion_graph:
        track = ir.motion_graph[0]
        frames = track.get("frames") or [
            1 + i * 24 for i in range(len(track["points"]))
        ]
        for frame in sorted({frames[0], frames[len(frames) // 2], frames[-1]}):
            cameras.append(
                cameras[0].model_copy(
                    update={"frame": frame, "name": f"shot_0_{frame}"}
                )
            )
    return cameras


def checked(backend, ws, folder, ir, requests):
    if not requests or not hasattr(backend, "precheck_cameras"):
        return []
    specs = [
        dict(cam.model_dump(), formal=False, target_node_id=nid, clip_start=0.1)
        for cam, nid in requests
    ]
    results = backend.precheck_cameras(
        ws,
        folder,
        ir=ir,
        camera_specs=specs,
        check_near_occlusion=True,
        interior=ir.interior,
    )

    def readable(r):
        if r["status"] == "valid":
            return True
        # A near-field probe designed for establishing shots can hit the close-up
        # subject itself (plus its ground support or adjacent context at frame edges).
        # Accept when the target itself is the primary near-field hit with no other
        # hazards and >= 0.35 surface visibility, then verify the rendered mask.
        target = r.get("target_node_id")
        near = r.get("near_occluders") or []
        reasons = r.get("reasons") or []
        return (
            r["status"] == "uncertain"
            and bool(target)
            and bool(near)
            and near[0] == target
            and r.get("visible_ratio", 0) >= 0.35
            and bool(reasons)
            and all(
                reason.startswith(f"foreground_near_occlusion:{target}(")
                for reason in reasons
            )
        )

    valid = {r["name"] for r in results["results"] if readable(r)}
    return [(cam, nid) for cam, nid in requests if cam.name in valid]


def append_views(cap, extra, names):
    selected = [cam for cam in extra.cameras if cam.name in names]
    for cam in selected:
        key = cam.name
        if key in cap.rgb_paths:
            raise Failure("invalid_capture", "duplicate diagnostic view")
        cap.cameras.append(cam)
        cap.rgb_paths[key] = extra.rgb_paths[key]
        cap.mask_paths[key] = extra.mask_paths[key]
        if key in extra.temporal:
            cap.temporal[key] = extra.temporal[key]
    if not selected:
        return
    total = 0
    for path in cap.mask_paths.values():
        with Image.open(path) as img:
            total += img.width * img.height
    for nid, row in cap.coverage.items():
        other = extra.coverage[nid]

        def merge(a, b, threshold):
            _merge(
                a, {"per_view": {k: b["per_view"].get(k, 0) for k in names}}, threshold
            )
            a["coverage_ratio"] = a["pixels"] / total

        merge(row, other, 512)
        for key, part in row.get("components", {}).items():
            merge(part, other["components"][key], 64)


def observe(backend, ws, folder, ir, call, brief, *, persistent=False, **kwargs):
    if persistent and hasattr(backend, "diagnostic_session"):
        with backend.diagnostic_session(ws, ir, Path(folder)):
            return _observe(backend, ws, folder, ir, call, brief, **kwargs)
    return _observe(backend, ws, folder, ir, call, brief, **kwargs)


def _observe(backend, ws, folder, ir, call, brief, *, seed=None, focus=(), local=False, overviews=None):
    """One planning call, one review, one optional reshoot. Fixed views cannot be removed."""
    folder = Path(folder)
    cap = (
        seed.model_copy(deep=True)
        if seed is not None
        else backend.capture_views_and_masks(
            ws, folder / "fixed", ir=ir, cameras=regression(ir, overviews=overviews)
        )
    )
    checks = []
    _apply_post_render_gate(cap, post_checks=checks)
    focus = sorted(set(focus) & cap.coverage.keys())
    max_frame = max(
        [1]
        + [
            f
            for t in ir.motion_graph + ir.camera_graph
            for f in t.get("frames", [1 + 24 * i for i in range(len(t["points"]))])
        ]
    )
    report = {
        "fixed": list(cap.rgb_paths),
        "attempts": [],
        "priority": "balanced",
        "issues": [],
    }
    budget = max(0, (8 if local else 32) - len(cap.cameras))
    initial = min(3 if local else 16, max(0, budget - 1))
    scene = compact(ir)
    context = {
        "scene": scene,
        "focus": focus,
        "must_have": brief.get("must_have", []),
        "prompt": brief.get("prompt"),
        "last_frame": max_frame,
    }

    def ask(stage, model, names, limit):
        if call is None:
            return None
        payload = dict(
            context,
            views=names,
            max_shots=limit,
            cameras=[c.model_dump() for c in cap.cameras if c.name in names],
            attempts=report["attempts"],
            visibility={
                key: [row["per_view"].get(v, 0) for v in names]
                for key, row in cap.coverage.items()
                if key in focus or not focus
            },
        )
        try:
            return model.model_validate(
                call(
                    stage, payload, model, [cap.rgb_paths[k] for k in names], once=True
                )
            )
        except Failure as exc:
            if exc.code not in ("invalid_response", "invalid_inspection"):
                raise
            report[stage + "_error"] = exc.code
            return None

    def capture(shots, limit, tag):
        raw = []
        for i, shot in enumerate(shots[:limit]):
            if (
                shot.subject not in cap.coverage
                or shot.frame > max_frame
                or not 0.15 < math.dist(shot.position, shot.target) < 1e5
            ):
                continue
            cam = CameraSpec(
                name=f"p4_{shot.purpose}_{tag}_{i}",
                position=shot.position,
                target=shot.target,
                fov=shot.fov,
                frame=shot.frame,
            )
            raw.append((cam, shot.subject))
        passed = checked(backend, ws, folder / tag / "precheck", ir, raw)
        record = {
            "tag": tag,
            "requested": len(shots),
            "checked": len(raw),
            "valid": len(passed),
            "used": [],
        }
        report["attempts"].append(record)
        if passed:
            try:
                extra = backend.capture_views_and_masks(
                    ws, folder / tag / "views", ir=ir, cameras=[c for c, _ in passed]
                )
            except Failure as exc:
                if exc.code != "invalid_capture":
                    raise
                record["error"] = str(exc)
                return len(passed)
            bad = _apply_post_render_gate(extra, post_checks=checks)
            used = [
                c.name
                for c, nid in passed
                if c.name not in bad
                and extra.coverage[nid]["per_view"].get(c.name, 0) >= 64
            ]
            record["used"] = used
            append_views(cap, extra, used)
        return len(passed)

    plan = (
        ask("p4_inspection_plan", Observation, list(cap.rgb_paths)[:8], initial)
        if initial
        else None
    )
    if plan:
        report.update(plan=plan.model_dump(), priority=plan.priority)
    shots = list(plan.shots) if plan else []
    if not shots and initial and plan is None:
        # Deterministic fallback when a planner is unavailable.
        for nid in (
            focus
            or sorted(cap.coverage, key=lambda k: cap.coverage[k]["verified_views"])
        )[:initial]:
            c = build_inspection_cameras(ir, hero_target=nid)[1][0]
            shots.append(
                Shot(
                    subject=nid,
                    position=c.position,
                    target=c.target,
                    fov=c.fov,
                    purpose="geometry",
                    reason="fallback",
                )
            )
    budget -= capture(shots, initial, "plan")
    limit = min(6, budget)
    review = ask("p4_inspection_review", Review, list(cap.rgb_paths)[-12:], limit)
    if review:
        report.update(review=review.model_dump(), issues=review.issues)
        if review.action not in ("accept", "refine") and limit:
            capture(review.shots, limit, "review")
    report.update(checks=checks, views=list(cap.rgb_paths))
    write(folder / "observation.json", report)
    write(folder / "capture-bundle.json", cap.model_dump())
    return cap, report


def formal_losses(before, after):
    return {
        nid
        for nid, row in before.coverage.items()
        for cam in before.cameras
        if cam.track is not None
        and row["per_view"].get(cam.name, 0) >= 512
        and not after.coverage[nid]["per_view"].get(cam.name, 0)
    }


def resolve_visibility(backend, ws, candidate, wd, ir, before, after, lost):
    """Only verified visibility on BOTH revisions can resolve incidental loss."""
    if any(c.name.startswith("visibility_") for c in before.cameras):
        # A seeded retry already has the exact supplementary views used on the first attempt.
        return False
    if len(lost) > 3 or any(
        c.track is not None and before.coverage[nid]["per_view"].get(c.name, 0) >= 512
        for c in before.cameras
        for nid in lost
    ):
        return False
    requests = []
    for i, nid in enumerate(lost):
        for j, c in enumerate(build_inspection_cameras(ir, hero_target=nid)[1]):
            c.name = f"visibility_{i}_{j}"
            requests.append((c, nid))
    pairs = checked(backend, ws, wd / "parent", ir, requests)
    pairs = checked(backend, candidate, wd / "candidate", ir, pairs)
    if not pairs:
        return False
    try:
        caps = [
            backend.capture_views_and_masks(
                root, wd / tag, ir=ir, cameras=[c for c, _ in pairs]
            )
            for root, tag in ((ws, "old"), (candidate, "new"))
        ]
    except Failure as exc:
        if exc.code != "invalid_capture":
            raise
        return False
    for cap in caps:
        _apply_post_render_gate(cap, post_checks=[])
    verified = {
        c.name: nid
        for c, nid in pairs
        if all(cap.coverage[nid]["per_view"].get(c.name, 0) >= 512 for cap in caps)
    }
    write(wd / "resolution.json", {"lost": lost, "verified": verified})
    if set(verified.values()) != set(lost):
        return False
    for cap, more in zip((before, after), caps):
        append_views(cap, more, verified)
    return True
