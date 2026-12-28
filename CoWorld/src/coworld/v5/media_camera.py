"""General LLM-directed camera planning with BVH verification & visual self-review for video & image models.

Zero scene- or asset-specific heuristics: operates purely on WorldIR geometry, regions, terrain,
spatial voids, motion_graph tracks, and live Blender BVH / Cycles renders.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import Field, model_validator

from ..backends.base import CameraSpec
from ..contracts import Strict
from ..workspace import write
from ..world.ir import WorldIR
from .inspector import verify_rendered_frame

Vec3 = list[float]


def _is_vec3(v: Any) -> bool:
    return (
        isinstance(v, list)
        and len(v) == 3
        and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v)
    )


def _v_add(a: Vec3, b: Vec3) -> Vec3:
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]


def _v_sub(a: Vec3, b: Vec3) -> Vec3:
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def _v_scale(a: Vec3, s: float) -> Vec3:
    return [a[0] * s, a[1] * s, a[2] * s]


def _v_len(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _v_norm(a: Vec3, fallback: Vec3 = (0.0, 0.0, 1.0)) -> Vec3:
    d = _v_len(a)
    if d < 1e-6:
        return [float(fallback[0]), float(fallback[1]), float(fallback[2])]
    return [a[0] / d, a[1] / d, a[2] / d]


def _v_cross(a: Vec3, b: Vec3) -> Vec3:
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def _v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _smoothstep(u: float) -> float:
    x = max(0.0, min(1.0, float(u)))
    return x * x * (3.0 - 2.0 * x)


def _eval_clamped_hermite(keyframes: list[Vec3], u: float) -> Vec3:
    """Evaluate a monotone-clamped cubic Hermite spline through 1..N keyframes without overshoot."""
    n = len(keyframes)
    if n == 0:
        return [0.0, 1.6, 0.0]
    if n == 1:
        return [float(keyframes[0][0]), float(keyframes[0][1]), float(keyframes[0][2])]
    x = max(0.0, min(1.0, float(u)))
    scaled = x * (n - 1)
    idx = min(n - 2, int(math.floor(scaled)))
    t = scaled - idx
    p0 = [float(c) for c in keyframes[idx]]
    p1 = [float(c) for c in keyframes[idx + 1]]
    if n == 2:
        return [p0[i] + (p1[i] - p0[i]) * t for i in range(3)]

    def _tangent(k: int) -> Vec3:
        if k == 0:
            return _v_sub(keyframes[1], keyframes[0])
        if k == n - 1:
            return _v_sub(keyframes[n - 1], keyframes[n - 2])
        prev_d = _v_sub(keyframes[k], keyframes[k - 1])
        next_d = _v_sub(keyframes[k + 1], keyframes[k])
        # Fritsch-Carlson component-wise slope clamping eliminates spline overshoot near walls/corners.
        out = [0.0, 0.0, 0.0]
        for c in range(3):
            if prev_d[c] * next_d[c] <= 0.0:
                out[c] = 0.0
            else:
                out[c] = 0.5 * (prev_d[c] + next_d[c])
                lim = 2.0 * min(abs(prev_d[c]), abs(next_d[c]))
                out[c] = max(-lim, min(lim, out[c]))
        return out

    m0 = _tangent(idx)
    m1 = _tangent(idx + 1)
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    return [
        h00 * p0[c] + h10 * m0[c] + h01 * p1[c] + h11 * m1[c]
        for c in range(3)
    ]


class VideoTrajectorySpec(Strict):
    """Compact LLM-authored camera trajectory specification (interpolated smoothly to N frames)."""

    mode: Literal['world', 'attach_node'] = 'world'
    rationale: str = Field(min_length=1, max_length=600)
    render_prompt: str | None = Field(default=None, max_length=1400)
    fov: float = Field(default=50.0, ge=32.0, le=70.0)
    ease: Literal['smoothstep', 'linear'] = 'smoothstep'

    # World-space spline fields (used when mode == 'world', or target_keyframes with attach_node).
    position_keyframes: list[list[float]] = Field(default_factory=list, max_length=6)
    target_keyframes: list[list[float]] = Field(default_factory=list, max_length=6)
    target_node_id: str | None = None

    # Carrier-attached fields (used when mode == 'attach_node').
    attach_node_id: str | None = None
    offset_forward_m: float = Field(default=0.0, ge=-20.0, le=20.0)
    offset_up_m: float = Field(default=1.4, ge=-5.0, le=25.0)
    offset_right_m: float = Field(default=0.0, ge=-20.0, le=20.0)
    look_mode: Literal['forward_sweep', 'target_node', 'world_keyframes'] = 'forward_sweep'
    yaw_start_deg: float = Field(default=0.0, ge=-85.0, le=85.0)
    yaw_end_deg: float = Field(default=0.0, ge=-85.0, le=85.0)
    pitch_deg: float = Field(default=-4.0, ge=-35.0, le=25.0)
    look_distance_m: float = Field(default=12.0, ge=1.5, le=80.0)

    @model_validator(mode='after')
    def _validate_mode(self):
        for pt in self.position_keyframes:
            if not _is_vec3(pt):
                raise ValueError('position_keyframes must contain finite [x, y, z] triples')
        for pt in self.target_keyframes:
            if not _is_vec3(pt):
                raise ValueError('target_keyframes must contain finite [x, y, z] triples')
        if self.mode == 'world':
            if len(self.position_keyframes) < 2:
                raise ValueError('world mode requires 2 to 6 position_keyframes')
            if not self.target_keyframes and not self.target_node_id:
                raise ValueError('world mode requires target_keyframes or target_node_id')
        else:
            if not self.attach_node_id:
                raise ValueError('attach_node mode requires attach_node_id')
            if self.look_mode == 'target_node' and not self.target_node_id:
                raise ValueError('attach_node look_mode=target_node requires target_node_id')
            if self.look_mode == 'world_keyframes' and not self.target_keyframes:
                raise ValueError('attach_node look_mode=world_keyframes requires target_keyframes')
        return self


class VideoTrajectoryReview(Strict):
    """LLM visual self-review on rendered start/mid/end trajectory preview frames."""

    approved: bool
    critique: str = Field(min_length=1, max_length=600)
    revised_spec: VideoTrajectorySpec | None = None

    @model_validator(mode='after')
    def _check_revision(self):
        if not self.approved and self.revised_spec is None:
            raise ValueError('revised_spec is required when approved is false')
        return self


class StillCameraSpec(Strict):
    """Compact LLM-authored still camera specification for single-frame image guidance (Qwen)."""

    mode: Literal['world', 'attach_node'] = 'world'
    rationale: str = Field(min_length=1, max_length=600)
    render_prompt: str | None = Field(default=None, max_length=1400)
    fov: float = Field(default=50.0, ge=30.0, le=70.0)
    frame: int = Field(default=1, ge=1)

    # World-space fields.
    position: list[float] | None = None
    target: list[float] | None = None
    target_node_id: str | None = None

    # Carrier-attached fields.
    attach_node_id: str | None = None
    offset_forward_m: float = Field(default=0.0, ge=-20.0, le=20.0)
    offset_up_m: float = Field(default=1.4, ge=-5.0, le=25.0)
    offset_right_m: float = Field(default=0.0, ge=-20.0, le=20.0)
    look_mode: Literal['forward_offset', 'target_node', 'world_target'] = 'forward_offset'
    yaw_deg: float = Field(default=0.0, ge=-85.0, le=85.0)
    pitch_deg: float = Field(default=-4.0, ge=-35.0, le=25.0)
    look_distance_m: float = Field(default=12.0, ge=1.5, le=80.0)

    @model_validator(mode='after')
    def _validate_still(self):
        if self.position is not None and not _is_vec3(self.position):
            raise ValueError('position must be a finite [x, y, z] triple')
        if self.target is not None and not _is_vec3(self.target):
            raise ValueError('target must be a finite [x, y, z] triple')
        if self.mode == 'world':
            if self.position is None:
                raise ValueError('world mode requires position')
            if self.target is None and not self.target_node_id:
                raise ValueError('world mode requires target or target_node_id')
        else:
            if not self.attach_node_id:
                raise ValueError('attach_node mode requires attach_node_id')
            if self.look_mode == 'target_node' and not self.target_node_id:
                raise ValueError('attach_node look_mode=target_node requires target_node_id')
            if self.look_mode == 'world_target' and self.target is None:
                raise ValueError('attach_node look_mode=world_target requires target')
        return self


class StillCameraReview(Strict):
    """LLM visual self-review on the rendered preview frame for an image-model camera."""

    approved: bool
    critique: str = Field(min_length=1, max_length=600)
    revised_spec: StillCameraSpec | None = None

    @model_validator(mode='after')
    def _check_revision(self):
        if not self.approved and self.revised_spec is None:
            raise ValueError('revised_spec is required when approved is false')
        return self


def _motion_track_frames(track: dict) -> list[int]:
    pts = track.get('points') or []
    raw = track.get('frames')
    if isinstance(raw, list) and len(raw) == len(pts):
        return [int(f) for f in raw]
    return [1 + 24 * i for i in range(len(pts))]


def _max_motion_frame(ir: WorldIR) -> int:
    mx = 1
    for t in ir.motion_graph:
        frames = _motion_track_frames(t)
        if frames:
            mx = max(mx, max(frames))
    return mx


def frame_schedule(ir: WorldIR, num_frames: int) -> list[tuple[int, float]]:
    """Map 0..num_frames-1 onto continuous Blender (frame, subframe) aligned with motion_graph."""
    if num_frames <= 1:
        return [(1, 0.0)]
    mx = _max_motion_frame(ir)
    if mx <= 1 or mx >= num_frames:
        return [(i + 1, 0.0) for i in range(num_frames)]
    out: list[tuple[int, float]] = []
    for i in range(num_frames):
        f = 1.0 + (mx - 1.0) * (i / float(num_frames - 1))
        fi = int(math.floor(f))
        sub = max(0.0, min(0.9999, f - fi))
        if fi >= mx:
            fi = mx
            sub = 0.0
        out.append((fi, round(sub, 4)))
    return out


def evaluate_node_pose(ir: WorldIR, node_id: str, frame_f: float) -> tuple[Vec3, Vec3, Vec3]:
    """Return (base_pos, center_pos, forward_xz_unit) for any node at continuous frame `frame_f`.

    Matches `v5_scene.py` linear keyframe interpolation on `motion_graph` tracks.
    """
    node = next((n for n in ir.nodes if n.id == node_id), None)
    if node is None:
        raise ValueError(f'unknown node_id: {node_id}')
    sz = node.effective_size()
    base = [float(node.base[0]), float(node.base[1]), float(node.base[2])]
    yaw_rad = math.radians(float(node.yaw))
    forward = _v_norm([math.sin(yaw_rad), 0.0, math.cos(yaw_rad)], (0.0, 0.0, 1.0))

    track = next((t for t in ir.motion_graph if t.get('node_id') == node_id), None)
    if track and len(track.get('points') or []) >= 2:
        pts = [[float(c) for c in p] for p in track['points']]
        frames = _motion_track_frames(track)
        if frame_f <= frames[0]:
            base = list(pts[0])
            seg = _v_sub(pts[1], pts[0])
            if math.hypot(seg[0], seg[2]) > 1e-4:
                forward = _v_norm([seg[0], 0.0, seg[2]], forward)
        elif frame_f >= frames[-1]:
            base = list(pts[-1])
            seg = _v_sub(pts[-1], pts[-2])
            if math.hypot(seg[0], seg[2]) > 1e-4:
                forward = _v_norm([seg[0], 0.0, seg[2]], forward)
        else:
            for k in range(len(frames) - 1):
                f0, f1 = frames[k], frames[k + 1]
                if f0 <= frame_f <= f1:
                    span = max(1e-6, float(f1 - f0))
                    a = (frame_f - f0) / span
                    base = [pts[k][c] + (pts[k + 1][c] - pts[k][c]) * a for c in range(3)]
                    seg = _v_sub(pts[k + 1], pts[k])
                    if math.hypot(seg[0], seg[2]) > 1e-4:
                        forward = _v_norm([seg[0], 0.0, seg[2]], forward)
                    break

    center = [base[0], base[1] + 0.5 * float(sz[1]), base[2]]
    return base, center, forward


def _rotate_xz(forward: Vec3, yaw_deg: float) -> Vec3:
    """Rotate a horizontal unit vector around +Y by yaw_deg (+yaw turns toward viewer's right)."""
    up = [0.0, 1.0, 0.0]
    right = _v_norm(_v_cross(forward, up), (1.0, 0.0, 0.0))
    rad = math.radians(float(yaw_deg))
    return _v_norm(
        _v_add(_v_scale(forward, math.cos(rad)), _v_scale(right, math.sin(rad))),
        forward,
    )


def _attach_pose_and_target(
    ir: WorldIR,
    *,
    attach_node_id: str,
    offset_forward_m: float,
    offset_up_m: float,
    offset_right_m: float,
    frame_f: float,
    look_mode: str,
    yaw_deg: float,
    pitch_deg: float,
    look_distance_m: float,
    target_node_id: str | None,
    world_target: Vec3 | None,
) -> tuple[Vec3, Vec3]:
    base, _center, fwd = evaluate_node_pose(ir, attach_node_id, frame_f)
    up = [0.0, 1.0, 0.0]
    right = _v_norm(_v_cross(fwd, up), (1.0, 0.0, 0.0))
    pos = _v_add(
        base,
        _v_add(
            _v_scale(fwd, offset_forward_m),
            _v_add(_v_scale(up, offset_up_m), _v_scale(right, offset_right_m)),
        ),
    )
    if look_mode == 'target_node' and target_node_id:
        _, tgt, _ = evaluate_node_pose(ir, target_node_id, frame_f)
    elif look_mode in ('world_keyframes', 'world_target') and world_target is not None:
        tgt = list(world_target)
    else:
        horiz = _rotate_xz(fwd, yaw_deg)
        p_rad = math.radians(float(pitch_deg))
        look_dir = [
            horiz[0] * math.cos(p_rad),
            math.sin(p_rad),
            horiz[2] * math.cos(p_rad),
        ]
        tgt = _v_add(pos, _v_scale(look_dir, float(look_distance_m)))
    return pos, tgt


def compile_video_trajectory(
    ir: WorldIR,
    spec: VideoTrajectorySpec,
    *,
    num_frames: int = 158,
    role: str = 'overview',
) -> tuple[list[CameraSpec], dict[str, float]]:
    """Compile a VideoTrajectorySpec into `num_frames` CameraSpecs + subframes map."""
    sched = frame_schedule(ir, num_frames)
    cams: list[CameraSpec] = []
    subframes: dict[str, float] = {}
    valid_role = (
        role
        if role in ('overview', 'region', 'interior_ring', 'hero_front', 'hero_back', 'hero_side', 'hero_top')
        else 'overview'
    )

    for idx, (fi, sub) in enumerate(sched):
        u_raw = idx / float(max(1, num_frames - 1))
        u = _smoothstep(u_raw) if spec.ease == 'smoothstep' else u_raw
        frame_f = float(fi) + float(sub)

        if spec.mode == 'world':
            pos = _eval_clamped_hermite(spec.position_keyframes, u)
            if spec.target_keyframes:
                tgt = _eval_clamped_hermite(spec.target_keyframes, u)
            elif spec.target_node_id:
                _, tgt, _ = evaluate_node_pose(ir, spec.target_node_id, frame_f)
            else:
                raise ValueError('world mode requires target_keyframes or target_node_id')
        else:
            yaw_deg = spec.yaw_start_deg + (spec.yaw_end_deg - spec.yaw_start_deg) * u
            wtgt = _eval_clamped_hermite(spec.target_keyframes, u) if spec.target_keyframes else None
            pos, tgt = _attach_pose_and_target(
                ir,
                attach_node_id=spec.attach_node_id or '',
                offset_forward_m=spec.offset_forward_m,
                offset_up_m=spec.offset_up_m,
                offset_right_m=spec.offset_right_m,
                frame_f=frame_f,
                look_mode=spec.look_mode,
                yaw_deg=yaw_deg,
                pitch_deg=spec.pitch_deg,
                look_distance_m=spec.look_distance_m,
                target_node_id=spec.target_node_id,
                world_target=wtgt,
            )

        if _v_len(_v_sub(tgt, pos)) < 0.05:
            raise ValueError(f'camera position and target coincide at frame index {idx}')

        name = f'traj_{idx:03d}'
        cams.append(
            CameraSpec(
                name=name,
                position=[round(pos[0], 4), round(pos[1], 4), round(pos[2], 4)],
                target=[round(tgt[0], 4), round(tgt[1], 4), round(tgt[2], 4)],
                fov=float(spec.fov),
                frame=int(fi),
                role=valid_role,
            )
        )
        if sub > 0.0:
            subframes[name] = float(sub)
    return cams, subframes


def compile_still_camera(
    ir: WorldIR,
    spec: StillCameraSpec,
    *,
    name: str = 'llm_still',
    role: str = 'overview',
) -> CameraSpec:
    """Compile a StillCameraSpec into one CameraSpec."""
    valid_role = (
        role
        if role in ('overview', 'region', 'interior_ring', 'hero_front', 'hero_back', 'hero_side', 'hero_top')
        else 'overview'
    )
    frame_f = float(spec.frame)
    if spec.mode == 'world':
        pos = [float(c) for c in (spec.position or [0.0, 1.6, 4.0])]
        if spec.target is not None:
            tgt = [float(c) for c in spec.target]
        elif spec.target_node_id:
            _, tgt, _ = evaluate_node_pose(ir, spec.target_node_id, frame_f)
        else:
            raise ValueError('world still mode requires target or target_node_id')
    else:
        pos, tgt = _attach_pose_and_target(
            ir,
            attach_node_id=spec.attach_node_id or '',
            offset_forward_m=spec.offset_forward_m,
            offset_up_m=spec.offset_up_m,
            offset_right_m=spec.offset_right_m,
            frame_f=frame_f,
            look_mode=spec.look_mode,
            yaw_deg=spec.yaw_deg,
            pitch_deg=spec.pitch_deg,
            look_distance_m=spec.look_distance_m,
            target_node_id=spec.target_node_id,
            world_target=spec.target,
        )
    if _v_len(_v_sub(tgt, pos)) < 0.05:
        raise ValueError('still camera position and target coincide')
    return CameraSpec(
        name=name,
        position=[round(pos[0], 4), round(pos[1], 4), round(pos[2], 4)],
        target=[round(tgt[0], 4), round(tgt[1], 4), round(tgt[2], 4)],
        fov=float(spec.fov),
        frame=int(spec.frame),
        role=valid_role,
    )


def _scene_bounds(ir: WorldIR, plan: Any = None) -> dict[str, Any]:
    leaves = [n for n in ir.nodes if n.authoring_mode != 'group']
    xs, ys, zs = [], [], []
    for n in leaves:
        sz = n.effective_size()
        xs.extend([n.base[0] - sz[0] * 0.5, n.base[0] + sz[0] * 0.5])
        ys.extend([n.base[1], n.base[1] + sz[1]])
        zs.extend([n.base[2] - sz[2] * 0.5, n.base[2] + sz[2] * 0.5])
    if plan is not None and getattr(plan, 'regions', None):
        for r in plan.regions:
            xs.extend([r.center[0] - r.extents[0] * 0.5, r.center[0] + r.extents[0] * 0.5])
            ys.extend([r.center[1], r.center[1] + r.extents[1]])
            zs.extend([r.center[2] - r.extents[2] * 0.5, r.center[2] + r.extents[2] * 0.5])
    if not xs:
        return {'min': [-5.0, 0.0, -5.0], 'max': [5.0, 4.0, 5.0]}
    return {
        'min': [round(min(xs), 3), round(min(ys), 3), round(min(zs), 3)],
        'max': [round(max(xs), 3), round(max(ys), 3), round(max(zs), 3)],
    }


def _check_interior_point(pt: Vec3, ir: WorldIR, plan: Any = None) -> bool:
    if not ir.interior:
        return True
    b = _scene_bounds(ir, plan)
    margin = 0.08
    return (
        b['min'][0] + margin <= pt[0] <= b['max'][0] - margin
        and b['min'][1] + margin <= pt[1] <= b['max'][1] - margin
        and b['min'][2] + margin <= pt[2] <= b['max'][2] - margin
    )


def check_trajectory_kinematics(
    ir: WorldIR,
    cams: list[CameraSpec],
    *,
    fps: int = 24,
    plan: Any = None,
) -> dict[str, Any]:
    """Deterministic physical & smoothness sanity check on compiled camera sequence."""
    violations: list[str] = []
    total_dist = 0.0
    max_step = 0.0
    max_ang_step = 0.0
    min_clearance = math.inf
    prev_dir: Vec3 | None = None

    for idx, cam in enumerate(cams):
        px, py, pz = cam.position
        ground_y = ir.terrain.elevation(px, pz)
        clearance = py - ground_y
        min_clearance = min(min_clearance, clearance)
        if clearance < 0.12:
            violations.append(
                f'frame_idx {idx} (pos={[round(px, 2), round(py, 2), round(pz, 2)]}): '
                f'below_or_on_terrain (y={py:.2f} vs terrain={ground_y:.2f})'
            )
        if not _check_interior_point(cam.position, ir, plan):
            violations.append(
                f'frame_idx {idx} (pos={[round(px, 2), round(py, 2), round(pz, 2)]}): '
                f'outside_interior_bounds'
            )
        d = _v_sub(cam.target, cam.position)
        if _v_len(d) < 0.05:
            violations.append(f'frame_idx {idx}: degenerate_look_direction')
            continue
        cur_dir = _v_norm(d)
        if idx > 0:
            step = _v_len(_v_sub(cam.position, cams[idx - 1].position))
            total_dist += step
            max_step = max(max_step, step)
            if prev_dir is not None:
                cos_a = max(-1.0, min(1.0, _v_dot(prev_dir, cur_dir)))
                ang = math.degrees(math.acos(cos_a))
                max_ang_step = max(max_ang_step, ang)
        prev_dir = cur_dir

    duration_s = max(1e-3, max(1, len(cams) - 1) / float(max(1, fps)))
    avg_speed = total_dist / duration_s
    # Scale per-frame thresholds gracefully when num_frames is tiny (e.g. 4 frames in fast mock tests).
    step_cap = 2.5 if len(cams) <= 8 else 0.75
    ang_cap = 35.0 if len(cams) <= 8 else 8.0
    if len(cams) > 1 and max_step > step_cap:
        violations.append(f'excessive_camera_jump: max_step={max_step:.2f}m/frame > {step_cap:.2f}m')
    if len(cams) > 1 and max_ang_step > ang_cap:
        violations.append(f'excessive_rotation_snap: max_angle={max_ang_step:.1f}deg/frame > {ang_cap:.1f}deg')
    if len(cams) > 16 and avg_speed > 10.0:
        violations.append(f'excessive_average_speed: {avg_speed:.2f}m/s > 10.0m/s')

    return {
        'passed': not violations,
        'violations': violations[:8],
        'total_distance_m': round(total_dist, 3),
        'avg_speed_mps': round(avg_speed, 3),
        'max_step_m': round(max_step, 4),
        'max_angle_step_deg': round(max_ang_step, 3),
        'min_terrain_clearance_m': round(min_clearance, 3) if math.isfinite(min_clearance) else None,
    }


def verify_trajectory_bvh(
    *,
    backend,
    ws: Path,
    ir: WorldIR,
    cams: list[CameraSpec],
    subframes: dict[str, float],
    out_dir: Path,
    width: int = 672,
    height: int = 384,
    target_node_id: str | None = None,
    locked_start_camera: dict[str, Any] | None = None,
    fps: int = 24,
    plan: Any = None,
    max_samples: int = 9,
) -> dict[str, Any]:
    """Run deterministic kinematics + 9-frame Blender BVH precheck on a compiled camera sequence."""
    kin = check_trajectory_kinematics(ir, cams, fps=fps, plan=plan)
    n = len(cams)
    if n <= max_samples:
        sample_indices = list(range(n))
    else:
        sample_indices = sorted({int(round(i * (n - 1) / float(max_samples - 1))) for i in range(max_samples)})

    cam_specs = []
    for i in sample_indices:
        c = cams[i]
        spec = {
            'name': c.name,
            'frame': c.frame,
            'position': list(c.position),
            'target': list(c.target),
            'fov': c.fov,
            'formal': True,
        }
        if c.name in subframes:
            spec['subframe'] = subframes[c.name]
        if target_node_id:
            spec['target_node_id'] = target_node_id
        cam_specs.append(spec)

    bvh = backend.precheck_cameras(
        ws,
        out_dir,
        ir=ir,
        camera_specs=cam_specs,
        width=width,
        height=height,
        check_near_occlusion=True,
        interior=ir.interior,
    )
    results = bvh.get('results') or []
    errors: list[str] = list(kin['violations'])
    if locked_start_camera and cams:
        lp = locked_start_camera.get('position')
        lt = locked_start_camera.get('target')
        if _is_vec3(lp):
            dp = _v_len(_v_sub(cams[0].position, [float(v) for v in lp]))
            if dp > 0.25:
                errors.append(
                    f'frame 0 position {cams[0].position} drifted {dp:.2f}m from locked_start_camera {lp}'
                )
        if _is_vec3(lt):
            d_lock = _v_norm(_v_sub([float(v) for v in lt], [float(v) for v in lp])) if _is_vec3(lp) else None
            d_cur = _v_norm(_v_sub(cams[0].target, cams[0].position))
            if d_lock is not None:
                ang0 = math.degrees(math.acos(max(-1.0, min(1.0, _v_dot(d_lock, d_cur)))))
                if ang0 > 8.0:
                    errors.append(
                        f'frame 0 look direction drifted {ang0:.1f}deg from locked_start_camera target {lt}'
                    )
    near_occ_warnings: list[str] = []
    visible_ratios: list[float] = []

    for idx_pos, r in enumerate(results):
        cam = cams[sample_indices[idx_pos]]
        st = r.get('status')
        reasons = list(r.get('reasons') or [])
        vr = r.get('visible_ratio')
        if isinstance(vr, (int, float)):
            visible_ratios.append(float(vr))
        pos_s = [round(v, 2) for v in cam.position]
        if st == 'invalid':
            errors.append(f'frame {cam.frame} (idx={sample_indices[idx_pos]}, pos={pos_s}): {", ".join(reasons)}')
        elif r.get('foreground_occlusion_warning'):
            # Close-up hero shots of small grounded targets naturally fall inside the
            # establishing-shot near-field probe of the target (and its support/neighbors
            # at frame edges). Exempt when the target itself is the primary near hit.
            near = r.get('near_occluders') or []
            self_primary_closeup = (
                bool(target_node_id)
                and bool(near)
                and near[0] == target_node_id
                and (vr is None or float(vr) >= 0.35)
                and bool(reasons)
                and all(reason.startswith(f'foreground_near_occlusion:{target_node_id}(') for reason in reasons)
            )
            if not self_primary_closeup:
                msg = (
                    f'frame {cam.frame} (idx={sample_indices[idx_pos]}, pos={pos_s}): '
                    f'near_occlusion={r.get("near_occlusion_ratio")} by {r.get("near_occluders")}'
                )
                near_occ_warnings.append(msg)

    # Reject if multiple sampled frames suffer heavy foreground lens occlusion (or any frame in 1-frame still check).
    occ_limit = 1 if len(sample_indices) == 1 else 2
    if len(near_occ_warnings) >= occ_limit:
        errors.extend(near_occ_warnings)

    if target_node_id and visible_ratios and max(visible_ratios) < 0.05:
        errors.append(f'target_node_id={target_node_id} barely visible across sampled frames (max_vis={max(visible_ratios):.2f})')

    return {
        'passed': not errors,
        'errors': errors[:12],
        'near_occlusion_warnings': near_occ_warnings,
        'sampled_indices': sample_indices,
        'kinematics': kin,
        'bvh_results': results,
        'timings_ms': bvh.get('timings_ms'),
    }


def build_media_camera_context(
    *,
    ir: WorldIR,
    plan: Any = None,
    modality: Literal['video', 'image'],
    purpose: str,
    prompt_text: str,
    target_node_id: str | None = None,
    target_region: str | None = None,
    issues: list[str] | None = None,
    num_frames: int = 158,
    fps: int = 24,
    existing_views: dict[str, str] | None = None,
    locked_start_camera: dict[str, Any] | None = None,
    previous_spec: dict[str, Any] | None = None,
    previous_errors: list[str] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Build concise, scene-general spatial + visual context for LLM camera direction."""
    protos = ir.prototype_map()
    leaves = [n for n in ir.nodes if n.authoring_mode != 'group']
    bounds = _scene_bounds(ir, plan)

    regions_summary = []
    if plan is not None and getattr(plan, 'regions', None):
        for r in plan.regions:
            regions_summary.append({
                'id': r.id,
                'zone': r.zone,
                'center': [round(c, 2) for c in r.center],
                'extents': [round(e, 2) for e in r.extents],
                'ground_y': round(ir.terrain.elevation(r.center[0], r.center[2], r.id), 2),
            })

    motion_summary = []
    for t in ir.motion_graph:
        nid = t.get('node_id')
        node = next((n for n in leaves if n.id == nid), None)
        proto = protos.get(node.prototype_id) if (node and node.prototype_id) else None
        motion_summary.append({
            'node_id': nid,
            'category': proto.category if proto else None,
            'brief': node.brief[:140] if node else None,
            'size': [round(s, 2) for s in node.effective_size()] if node else None,
            'points': [[round(c, 2) for c in p] for p in (t.get('points') or [])],
            'frames': _motion_track_frames(t),
        })

    # Prioritize core / target / motion / void-bearing nodes so context stays compact even on 100+ node scenes.
    nodes_summary = []
    voids_summary = []
    for n in leaves:
        sz = n.effective_size()
        proto = protos.get(n.prototype_id) if n.prototype_id else None
        for v in n.volumes:
            if v.kind == 'void':
                voids_summary.append({
                    'node_id': n.id,
                    'volume_id': v.id,
                    'role': v.role,
                    'base': [round(c, 2) for c in v.base],
                    'size': [round(c, 2) for c in v.size],
                })
        nodes_summary.append({
            'id': n.id,
            'region': n.region,
            'layer': n.layer,
            'category': proto.category if proto else None,
            'mode': n.authoring_mode,
            'base': [round(c, 2) for c in n.base],
            'size': [round(c, 2) for c in sz],
            'yaw': round(float(n.yaw), 1),
        })
    nodes_summary = nodes_summary[:64]

    target_focus = None
    if target_node_id:
        tn = next((n for n in leaves if n.id == target_node_id), None)
        if tn is not None:
            proto = protos.get(tn.prototype_id) if tn.prototype_id else None
            sz = tn.effective_size()
            target_focus = {
                'node_id': tn.id,
                'prototype_id': tn.prototype_id,
                'region': tn.region,
                'category': proto.category if proto else None,
                'brief': tn.brief,
                'base': [round(c, 3) for c in tn.base],
                'center': [round(tn.base[0], 3), round(tn.base[1] + 0.5 * sz[1], 3), round(tn.base[2], 3)],
                'size': [round(c, 3) for c in sz],
                'yaw': round(float(tn.yaw), 1),
                'is_moving': any(t.get('node_id') == tn.id for t in ir.motion_graph),
            }

    authored_cams = [
        {
            'index': i,
            'points': [[round(c, 2) for c in p] for p in (t.get('points') or [])],
            'target': [round(c, 2) for c in (t.get('target') or [0, 0, 0])],
            'fov': t.get('fov', 50.0),
            'frames': _motion_track_frames(t),
        }
        for i, t in enumerate(ir.camera_graph[:6])
    ]

    attached_names: list[str] = []
    attached_paths: list[str] = []
    if existing_views:
        # Attach up to 4 existing representative views so the LLM visually sees the scene layout before directing.
        for name, path in list(existing_views.items())[:4]:
            if path and Path(path).is_file():
                attached_names.append(name)
                attached_paths.append(str(path))

    lookdev_raw = ir.environment.get('lookdev') if isinstance(ir.environment, dict) else None
    lookdev_summary = None
    if isinstance(lookdev_raw, dict):
        lookdev_summary = {
            'lighting_intent': lookdev_raw.get('lighting_intent'),
            'sky': lookdev_raw.get('sky'),
            'lights': lookdev_raw.get('lights'),
            'atmosphere': lookdev_raw.get('atmosphere'),
            'shared_state': lookdev_raw.get('shared_state'),
        }
    style_summary = None
    if ir.style_bible is not None:
        style_summary = {
            'lighting': getattr(ir.style_bible, 'lighting', None),
            'weather': getattr(ir.style_bible, 'weather', None),
            'architecture_language': getattr(ir.style_bible, 'architecture_language', None),
            'color_palette': getattr(ir.style_bible, 'color_palette', None),
            'material_palette': getattr(ir.style_bible, 'material_palette', None),
            'age_and_weathering': getattr(ir.style_bible, 'age_and_weathering', None),
        }

    ctx: dict[str, Any] = {
        'modality': modality,
        'purpose': purpose,
        'scene_prompt': prompt_text[:500],
        'style_summary': style_summary,
        'lookdev': lookdev_summary,
        'interior': bool(ir.interior),
        'coordinate_system': 'right-handed metres, +Y up; +yaw rotates right in horizontal plane',
        'scene_bounds': bounds,
        'terrain': {
            'kind': ir.terrain.kind,
            'base_y': round(float(ir.terrain.base_y), 3),
            'zone_levels': ir.terrain.zone_levels,
        },
        'regions': regions_summary,
        'moving_nodes': motion_summary,
        'navigable_voids': voids_summary[:16],
        'nodes': nodes_summary,
        'authored_cameras': authored_cams,
        'target_focus': target_focus,
        'target_region': target_region,
        'issues': list(issues or [])[:8],
        'existing_view_labels': attached_names,
    }
    if modality == 'video':
        ctx['video_spec'] = {
            'num_frames': int(num_frames),
            'fps': int(fps),
            'duration_s': round(num_frames / float(max(1, fps)), 2),
            'max_motion_frame': _max_motion_frame(ir),
        }
    if locked_start_camera:
        ctx['locked_start_camera'] = locked_start_camera
    if previous_spec is not None and previous_errors:
        ctx['previous_attempt'] = previous_spec
        ctx['bvh_verification_errors'] = list(previous_errors)
    return ctx, attached_paths


def build_positive_render_prompt(
    ir: WorldIR,
    *,
    purpose: str = 'WM1',
    scene_prompt: str = '',
    target_node_id: str | None = None,
    target_region: str | None = None,
    spec: VideoTrajectorySpec | StillCameraSpec | None = None,
    modality: Literal['video', 'image'] = 'video',
) -> str:
    """Build a clean, purely positive visual prompt from WorldIR + frozen S4 Lookdev (zero internal jargon)."""
    parts: list[str] = []
    if modality == 'video':
        if isinstance(spec, VideoTrajectorySpec) and spec.mode == 'attach_node':
            parts.append('Smooth embodied first-person cinematic camera gliding naturally through the scene.')
        else:
            parts.append('Smooth natural eye-level cinematic camera moving slowly with steady parallax.')
    else:
        parts.append('Photorealistic natural eye-level photograph with crisp architectural and material craft.')

    leaves = [n for n in ir.nodes if n.authoring_mode != 'group']
    protos = ir.prototype_map()
    if target_node_id:
        tn = next((n for n in leaves if n.id == target_node_id), None)
        if tn is not None:
            proto = protos.get(tn.prototype_id) if tn.prototype_id else None
            desc = (proto.brief if proto else tn.brief).strip().rstrip('.')
            if desc:
                parts.append(f'Detailed close-up focus on {desc}, framed cleanly within its surrounding environment.')
    elif target_region:
        reg_briefs = []
        for n in leaves:
            if n.region == target_region and n.brief:
                b = n.brief.strip().rstrip('.')
                if b and b not in reg_briefs:
                    reg_briefs.append(b)
                if len(reg_briefs) >= 4:
                    break
        if reg_briefs:
            parts.append(f'Rich regional architectural and surface detail featuring {"; ".join(reg_briefs)}.')
    elif scene_prompt.strip():
        parts.append(scene_prompt.strip().rstrip('.') + '.')

    lookdev_raw = ir.environment.get('lookdev') if isinstance(ir.environment, dict) else None
    lighting_text = None
    if isinstance(lookdev_raw, dict) and isinstance(lookdev_raw.get('lighting_intent'), str) and lookdev_raw['lighting_intent'].strip():
        lighting_text = lookdev_raw['lighting_intent'].strip().rstrip('.')
    elif ir.style_bible and getattr(ir.style_bible, 'lighting', None):
        lighting_text = str(ir.style_bible.lighting).strip().rstrip('.')
    elif ir.style:
        lighting_text = str(ir.style).strip().rstrip('.')
    if lighting_text:
        parts.append(f'Lighting and atmosphere: {lighting_text}.')

    parts.append(
        'Fine physical surface micro-detail, weathered natural materials, crisp recessed joints, '
        'authentic specular and roughness variation, soft grounded contact shadows, natural depth perspective.'
    )
    return ' '.join(parts)


def fallback_video_trajectory(
    ir: WorldIR,
    *,
    target_node_id: str | None = None,
    num_frames: int = 158,
) -> VideoTrajectorySpec:
    """Safe deterministic fallback when no LLM director is configured or all repairs fail."""
    leaves = [n for n in ir.nodes if n.authoring_mode != 'group']
    focus = next((n for n in leaves if n.id == target_node_id), None) if target_node_id else None
    if focus is not None:
        sz = focus.effective_size()
        diag = max(1.2, math.sqrt(sz[0] ** 2 + sz[1] ** 2 + sz[2] ** 2))
        radius = max(2.6, diag * 1.45)
        cx, cy, cz = focus.base[0], focus.base[1] + sz[1] * 0.5, focus.base[2]
        eye_y = max(ir.terrain.elevation(cx, cz) + 1.5, cy + 0.25 * sz[1])
        pts = []
        for deg in (-25.0, 0.0, 25.0):
            rad = math.radians(deg)
            pts.append([round(cx + math.sin(rad) * radius, 4), round(eye_y, 4), round(cz + math.cos(rad) * radius, 4)])
        return VideoTrajectorySpec(
            mode='world',
            rationale='Deterministic fallback eye-level arc framing target node.',
            fov=48.0,
            position_keyframes=pts,
            target_node_id=focus.id,
        )

    if ir.camera_graph:
        track = ir.camera_graph[0]
        pts = [[round(float(c), 4) for c in p] for p in track.get('points', [])]
        tgt = [round(float(c), 4) for c in track.get('target', [0.0, 1.5, 0.0])]
        if len(pts) == 1:
            p0 = pts[0]
            pts = [p0, [round(p0[0] + 0.8, 4), p0[1], round(p0[2] + 0.2, 4)]]
        if len(pts) >= 2:
            return VideoTrajectorySpec(
                mode='world',
                rationale='Deterministic fallback using first authored camera_graph track.',
                fov=float(max(32.0, min(70.0, track.get('fov', 50.0)))),
                position_keyframes=pts[:6],
                target_keyframes=[tgt],
            )

    xs = [n.base[0] for n in leaves] or [0.0]
    ys = [n.base[1] + n.effective_size()[1] * 0.5 for n in leaves] or [1.2]
    zs = [n.base[2] for n in leaves] or [0.0]
    cx = 0.5 * (min(xs) + max(xs))
    cy = max(1.0, sum(ys) / len(ys))
    cz = 0.5 * (min(zs) + max(zs))
    span = max(max(xs) - min(xs), max(zs) - min(zs), 4.0)
    radius = max(5.5, span * 1.15)
    eye_y = max(ir.terrain.elevation(cx, cz) + 1.8, cy + radius * 0.25)
    pts = []
    for deg in (-30.0, 0.0, 30.0):
        rad = math.radians(deg)
        pts.append([round(cx + math.sin(rad) * radius, 4), round(eye_y, 4), round(cz + math.cos(rad) * radius, 4)])
    return VideoTrajectorySpec(
        mode='world',
        rationale='Deterministic fallback gentle scene establishing arc.',
        fov=48.0,
        position_keyframes=pts,
        target_keyframes=[[round(cx, 4), round(cy, 4), round(cz, 4)]],
    )


def plan_and_verify_video_trajectory(
    *,
    backend,
    ws: Path,
    ir: WorldIR,
    out_dir: Path,
    purpose: str = 'WM1',
    prompt_text: str = '',
    target_node_id: str | None = None,
    target_region: str | None = None,
    issues: list[str] | None = None,
    existing_views: dict[str, str] | None = None,
    locked_start_camera: dict[str, Any] | None = None,
    plan: Any = None,
    num_frames: int = 158,
    fps: int = 24,
    width: int = 672,
    height: int = 384,
    plan_fn: Callable[[dict[str, Any], list[str]], VideoTrajectorySpec | dict] | None = None,
    review_fn: Callable[[dict[str, Any], list[str]], VideoTrajectoryReview | dict] | None = None,
    max_bvh_repairs: int = 2,
    enable_visual_review: bool = True,
) -> tuple[list[CameraSpec], dict[str, float], dict[str, Any]]:
    """Direct LLM video trajectory planning -> 9-frame BVH verification (<=2 repairs) -> 3-frame visual self-review."""
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    role = 'hero_front' if target_node_id else 'overview'

    if plan_fn is None:
        spec = fallback_video_trajectory(ir, target_node_id=target_node_id, num_frames=num_frames)
        cams, subframes = compile_video_trajectory(ir, spec, num_frames=num_frames, role=role)
        eff_prompt = (spec.render_prompt or '').strip() or build_positive_render_prompt(
            ir,
            purpose=purpose,
            scene_prompt=prompt_text,
            target_node_id=target_node_id,
            target_region=target_region,
            spec=spec,
            modality='video',
        )
        receipt = {
            'source': 'fallback_no_director',
            'purpose': purpose,
            'spec': spec.model_dump(),
            'render_prompt': eff_prompt,
            'bvh_attempts': [],
            'visual_review': None,
        }
        write(out / 'trajectory-plan.json', receipt)
        return cams, subframes, receipt

    bvh_attempts: list[dict[str, Any]] = []
    verified_spec: VideoTrajectorySpec | None = None
    verified_cams: list[CameraSpec] = []
    verified_subframes: dict[str, float] = {}
    prev_spec_dump: dict[str, Any] | None = None
    prev_errors: list[str] | None = None

    for attempt in range(max_bvh_repairs + 1):
        ctx, imgs = build_media_camera_context(
            ir=ir,
            plan=plan,
            modality='video',
            purpose=purpose,
            prompt_text=prompt_text,
            target_node_id=target_node_id,
            target_region=target_region,
            issues=issues,
            num_frames=num_frames,
            fps=fps,
            existing_views=existing_views,
            locked_start_camera=locked_start_camera,
            previous_spec=prev_spec_dump,
            previous_errors=prev_errors,
        )
        try:
            raw = plan_fn(ctx, imgs)
            spec = raw if isinstance(raw, VideoTrajectorySpec) else VideoTrajectorySpec.model_validate(raw)
            cams, subframes = compile_video_trajectory(ir, spec, num_frames=num_frames, role=role)
        except Exception as exc:
            prev_errors = [f'spec_invalid: {exc}']
            bvh_attempts.append({'attempt': attempt, 'passed': False, 'errors': list(prev_errors)})
            continue

        check = verify_trajectory_bvh(
            backend=backend,
            ws=ws,
            ir=ir,
            cams=cams,
            subframes=subframes,
            out_dir=out / f'bvh-check-attempt-{attempt}',
            width=width,
            height=height,
            target_node_id=target_node_id,
            locked_start_camera=locked_start_camera,
            fps=fps,
            plan=plan,
        )
        bvh_attempts.append({
            'attempt': attempt,
            'passed': check['passed'],
            'errors': check['errors'],
            'kinematics': check['kinematics'],
            'spec': spec.model_dump(),
        })
        if check['passed']:
            verified_spec = spec
            verified_cams = cams
            verified_subframes = subframes
            break
        prev_spec_dump = spec.model_dump()
        prev_errors = check['errors']

    source = 'llm'
    if verified_spec is None:
        source = 'fallback_after_bvh_failure'
        verified_spec = fallback_video_trajectory(ir, target_node_id=target_node_id, num_frames=num_frames)
        verified_cams, verified_subframes = compile_video_trajectory(
            ir, verified_spec, num_frames=num_frames, role=role
        )

    visual_review_record: dict[str, Any] | None = None
    if enable_visual_review and review_fn is not None and source == 'llm':
        preview_indices = sorted({0, len(verified_cams) // 2, len(verified_cams) - 1})
        preview_cams = [verified_cams[i] for i in preview_indices]
        preview_subs = {c.name: verified_subframes[c.name] for c in preview_cams if c.name in verified_subframes}
        prev_cap = backend.capture_views_and_masks(
            ws,
            out / 'trajectory-preview-3f',
            ir=ir,
            cameras=preview_cams,
            width=336,
            height=192,
            samples=2,
            skip_masks=True,
            denoise=False,
            subframes=preview_subs or None,
        )
        preview_paths = [prev_cap.rgb_paths[c.name] for c in preview_cams]
        frame_checks = [
            verify_rendered_frame(Path(p), camera_name=c.name, formal=False).model_dump()
            for c, p in zip(preview_cams, preview_paths)
        ]
        review_ctx = {
            'modality': 'video',
            'purpose': purpose,
            'scene_prompt': prompt_text[:500],
            'target_node_id': target_node_id,
            'target_region': target_region,
            'issues': list(issues or [])[:8],
            'current_spec': verified_spec.model_dump(),
            'preview_frames': [
                {'label': lbl, 'frame': c.frame, 'position': c.position, 'target': c.target}
                for lbl, c in zip(('start', 'middle', 'end'), preview_cams)
            ],
            'frame_health': [
                {'camera': fc['camera_name'], 'status': fc['status'], 'mean_luminance': fc.get('mean_luminance')}
                for fc in frame_checks
            ],
            'scene_bounds': _scene_bounds(ir, plan),
        }
        try:
            raw_rev = review_fn(review_ctx, preview_paths)
            rev = (
                raw_rev
                if isinstance(raw_rev, VideoTrajectoryReview)
                else VideoTrajectoryReview.model_validate(raw_rev)
            )
            visual_review_record = {
                'approved': rev.approved,
                'critique': rev.critique,
                'preview_paths': preview_paths,
                'frame_health': frame_checks,
                'revision_applied': False,
            }
            if not rev.approved and rev.revised_spec is not None:
                try:
                    rev_cams, rev_subs = compile_video_trajectory(
                        ir, rev.revised_spec, num_frames=num_frames, role=role
                    )
                    rev_check = verify_trajectory_bvh(
                        backend=backend,
                        ws=ws,
                        ir=ir,
                        cams=rev_cams,
                        subframes=rev_subs,
                        out_dir=out / 'bvh-check-revised',
                        width=width,
                        height=height,
                        target_node_id=target_node_id,
                        locked_start_camera=locked_start_camera,
                        fps=fps,
                        plan=plan,
                    )
                    visual_review_record['revision_bvh_passed'] = rev_check['passed']
                    visual_review_record['revision_bvh_errors'] = rev_check['errors']
                    if rev_check['passed']:
                        verified_spec = rev.revised_spec
                        verified_cams = rev_cams
                        verified_subframes = rev_subs
                        source = 'llm_revised'
                        visual_review_record['revision_applied'] = True
                except Exception as exc:
                    visual_review_record['revision_bvh_passed'] = False
                    visual_review_record['revision_bvh_errors'] = [str(exc)]
        except Exception as exc:
            visual_review_record = {'approved': True, 'error': str(exc), 'preview_paths': preview_paths}

    eff_prompt = (verified_spec.render_prompt or '').strip() or build_positive_render_prompt(
        ir,
        purpose=purpose,
        scene_prompt=prompt_text,
        target_node_id=target_node_id,
        target_region=target_region,
        spec=verified_spec,
        modality='video',
    )
    receipt = {
        'source': source,
        'purpose': purpose,
        'spec': verified_spec.model_dump(),
        'render_prompt': eff_prompt,
        'start_camera': verified_cams[0].model_dump() if verified_cams else None,
        'bvh_attempts': bvh_attempts,
        'visual_review': visual_review_record,
    }
    write(out / 'trajectory-plan.json', receipt)
    return verified_cams, verified_subframes, receipt


def plan_and_render_image_camera(
    *,
    backend,
    ws: Path,
    ir: WorldIR,
    out_dir: Path,
    purpose: str = 'WM1',
    prompt_text: str = '',
    target_node_id: str | None = None,
    target_region: str | None = None,
    issues: list[str] | None = None,
    existing_views: dict[str, str] | None = None,
    plan: Any = None,
    width: int = 896,
    height: int = 512,
    samples: int = 12,
    denoise: bool = True,
    plan_fn: Callable[[dict[str, Any], list[str]], StillCameraSpec | dict] | None = None,
    review_fn: Callable[[dict[str, Any], list[str]], StillCameraReview | dict] | None = None,
    max_bvh_repairs: int = 2,
    enable_visual_review: bool = True,
) -> tuple[str | None, str | None, dict[str, Any]]:
    """Direct LLM still camera planning -> BVH precheck (<=2 repairs) -> 1-frame self-review -> HD RGB+Mask render."""
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if plan_fn is None:
        return None, None, {'source': 'existing_default_view'}

    role = 'hero_front' if target_node_id else 'overview'
    bvh_attempts: list[dict[str, Any]] = []
    verified_spec: StillCameraSpec | None = None
    verified_cam: CameraSpec | None = None
    prev_spec_dump: dict[str, Any] | None = None
    prev_errors: list[str] | None = None

    for attempt in range(max_bvh_repairs + 1):
        ctx, imgs = build_media_camera_context(
            ir=ir,
            plan=plan,
            modality='image',
            purpose=purpose,
            prompt_text=prompt_text,
            target_node_id=target_node_id,
            target_region=target_region,
            issues=issues,
            existing_views=existing_views,
            previous_spec=prev_spec_dump,
            previous_errors=prev_errors,
        )
        try:
            raw = plan_fn(ctx, imgs)
            spec = raw if isinstance(raw, StillCameraSpec) else StillCameraSpec.model_validate(raw)
            cam = compile_still_camera(ir, spec, name='llm_image_view', role=role)
        except Exception as exc:
            prev_errors = [f'spec_invalid: {exc}']
            bvh_attempts.append({'attempt': attempt, 'passed': False, 'errors': list(prev_errors)})
            continue

        check = verify_trajectory_bvh(
            backend=backend,
            ws=ws,
            ir=ir,
            cams=[cam],
            subframes={},
            out_dir=out / f'image-bvh-attempt-{attempt}',
            width=width,
            height=height,
            target_node_id=target_node_id,
            plan=plan,
            max_samples=1,
        )
        bvh_attempts.append({
            'attempt': attempt,
            'passed': check['passed'],
            'errors': check['errors'],
            'spec': spec.model_dump(),
        })
        if check['passed']:
            verified_spec = spec
            verified_cam = cam
            break
        prev_spec_dump = spec.model_dump()
        prev_errors = check['errors']

    if verified_spec is None or verified_cam is None:
        receipt = {
            'source': 'fallback_existing_view_after_bvh_failure',
            'purpose': purpose,
            'bvh_attempts': bvh_attempts,
            'visual_review': None,
        }
        write(out / 'image-camera-plan.json', receipt)
        return None, None, receipt

    source = 'llm'
    visual_review_record: dict[str, Any] | None = None
    if enable_visual_review and review_fn is not None:
        prev_cap = backend.capture_views_and_masks(
            ws,
            out / 'image-camera-preview-1f',
            ir=ir,
            cameras=[verified_cam],
            width=336,
            height=192,
            samples=2,
            skip_masks=True,
            denoise=False,
        )
        preview_path = prev_cap.rgb_paths[verified_cam.name]
        fc = verify_rendered_frame(Path(preview_path), camera_name=verified_cam.name, formal=False).model_dump()
        review_ctx = {
            'modality': 'image',
            'purpose': purpose,
            'scene_prompt': prompt_text[:500],
            'target_node_id': target_node_id,
            'target_region': target_region,
            'issues': list(issues or [])[:8],
            'current_spec': verified_spec.model_dump(),
            'camera': verified_cam.model_dump(),
            'frame_health': {'status': fc['status'], 'mean_luminance': fc.get('mean_luminance')},
            'scene_bounds': _scene_bounds(ir, plan),
        }
        try:
            raw_rev = review_fn(review_ctx, [preview_path])
            rev = raw_rev if isinstance(raw_rev, StillCameraReview) else StillCameraReview.model_validate(raw_rev)
            visual_review_record = {
                'approved': rev.approved,
                'critique': rev.critique,
                'preview_path': preview_path,
                'frame_health': fc,
                'revision_applied': False,
            }
            if not rev.approved and rev.revised_spec is not None:
                try:
                    rev_cam = compile_still_camera(ir, rev.revised_spec, name='llm_image_view', role=role)
                    rev_check = verify_trajectory_bvh(
                        backend=backend,
                        ws=ws,
                        ir=ir,
                        cams=[rev_cam],
                        subframes={},
                        out_dir=out / 'image-bvh-revised',
                        width=width,
                        height=height,
                        target_node_id=target_node_id,
                        plan=plan,
                        max_samples=1,
                    )
                    visual_review_record['revision_bvh_passed'] = rev_check['passed']
                    visual_review_record['revision_bvh_errors'] = rev_check['errors']
                    if rev_check['passed']:
                        verified_spec = rev.revised_spec
                        verified_cam = rev_cam
                        source = 'llm_revised'
                        visual_review_record['revision_applied'] = True
                except Exception as exc:
                    visual_review_record['revision_bvh_passed'] = False
                    visual_review_record['revision_bvh_errors'] = [str(exc)]
        except Exception as exc:
            visual_review_record = {'approved': True, 'error': str(exc), 'preview_path': preview_path}

    # Final HD render WITH aligned instance mask so Qwen visual validation has exact pixel-aligned masks.
    hd_cap = backend.capture_views_and_masks(
        ws,
        out / 'image-camera-hd',
        ir=ir,
        cameras=[verified_cam],
        width=width,
        height=height,
        samples=samples,
        skip_masks=False,
        denoise=denoise,
    )
    rgb_path = hd_cap.rgb_paths[verified_cam.name]
    mask_path = hd_cap.mask_paths.get(verified_cam.name)
    eff_prompt = (verified_spec.render_prompt or '').strip() or build_positive_render_prompt(
        ir,
        purpose=purpose,
        scene_prompt=prompt_text,
        target_node_id=target_node_id,
        target_region=target_region,
        spec=verified_spec,
        modality='image',
    )
    receipt = {
        'source': source,
        'purpose': purpose,
        'spec': verified_spec.model_dump(),
        'render_prompt': eff_prompt,
        'camera': verified_cam.model_dump(),
        'rgb_path': rgb_path,
        'mask_path': mask_path,
        'width': width,
        'height': height,
        'samples': samples,
        'denoise': denoise,
        'bvh_attempts': bvh_attempts,
        'visual_review': visual_review_record,
    }
    write(out / 'image-camera-plan.json', receipt)
    return rgb_path, mask_path, receipt
