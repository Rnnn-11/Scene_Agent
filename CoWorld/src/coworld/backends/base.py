"""Symmetric 6-method SceneBackend protocol and shared camera/coverage helpers for Blender."""

import math
from pathlib import Path
from typing import Literal, Protocol

from pydantic import Field

from ..contracts import Strict
from ..world.ir import WorldIR


class CameraSpec(Strict):
    """Engine-agnostic camera pose in CoWorld +Y-up metres."""

    name: str = Field(pattern=r'^[A-Za-z0-9_-]{1,96}$')
    track: int | None = None
    frame: int = Field(default=1, ge=1)
    position: list[float] = Field(min_length=3, max_length=3)
    target: list[float] = Field(min_length=3, max_length=3)
    fov: float = Field(default=50.0, gt=10.0, lt=140.0)
    role: Literal[
        'overview', 'region', 'interior_ring', 'hero_front', 'hero_back', 'hero_side', 'hero_top'
    ] = 'overview'


class CompileResult(Strict):
    backend: Literal['blender']
    compiled_prototypes: dict[str, str]  # prototype_id -> relative source path
    source_hashes: dict[str, str]  # prototype_id -> sha256
    shared_library: str


class AssembleResult(Strict):
    backend: Literal['blender']
    workspace: str
    entrypoint: str
    mounted_nodes: list[str]
    prototype_refs: dict[str, dict[str, str]]  # proto_id -> {source_ref, source_sha256}
    ir_sha256: str


class GateResult(Strict):
    backend: Literal['blender']
    passed: bool
    checks: dict[str, dict]
    l4_mesh_check: dict = Field(default_factory=lambda: {'status': 'unverified', 'conflicts': []})
    errors: list[str] = Field(default_factory=list)


class CaptureBundle(Strict):
    backend: Literal['blender']
    capture_mode: Literal['exterior', 'interior_ring', 'hero_multiview']
    cameras: list[CameraSpec]
    rgb_paths: dict[str, str] = Field(default_factory=dict)
    mask_paths: dict[str, str] = Field(default_factory=dict)
    coverage: dict[str, dict] = Field(default_factory=dict)  # node_id -> {pixels, views, coverage_ratio}
    temporal: dict = Field(default_factory=dict)
    out_dir: str


class DeliverableManifest(Strict):
    backend: Literal['blender']
    status: Literal['reopened', 'failed']
    deliverable_dir: str
    primary_file: str
    artifacts: list[str] = Field(default_factory=list)
    hashes: dict[str, str] = Field(default_factory=dict)
    unverified: list[str] = Field(default_factory=list)


class SceneBackend(Protocol):
    """Symmetric 6-method contract implemented identically by BlenderNativeBackend."""

    backend: Literal['blender']

    def render_proxy(self, ir: WorldIR, plan, out_dir: Path, *, cameras=None) -> dict: ...

    def compile_parametric(self, ir: WorldIR, plan, workspace: Path) -> CompileResult: ...

    def assemble(
        self,
        ir: WorldIR,
        plan,
        workspace: Path,
        custom_sources: dict[str, str] | None = None,
    ) -> AssembleResult: ...

    def validate_gates(
        self, workspace: Path, out_dir: Path, *, ir: WorldIR | None = None
    ) -> GateResult: ...

    def capture_views_and_masks(
        self,
        workspace: Path,
        out_dir: Path,
        *,
        ir: WorldIR | None = None,
        cameras: list[CameraSpec] | None = None,
        interior: bool = False,
        hero_target: str | None = None,
    ) -> CaptureBundle: ...

    def export_deliverable(self, workspace: Path, out_dir: Path) -> DeliverableManifest: ...


def build_inspection_cameras(
    ir: WorldIR,
    *,
    interior: bool = False,
    hero_target: str | None = None,
    legacy_bounds: bool = False,
) -> tuple[Literal['exterior', 'interior_ring', 'hero_multiview'], list[CameraSpec]]:
    """Generate scene-agnostic camera rigs for Hero 4-view, indoor ring-capture, or exterior multi-view."""
    leaves = [n for n in ir.nodes if n.authoring_mode != 'group']
    if hero_target is not None:
        matches = [n for n in leaves if n.id == hero_target or n.prototype_id == hero_target]
        if matches:
            node = next((n for n in matches if n.id == hero_target), matches[0])
            cx, cy, cz = node.base[0], node.base[1] + node.effective_size()[1] * 0.5, node.base[2]
            span = max(node.effective_size())
            dist = max(0.15, span * 1.8)
            rad = math.radians(node.yaw)
            fx, fz = math.sin(rad), math.cos(rad)
            rx, rz = math.cos(rad), -math.sin(rad)
            return 'hero_multiview', [
                CameraSpec(
                    name='hero_front',
                    position=[cx + fx * dist, cy + span * 0.2, cz + fz * dist],
                    target=[cx, cy, cz],
                    fov=45.0,
                    role='hero_front',
                ),
                CameraSpec(
                    name='hero_back',
                    position=[cx - fx * dist, cy + span * 0.2, cz - fz * dist],
                    target=[cx, cy, cz],
                    fov=45.0,
                    role='hero_back',
                ),
                CameraSpec(
                    name='hero_side',
                    position=[cx + rx * dist, cy + span * 0.2, cz + rz * dist],
                    target=[cx, cy, cz],
                    fov=45.0,
                    role='hero_side',
                ),
                CameraSpec(
                    name='hero_top',
                    position=[cx + fx * 0.3, cy + dist * 1.15, cz + fz * 0.3],
                    target=[cx, cy, cz],
                    fov=50.0,
                    role='hero_top',
                ),
            ]

    if not leaves:
        return 'exterior', [
            CameraSpec(
                name='overview_0', position=[10.0, 8.0, 10.0], target=[0.0, 1.0, 0.0], role='overview'
            )
        ]

    def limits(nodes, axis):
        return [
            n.base[axis] + side * max(n.effective_size()[0], n.effective_size()[2]) / 2
            for n in nodes
            for side in (-1, 1)
        ]

    # Exclude oversized outer background/terrain shells when framing exterior overviews so
    # distant hills or horizon skirts do not push overview cameras hundreds of metres away.
    non_bg = [n for n in leaves if n.layer != 'background']
    frame_leaves = leaves if legacy_bounds else (non_bg or leaves)
    xs = limits(frame_leaves, 0)
    ys = [n.base[1] + n.effective_size()[1] for n in frame_leaves]
    y_mins = [n.base[1] for n in frame_leaves]
    zs = limits(frame_leaves, 2)
    cx = (min(xs) + max(xs)) / 2.0
    cz = (min(zs) + max(zs)) / 2.0
    cy = (min(y_mins) + max(ys)) / 2.0
    radius = max(3.0, math.hypot(max(xs) - min(xs), max(zs) - min(zs)) * 0.5)

    if interior or ir.interior:
        # Interior 360-degree ring capture positioned safely INSIDE the enclosure away from outer walls.
        inner_r = max(0.8, min(radius * 0.45, 2.8))
        eye_y = min(y_mins) + max(1.3, min(1.7, (max(ys) - min(y_mins)) * 0.55))
        cams = []
        for idx, deg in enumerate((0, 90, 180, 270)):
            a = math.radians(deg)
            px, pz = cx + inner_r * math.cos(a), cz + inner_r * math.sin(a)
            # Look outward from inner ring across center toward opposite wall/furniture.
            tx, tz = cx - inner_r * 1.4 * math.cos(a), cz - inner_r * 1.4 * math.sin(a)
            cams.append(
                CameraSpec(
                    name=f'interior_ring_{idx}',
                    position=[round(px, 3), round(eye_y, 3), round(pz, 3)],
                    target=[round(tx, 3), round(eye_y - 0.25, 3), round(tz, 3)],
                    fov=62.0,
                    role='interior_ring',
                )
            )
        return 'interior_ring', cams

    # If a wide thin ground/water slab dominates `frame_leaves` while taller vertical structures
    # define the focal district, anchor framing to the focal structures so the town isn't tiny.
    focal_leaves = [
        n
        for n in frame_leaves
        if max(n.effective_size()[0], n.effective_size()[2]) / max(n.effective_size()[1], 0.1) < 12.0
    ]
    if not legacy_bounds and focal_leaves and len(focal_leaves) < len(frame_leaves):
        fxs, fzs = limits(focal_leaves, 0), limits(focal_leaves, 2)
        fys = [n.base[1] + n.effective_size()[1] for n in focal_leaves]
        fy_mins = [n.base[1] for n in focal_leaves]
        focal_radius = max(3.0, math.hypot(max(fxs) - min(fxs), max(fzs) - min(fzs)) * 0.5)
        if focal_radius < radius * 0.85:
            cx = (min(fxs) + max(fxs)) / 2.0
            cz = (min(fzs) + max(fzs)) / 2.0
            cy = (min(fy_mins) + max(fys)) / 2.0
            radius = focal_radius
            ys, y_mins = fys, fy_mins

    dist = max(8.0, radius * 2.2, (max(ys) - min(y_mins)) * 1.65)
    elev = max(max(ys) + 1.0, cy + dist * 0.33)
    cams = [
        CameraSpec(
            name='overview_main',
            position=[round(cx, 3), round(elev, 3), round(cz + dist, 3)],
            target=[round(cx, 3), round(cy, 3), round(cz, 3)],
            role='overview',
        ),
        CameraSpec(
            name='overview_opposite',
            position=[round(cx, 3), round(elev, 3), round(cz - dist, 3)],
            target=[round(cx, 3), round(cy, 3), round(cz, 3)],
            role='overview',
        ),
        CameraSpec(
            name='overview_side',
            position=[round(cx + dist, 3), round(elev, 3), round(cz, 3)],
            target=[round(cx, 3), round(cy, 3), round(cz, 3)],
            role='overview',
        ),
        CameraSpec(
            name='overview_top',
            position=[round(cx, 3), round(max(ys) + dist * 1.4, 3), round(cz + 0.5, 3)],
            target=[round(cx, 3), round(min(y_mins), 3), round(cz, 3)],
            role='overview',
        ),
    ]
    return 'exterior', cams


def hex_to_rgb01(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip('#')
    if len(h) != 6:
        return (0.7, 0.65, 0.6)
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)
