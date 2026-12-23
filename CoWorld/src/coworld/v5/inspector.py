"""Deterministic 0-LLM Inspector with proactive camera precheck and post-render verification.

Implements CoWorld V5.3.1 Section 7.1 & Section 8.4:
- Strictly zero LLM calls and zero generative reference calls.
- Evaluates formal/contract cameras (NEVER silently replaced; failure preserved faithfully)
  separately from auto focus/closeup candidate cameras (tested in deterministic order BEFORE
  invoking Cycles; invalid candidates skipped; all-exhausted marked UNVERIFIED).
- Handles 4 required edge cases: inside closed solid, valid near-surface closeup, hollow/concave
  target, and transparent/non-closed occluder (marked uncertain for cheap preview rather than
  silent rejection).
- Post-render verification catches black frames / severe underexposure / clipping after Cycles
  and separates capture_failure from scene_defect.
"""

import math
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import Field

from ..backends.base import CameraSpec
from ..contracts import Strict
from ..world.ir import WorldIR

PrecheckStatus = Literal['valid', 'invalid', 'uncertain']


class CameraPrecheckResult(Strict):
    name: str
    frame: int = 1
    formal: bool = False
    auto_replaceable: bool = True
    status: PrecheckStatus
    reasons: list[str] = Field(default_factory=list)
    target_node_id: str | None = None
    nearest_surface_m: float | None = None
    clip_start_m: float = 0.05
    in_frustum_ratio: float | None = None
    visible_ratio: float | None = None
    transparent_ratio: float | None = None
    projected_px: list[float] | None = None
    human_scale_clearance_warning: bool = False
    near_occlusion_ratio: float | None = None
    near_occluders: list[str] = Field(default_factory=list)
    foreground_occlusion_warning: bool = False


class PostRenderCheck(Strict):
    camera_name: str
    formal: bool
    mean_luminance: float
    p95_luminance: float
    black_fraction: float
    clipped_fraction: float
    status: Literal['ok', 'capture_failure', 'scene_defect', 'low_light_diagnostic']
    reasons: list[str] = Field(default_factory=list)


class FocusSelection(Strict):
    target_id: str
    status: Literal['selected', 'selected_uncertain_preview', 'unverified']
    selected_camera: CameraSpec | None = None
    selected_cameras: list[CameraSpec] = Field(default_factory=list)
    rejected_candidates: list[CameraPrecheckResult] = Field(default_factory=list)
    selected_precheck: CameraPrecheckResult | None = None
    cheap_preview_paths: dict[str, str] = Field(default_factory=dict)


class InspectorSummary(Strict):
    inspector_llm_calls: Literal[0] = 0
    formal_total: int = 0
    formal_failed: int = 0
    formal_failures: list[CameraPrecheckResult] = Field(default_factory=list)
    auto_candidates_tested: int = 0
    auto_intercepted_invalid: int = 0
    auto_uncertain_for_preview: int = 0
    auto_selected: int = 0
    unverified_targets: list[str] = Field(default_factory=list)
    post_render_checks: list[PostRenderCheck] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)


def generate_focus_candidates(
    ir: WorldIR,
    target_id: str,
    *,
    azimuths_deg: tuple[float, ...] = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0),
    elevation_scales: tuple[float, ...] = (0.25, 0.65, 1.15),
    distance_scales: tuple[float, ...] = (1.6, 2.4, 0.9),
) -> list[CameraSpec]:
    """Generate deterministic ordered focus/closeup candidates around a target leaf node."""
    leaves = [n for n in ir.nodes if n.authoring_mode != 'group']
    node = next((n for n in leaves if n.id == target_id), None)
    if node is None:
        node = next((n for n in leaves if n.prototype_id == target_id), None)
    if node is None:
        return []
    size = node.effective_size()
    cx, cy, cz = node.base[0], node.base[1] + size[1] * 0.5, node.base[2]
    span = max(size)
    base_yaw = math.radians(node.yaw)

    candidates: list[CameraSpec] = []
    idx = 0
    for d_scale in distance_scales:
        dist = max(0.18, span * d_scale)
        for elev_scale in elevation_scales:
            for az_deg in azimuths_deg:
                ang = base_yaw + math.radians(az_deg)
                px = cx + math.sin(ang) * dist
                pz = cz + math.cos(ang) * dist
                py = cy + span * elev_scale
                candidates.append(
                    CameraSpec(
                        name=f'focus_cand_{target_id}_{idx:02d}',
                        position=[round(px, 4), round(py, 4), round(pz, 4)],
                        target=[round(cx, 4), round(cy, 4), round(cz, 4)],
                        fov=48.0,
                        role='hero_front',
                    )
                )
                idx += 1
    return candidates


def verify_rendered_frame(
    image_path: Path,
    *,
    camera_name: str,
    formal: bool,
    dark_scene_expected: bool = False,
) -> PostRenderCheck:
    """Post-render luminance & integrity check; low luminance alone triggers diagnostic, not auto-fail on dark scenes."""
    with Image.open(image_path) as img:
        arr = np.asarray(img.convert('RGB'), dtype=np.float32) / 255.0
    lum = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    mean_l = float(lum.mean())
    p95_l = float(np.percentile(lum, 95))
    black_frac = float((lum < 0.01).mean())
    clipped_frac = float((lum > 0.99).mean())

    reasons: list[str] = []
    if mean_l < 0.01 and p95_l < 0.02:
        reasons.append('near_black_frame')
        status: Literal['ok', 'capture_failure', 'scene_defect', 'low_light_diagnostic'] = (
            'scene_defect' if formal else 'capture_failure'
        )
    elif clipped_frac > 0.35:
        reasons.append('severe_overexposure')
        status = 'scene_defect' if formal else 'capture_failure'
    elif mean_l < 0.08:
        reasons.append('low_luminance')
        status = 'low_light_diagnostic' if dark_scene_expected else ('scene_defect' if formal else 'low_light_diagnostic')
    else:
        status = 'ok'

    return PostRenderCheck(
        camera_name=camera_name,
        formal=formal,
        mean_luminance=round(mean_l, 5),
        p95_luminance=round(p95_l, 5),
        black_fraction=round(black_frac, 5),
        clipped_fraction=round(clipped_frac, 5),
        status=status,
        reasons=reasons,
    )


class DeterministicInspector:
    """Pure-script 0-LLM Inspector orchestrating proactive precheck, candidate selection, and post-render checks."""

    inspector_llm_calls: int = 0

    def __init__(self, backend):
        self.backend = backend

    def precheck_and_select(
        self,
        *,
        workspace: Path,
        out_dir: Path,
        ir: WorldIR,
        formal_cameras: list[CameraSpec] | None = None,
        auto_target_candidates: dict[str, list[CameraSpec]] | None = None,
        width: int = 256,
        height: int = 192,
        clip_start: float = 0.10,
        max_select_per_target: int = 1,
        screen_uncertain_with_preview: bool = True,
    ) -> tuple[list[CameraSpec], dict[str, FocusSelection], InspectorSummary]:
        """Screen formal & auto candidates via 2-phase lazy Blender BVH precheck BEFORE any Cycles render."""
        formal = list(formal_cameras or [])
        auto_map = dict(auto_target_candidates or {})

        # Phase 1: precheck all formal cameras + only the first primary slice per auto target.
        primary_k = max(int(max_select_per_target) + 1, 2)
        phase1_specs: list[dict] = []
        for cam in formal:
            phase1_specs.append(
                {
                    **cam.model_dump(),
                    'formal': True,
                    'target_node_id': None,
                    'clip_start': clip_start,
                }
            )
        for target_id, cands in auto_map.items():
            for cam in cands[:primary_k]:
                phase1_specs.append(
                    {
                        **cam.model_dump(),
                        'formal': False,
                        'target_node_id': target_id,
                        'clip_start': clip_start,
                    }
                )

        if not phase1_specs:
            return [], {}, InspectorSummary()

        raw = self.backend.precheck_cameras(
            workspace,
            out_dir / 'precheck',
            ir=ir,
            camera_specs=phase1_specs,
            width=width,
            height=height,
        )
        by_name = {
            row['name']: CameraPrecheckResult.model_validate(row)
            for row in raw['results']
        }
        timings = dict(raw.get('timings_ms') or {})

        # Phase 2: only precheck fallback candidates for targets that did not yet collect enough valid views.
        phase2_specs: list[dict] = []
        for target_id, cands in auto_map.items():
            if len(cands) <= primary_k:
                continue
            valid_so_far = sum(1 for cam in cands[:primary_k] if by_name[cam.name].status == 'valid')
            if valid_so_far >= max_select_per_target:
                continue
            for cam in cands[primary_k:]:
                phase2_specs.append(
                    {
                        **cam.model_dump(),
                        'formal': False,
                        'target_node_id': target_id,
                        'clip_start': clip_start,
                    }
                )
        if phase2_specs:
            raw2 = self.backend.precheck_cameras(
                workspace,
                out_dir / 'precheck-fallback',
                ir=ir,
                camera_specs=phase2_specs,
                width=width,
                height=height,
            )
            for row in raw2['results']:
                by_name[row['name']] = CameraPrecheckResult.model_validate(row)
            t2 = raw2.get('timings_ms') or {}
            for k in ('eval_ms', 'bvh_build_ms', 'total_ms'):
                if k in t2:
                    timings[k] = round(float(timings.get(k, 0.0)) + float(t2[k]), 3)
            raw = dict(raw, timings_ms=timings)

        formal_failures: list[CameraPrecheckResult] = []
        for cam in formal:
            res = by_name[cam.name]
            if res.status == 'invalid':
                formal_failures.append(res)

        selections: dict[str, FocusSelection] = {}
        accepted_auto: list[CameraSpec] = []
        intercepted = 0
        uncertain_used = 0
        unverified: list[str] = []
        total_auto_tested = 0

        for target_id, cands in auto_map.items():
            rejected: list[CameraPrecheckResult] = []
            valid_picks: list[tuple[CameraSpec, CameraPrecheckResult]] = []
            uncertain_picks: list[tuple[CameraSpec, CameraPrecheckResult]] = []
            for cam in cands:
                total_auto_tested += 1
                res = by_name[cam.name]
                if res.status == 'valid':
                    valid_picks.append((cam, res))
                    if len(valid_picks) >= max_select_per_target:
                        break
                elif res.status == 'uncertain':
                    uncertain_picks.append((cam, res))
                else:
                    intercepted += 1
                    rejected.append(res)

            if valid_picks:
                chosen_cams = [c for c, _ in valid_picks]
                accepted_auto.extend(chosen_cams)
                selections[target_id] = FocusSelection(
                    target_id=target_id,
                    status='selected',
                    selected_camera=chosen_cams[0],
                    selected_cameras=chosen_cams,
                    rejected_candidates=rejected,
                    selected_precheck=valid_picks[0][1],
                )
            elif uncertain_picks:
                chosen_slice = uncertain_picks[:max_select_per_target]
                chosen_cams = [c for c, _ in chosen_slice]
                preview_paths: dict[str, str] = {}
                if screen_uncertain_with_preview and hasattr(self.backend, 'render_geometry_preview'):
                    prev = self.backend.render_geometry_preview(
                        workspace,
                        out_dir / f'uncertain-preview-{target_id}',
                        ir=ir,
                        cameras=chosen_cams,
                        width=min(width, 160),
                        height=min(height, 120),
                    )
                    preview_paths = dict(prev.get('image_paths') or {})
                    # Filter out uncertain cameras whose cheap preview is entirely blank/black.
                    kept: list[tuple[CameraSpec, CameraPrecheckResult]] = []
                    for cam, res in chosen_slice:
                        p = preview_paths.get(cam.name)
                        if p and Path(p).is_file():
                            chk = verify_rendered_frame(Path(p), camera_name=cam.name, formal=False)
                            if chk.status == 'capture_failure':
                                intercepted += 1
                                rejected.append(res)
                                continue
                        kept.append((cam, res))
                    chosen_slice = kept
                    chosen_cams = [c for c, _ in chosen_slice]
                if chosen_slice:
                    uncertain_used += len(chosen_cams)
                    accepted_auto.extend(chosen_cams)
                    selections[target_id] = FocusSelection(
                        target_id=target_id,
                        status='selected_uncertain_preview',
                        selected_camera=chosen_cams[0],
                        selected_cameras=chosen_cams,
                        rejected_candidates=rejected,
                        selected_precheck=chosen_slice[0][1],
                        cheap_preview_paths=preview_paths,
                    )
                else:
                    unverified.append(target_id)
                    selections[target_id] = FocusSelection(
                        target_id=target_id,
                        status='unverified',
                        selected_camera=None,
                        selected_cameras=[],
                        rejected_candidates=rejected,
                        selected_precheck=None,
                        cheap_preview_paths=preview_paths,
                    )
            else:
                unverified.append(target_id)
                selections[target_id] = FocusSelection(
                    target_id=target_id,
                    status='unverified',
                    selected_camera=None,
                    selected_cameras=[],
                    rejected_candidates=rejected,
                    selected_precheck=None,
                )

        summary = InspectorSummary(
            inspector_llm_calls=0,
            formal_total=len(formal),
            formal_failed=len(formal_failures),
            formal_failures=formal_failures,
            auto_candidates_tested=total_auto_tested,
            auto_intercepted_invalid=intercepted,
            auto_uncertain_for_preview=uncertain_used,
            auto_selected=len(accepted_auto),
            unverified_targets=sorted(unverified),
            timings_ms=raw.get('timings_ms', {}),
        )
        return accepted_auto, selections, summary
