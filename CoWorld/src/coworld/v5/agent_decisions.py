"""LLM-driven S4 Lookdev tuning & Active Visual Query decision contracts (100% scene-general).

Keeps all physical safety bounds, interior invariants, protocol-locked exposure rules,
and ReferenceRouter budget/modality policies strictly enforced by the Harness.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from ..contracts import Strict
from ..world.ir import WorldIR
from ..world.lookdev import AtmosphereSpec, ColorManagementSpec, LightSpec, LookdevSnapshot, SkySpec


def _is_rgb(v: Any, lo: float = 0.0, hi: float = 2.0) -> bool:
    return (
        isinstance(v, list)
        and len(v) == 3
        and all(
            isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(c) and lo <= c <= hi
            for c in v
        )
    )


def _is_rgba(v: Any, lo: float = 0.0, hi: float = 2.0) -> bool:
    return (
        isinstance(v, list)
        and len(v) == 4
        and all(
            isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(c) and lo <= c <= hi
            for c in v
        )
    )


class LookdevAdjustment(Strict):
    """Bounded physical lighting, sky, exposure, and outdoor atmosphere tuning proposed by LLM at S4."""

    rationale: str = Field(min_length=1, max_length=600)
    keep_current: bool = False
    lighting_intent: str | None = Field(default=None, max_length=300)

    # Primary directional sun/key light controls.
    sun_color_rgb: list[float] | None = None
    sun_energy: float | None = Field(default=None, ge=0.2, le=12.0)
    sun_elevation_deg: float | None = Field(default=None, ge=5.0, le=85.0)
    sun_azimuth_deg: float | None = Field(default=None, ge=-180.0, le=180.0)
    sun_angle_deg: float | None = Field(default=None, ge=0.3, le=12.0)

    # Sky / background controls (interior scenes always stay 'solid' with no outdoor haze).
    sky_mode: Literal['solid', 'gradient'] | None = None
    sky_zenith_rgba: list[float] | None = None
    sky_horizon_rgba: list[float] | None = None
    sky_strength: float | None = Field(default=None, ge=0.1, le=4.0)

    # Color management controls.
    view_transform: Literal['Filmic', 'AgX', 'Standard'] | None = None
    exposure: float | None = Field(default=None, ge=-2.5, le=2.5)

    # Outdoor aerial perspective / mist controls (strictly disabled for interiors).
    atmosphere_enabled: bool | None = None
    atmosphere_density: float | None = Field(default=None, ge=0.0, le=0.015)
    atmosphere_color_rgb: list[float] | None = None
    atmosphere_horizon_haze: float | None = Field(default=None, ge=0.0, le=0.85)

    @model_validator(mode='after')
    def _validate_colors(self):
        if self.sun_color_rgb is not None and not _is_rgb(self.sun_color_rgb, 0.0, 2.0):
            raise ValueError('sun_color_rgb must be 3 finite floats in [0, 2]')
        if self.sky_zenith_rgba is not None and not _is_rgba(self.sky_zenith_rgba, 0.0, 2.0):
            raise ValueError('sky_zenith_rgba must be 4 finite floats in [0, 2]')
        if self.sky_horizon_rgba is not None and not _is_rgba(self.sky_horizon_rgba, 0.0, 2.0):
            raise ValueError('sky_horizon_rgba must be 4 finite floats in [0, 2]')
        if self.atmosphere_color_rgb is not None and not _is_rgb(self.atmosphere_color_rgb, 0.0, 2.0):
            raise ValueError('atmosphere_color_rgb must be 3 finite floats in [0, 2]')
        return self


def apply_lookdev_adjustment(trial: LookdevSnapshot, adj: LookdevAdjustment) -> LookdevSnapshot:
    """Apply a validated LookdevAdjustment onto an S3 trial LookdevSnapshot without breaking invariants."""
    if adj.keep_current:
        return trial

    # A proposed correction may change the atmosphere and exposure, but
    # previously specified physical angles remain tied to the scene plan.
    locked = trial.shared_state.get('declared_sun_angles') or {}
    if locked and not trial.interior:
        adj = adj.model_copy(update={
            key: None for key in ('sun_elevation_deg', 'sun_azimuth_deg', 'sun_angle_deg')
            if key in locked
        })

    # 1. Primary light update.
    lights = [LightSpec.model_validate(l.model_dump()) for l in trial.lights]
    primary_idx = next((i for i, l in enumerate(lights) if l.role == 'primary'), 0)
    p = lights[primary_idx]
    p_updates: dict[str, Any] = {}
    if adj.sun_color_rgb is not None:
        p_updates['color_rgb'] = [round(float(c), 4) for c in adj.sun_color_rgb]
    if adj.sun_energy is not None:
        p_updates['energy'] = round(float(adj.sun_energy), 4)
    if adj.sun_angle_deg is not None:
        p_updates['angle_deg'] = round(float(adj.sun_angle_deg), 4)
    rot = list(p.rotation_euler)
    if adj.sun_elevation_deg is not None:
        # In Blender SUN lights point along -Z at rot=(0,0,0), so rot_x = 90 - elevation_deg.
        rot[0] = math.radians(90.0 - float(adj.sun_elevation_deg))
        rot[1] = 0.0  # residual Y tilt also changes the altitude of local +Z
    if adj.sun_azimuth_deg is not None:
        rot[2] = round(math.radians(float(adj.sun_azimuth_deg)), 4)
    if rot != list(p.rotation_euler):
        p_updates['rotation_euler'] = rot
    if p_updates:
        lights[primary_idx] = p.model_copy(update=p_updates)

    # 2. Sky update (interiors strictly remain 'solid').
    sky_updates: dict[str, Any] = {}
    if trial.interior:
        sky_updates['mode'] = 'solid'
        sky_updates['horizon_rgba'] = None
    elif adj.sky_mode is not None:
        sky_updates['mode'] = adj.sky_mode
    if adj.sky_zenith_rgba is not None:
        sky_updates['color_rgba'] = [round(float(c), 4) for c in adj.sky_zenith_rgba]
    if not trial.interior and adj.sky_horizon_rgba is not None:
        sky_updates['horizon_rgba'] = [round(float(c), 4) for c in adj.sky_horizon_rgba]
        if (adj.sky_mode or trial.sky.mode) == 'solid':
            sky_updates['mode'] = 'gradient'
    if adj.sky_strength is not None:
        sky_updates['strength'] = round(float(adj.sky_strength), 4)
    if not trial.interior and adj.sun_elevation_deg is not None:
        sky_updates['sun_elevation_deg'] = round(float(adj.sun_elevation_deg), 2)
    if not trial.interior and adj.sun_azimuth_deg is not None:
        sky_updates['sun_rotation_deg'] = round(float(adj.sun_azimuth_deg), 2)
    new_sky = trial.sky.model_copy(update=sky_updates) if sky_updates else trial.sky

    # 3. Color management (respect protocol_locked exposure).
    cm_updates: dict[str, Any] = {}
    if adj.view_transform is not None:
        cm_updates['view_transform'] = adj.view_transform
    if adj.exposure is not None and not trial.color_management.protocol_locked:
        cm_updates['exposure'] = round(float(adj.exposure), 4)
    new_cm = trial.color_management.model_copy(update=cm_updates) if cm_updates else trial.color_management

    # 4. Outdoor atmosphere (strictly disabled when interior=True).
    new_atmo: AtmosphereSpec | None = trial.atmosphere
    if trial.interior:
        new_atmo = None
    elif any(
        v is not None
        for v in (adj.atmosphere_enabled, adj.atmosphere_density, adj.atmosphere_color_rgb, adj.atmosphere_horizon_haze)
    ):
        base_atmo = trial.atmosphere or AtmosphereSpec(enabled=True, density=0.0022, horizon_haze=0.4)
        atmo_updates: dict[str, Any] = {}
        if adj.atmosphere_enabled is not None:
            atmo_updates['enabled'] = bool(adj.atmosphere_enabled)
        if adj.atmosphere_density is not None:
            atmo_updates['density'] = round(float(adj.atmosphere_density), 5)
            if adj.atmosphere_enabled is None and adj.atmosphere_density > 0.0:
                atmo_updates['enabled'] = True
        if adj.atmosphere_color_rgb is not None:
            atmo_updates['color_rgb'] = [round(float(c), 4) for c in adj.atmosphere_color_rgb]
        if adj.atmosphere_horizon_haze is not None:
            atmo_updates['horizon_haze'] = round(float(adj.atmosphere_horizon_haze), 4)
        new_atmo = base_atmo.model_copy(update=atmo_updates)

    updates: dict[str, Any] = {
        'lights': lights,
        'sky': new_sky,
        'color_management': new_cm,
        'atmosphere': new_atmo,
    }
    if adj.lighting_intent and adj.lighting_intent.strip():
        updates['lighting_intent'] = adj.lighting_intent.strip()

    revised = trial.revise(**updates)
    return revised


def build_lookdev_context(
    *,
    ir: WorldIR,
    trial: LookdevSnapshot,
    view_checks: dict[str, dict],
    coarse_views: dict[str, str] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Build compact visual + numeric context for S4 Lookdev LLM tuning."""
    attached_names: list[str] = []
    attached_paths: list[str] = []
    if coarse_views:
        # Prefer formal authored shots + primary overview (up to 4 views).
        ordered = sorted(
            coarse_views.items(),
            key=lambda kv: (0 if kv[0].startswith(('overview', 'shot_')) else 1, kv[0]),
        )
        for name, p in ordered[:4]:
            if p and Path(p).is_file():
                attached_names.append(name)
                attached_paths.append(str(p))

    style_info = None
    if ir.style_bible is not None:
        style_info = {
            'lighting': getattr(ir.style_bible, 'lighting', None),
            'weather': getattr(ir.style_bible, 'weather', None),
            'architecture_language': getattr(ir.style_bible, 'architecture_language', None),
            'color_palette': getattr(ir.style_bible, 'color_palette', None),
            'material_palette': getattr(ir.style_bible, 'material_palette', None),
            'age_and_weathering': getattr(ir.style_bible, 'age_and_weathering', None),
        }

    frame_stats = [
        {
            'view': name,
            'status': v.get('status'),
            'mean_luminance': round(float(v.get('mean_luminance', 0.0)), 4),
            'p95_luminance': round(float(v.get('p95_luminance', 0.0)), 4),
            'black_fraction': round(float(v.get('black_fraction', 0.0)), 4),
            'clipped_fraction': round(float(v.get('clipped_fraction', 0.0)), 4),
        }
        for name, v in sorted(view_checks.items())[:12]
    ]
    ctx = {
        'scene_style': ir.style,
        'interior': bool(ir.interior),
        'style_bible': style_info,
        'current_lookdev': trial.model_dump(),
        'declared_sun': ir.environment.get('sun'),
        'protocol_locked_exposure': bool(trial.color_management.protocol_locked),
        'attached_views': attached_names,
        'frame_luminance_stats': frame_stats,
    }
    return ctx, attached_paths


class ActiveQueryDecision(Strict):
    """LLM autonomous decision on whether to trigger a generative visual query and which modality to use."""

    action: Literal['skip_code_only', 'query_image', 'query_video']
    rationale: str = Field(min_length=1, max_length=600)
    question: str = Field(default='', max_length=400)
    unknowns: list[str] = Field(default_factory=list, max_length=6)
    requested_views: list[str] = Field(default_factory=list, max_length=4)

    @model_validator(mode='after')
    def _check_query_fields(self):
        if self.action != 'skip_code_only' and not self.question.strip():
            raise ValueError('question is required when action is query_image or query_video')
        return self


def resolve_active_query_modality(
    decision: ActiveQueryDecision,
    *,
    allow_image: bool,
    allow_video: bool,
) -> Literal['image', 'video'] | None:
    """Enforce ReferenceRouter policy bounds on an LLM ActiveQueryDecision."""
    if decision.action == 'skip_code_only':
        return None
    if decision.action == 'query_video':
        if allow_video:
            return 'video'
        return 'image' if allow_image else None
    if decision.action == 'query_image':
        if allow_image:
            return 'image'
        return 'video' if allow_video else None
    return None


def build_active_query_context(
    *,
    ir: WorldIR,
    target_id: str,
    stage: str,
    issues: list[str],
    score: float | None,
    target_score: float,
    allow_image: bool,
    allow_video: bool,
    remaining_image_budget: int | None = None,
    remaining_video_budget: int | None = None,
    wm1_coverage_summary: dict[str, Any] | None = None,
    source_image_ref: str | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Build compact decision context for LLM active-query gating & modality selection."""
    node = next((n for n in ir.nodes if n.prototype_id == target_id or n.id == target_id), None)
    protos = ir.prototype_map()
    proto = protos.get(node.prototype_id) if (node and node.prototype_id) else protos.get(target_id)
    imgs = [str(source_image_ref)] if (source_image_ref and Path(source_image_ref).is_file()) else []
    ctx = {
        'stage': stage,
        'target_id': target_id,
        'target_node_id': node.id if node else None,
        'target_region': node.region if node else None,
        'target_category': proto.category if proto else None,
        'target_brief': (proto.brief if proto else (node.brief if node else ''))[:300],
        'target_is_moving': bool(node and any(t.get('node_id') == node.id for t in ir.motion_graph)),
        'current_score': round(float(score), 4) if score is not None else None,
        'target_score': float(target_score),
        'unresolved_issues': list(issues)[:8],
        'allowed_modalities': {
            'image': bool(allow_image),
            'video': bool(allow_video),
        },
        'remaining_budget': {
            'image': remaining_image_budget,
            'video': remaining_video_budget,
        },
        'wm1_coverage_summary': wm1_coverage_summary,
        'has_attached_target_view': bool(imgs),
    }
    return ctx, imgs
