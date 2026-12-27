"""Closed-loop visual review and revision of overview cameras for P5 (frozen at coarse stage)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from pydantic import Field

from ..backends.base import CameraSpec, CaptureBundle, build_inspection_cameras
from ..contracts import Strict
from ..workspace import Failure, read, write
from .evidence import _apply_post_render_gate, _recompute_row
from .inspector import verify_rendered_frame
from .p4_views import compact


class ViewVerdict(Strict):
    name: str
    qualified: bool
    issue: str = Field(default='', max_length=300)


class OverviewCameraUpdate(Strict):
    name: str
    position: list[float] = Field(min_length=3, max_length=3)
    target: list[float] = Field(min_length=3, max_length=3)
    fov: float = Field(default=50.0, ge=24.0, le=85.0)
    reason: str = Field(min_length=1, max_length=300)


class OverviewReview(Strict):
    approved: bool
    verdicts: list[ViewVerdict] = Field(default_factory=list, max_length=8)
    updates: list[OverviewCameraUpdate] = Field(default_factory=list, max_length=4)
    summary: str = Field(min_length=1, max_length=500)


def _core_ids(ir) -> set[str]:
    core = {n.id for n in ir.nodes if n.authoring_mode != 'group' and n.layer != 'background'}
    if core:
        return core
    return {n.id for n in ir.nodes if n.authoring_mode != 'group'}


def _core_visible_count(coverage: dict[str, dict], core_ids: set[str], view_names: set[str]) -> int:
    return sum(
        1
        for nid in core_ids
        if any((coverage.get(nid, {}).get('per_view', {}).get(v, 0) >= 64) for v in view_names)
    )


def _view_coverage_summary(coverage: dict[str, dict], core_ids: set[str], cameras: list[CameraSpec]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for cam in cameras:
        vis_core = [nid for nid in core_ids if coverage.get(nid, {}).get('per_view', {}).get(cam.name, 0) >= 64]
        total_px = sum(coverage.get(nid, {}).get('per_view', {}).get(cam.name, 0) for nid in core_ids)
        out[cam.name] = {
            'visible_core_nodes': len(vis_core),
            'total_core_nodes': len(core_ids),
            'core_pixels': int(total_px),
        }
    return out


def _replace_views(base_cap: CaptureBundle, updated_cap: CaptureBundle, replaced_names: set[str]) -> CaptureBundle:
    merged = base_cap.model_copy(deep=True)
    by_name = {c.name: c for c in updated_cap.cameras if c.name in replaced_names}
    merged.cameras = [by_name.get(c.name, c) for c in merged.cameras]
    for name in replaced_names:
        if name in updated_cap.rgb_paths:
            merged.rgb_paths[name] = updated_cap.rgb_paths[name]
        if name in updated_cap.mask_paths:
            merged.mask_paths[name] = updated_cap.mask_paths[name]
        if name in updated_cap.temporal:
            merged.temporal[name] = updated_cap.temporal[name]
    for nid, row in merged.coverage.items():
        upd = updated_cap.coverage.get(nid)
        if not upd:
            continue
        for name in replaced_names:
            row['per_view'][name] = upd['per_view'].get(name, 0)
        _recompute_row(row, 512)
        for comp_id, part in row.get('components', {}).items():
            upd_part = upd.get('components', {}).get(comp_id)
            if not upd_part:
                continue
            for name in replaced_names:
                part['per_view'][name] = upd_part['per_view'].get(name, 0)
            _recompute_row(part, 64)
    return merged


def qualify_overview_cameras(
    *,
    ir,
    plan,
    backend,
    ws: Path,
    out_dir: Path,
    brief: dict[str, Any],
    call,
    max_rounds: int = 3,
) -> tuple[list[CameraSpec], CaptureBundle, dict[str, Any]]:
    """Iteratively evaluate and revise overview cameras until qualified (or bounded rounds exhausted)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cameras = list(build_inspection_cameras(ir, interior=ir.interior)[1][:4])
    cap = backend.capture_views_and_masks(ws, out / 'round-0', ir=ir, cameras=cameras)
    _apply_post_render_gate(cap, post_checks=[])
    core_ids = _core_ids(ir)
    baseline_visible = _core_visible_count(cap.coverage, core_ids, {c.name for c in cameras})
    min_visible = max(1, int(math.floor(baseline_visible * 0.7))) if baseline_visible else 0

    history: list[dict[str, Any]] = []
    prior_failures: list[dict[str, Any]] = []
    previous = out / 'cameras.json'
    if previous.is_file():
        last = read(previous)
        if not last.get('qualified'):
            prior_failures = last.get('history', [])[-1:]
    qualified = False

    if call is not None:
        scene = compact(ir)
        regions = [r.model_dump() for r in plan.regions]
        # Each modification must have a subsequent review, including the last one.
        for rnd in range(1, max_rounds + 2):
            payload = {
                'round': rnd,
                'max_rounds': max_rounds + 1,
                'review_only': rnd > max_rounds,
                'validation_rule': 'Return exactly one verdict per view. Approval requires all views qualified and no updates.',
                'brief': {k: brief[k] for k in ('prompt', 'must_have') if brief and k in brief},
                'cameras': [c.model_dump() for c in cameras],
                'scene': scene,
                'regions': regions,
                'camera_graph': ir.camera_graph,
                'coverage': _view_coverage_summary(cap.coverage, core_ids, cameras),
                'prior_failures': prior_failures,
            }
            images = [cap.rgb_paths[c.name] for c in cameras if c.name in cap.rgb_paths]
            try:
                review = OverviewReview.model_validate(
                    call('p5_overview_camera', payload, OverviewReview, images, once=True)
                )
            except Failure as exc:
                if exc.code not in ('invalid_response', 'invalid_inspection'):
                    raise
                history.append({'round': rnd, 'error': str(exc)})
                break

            round_rec: dict[str, Any] = {
                'round': rnd,
                'approved': review.approved,
                'summary': review.summary,
                'verdicts': [v.model_dump() for v in review.verdicts],
                'requested_updates': [u.name for u in review.updates],
                'applied_updates': [],
                'rejected_updates': [],
            }
            names = {c.name for c in cameras}
            judged = {v.name for v in review.verdicts}
            rejected = {v.name for v in review.verdicts if not v.qualified}
            requested = [u.name for u in review.updates]
            coherent = (
                names == judged and len(names) == len(review.verdicts)
                and review.approved == (not rejected)
                and len(requested) == len(set(requested))
                and set(requested) <= rejected
                and all(c.name in cap.rgb_paths and
                    verify_rendered_frame(Path(cap.rgb_paths[c.name]), camera_name=c.name,
                        formal=False).status not in ('capture_failure', 'scene_defect')
                    for c in cameras if c.name not in rejected)
            )
            if not coherent:
                round_rec['error'] = 'Return one consistent verdict per rendered view and update failed views only.'
                prior_failures = [{'round': rnd, 'reason': round_rec['error']}]
                history.append(round_rec)
                continue
            if review.approved or not requested or rnd > max_rounds:
                qualified = review.approved
                history.append(round_rec)
                break

            cam_map = {c.name: c for c in cameras}
            proposals: list[CameraSpec] = []
            prior_failures = []
            seen: set[str] = set()
            for upd in review.updates:
                if upd.name not in cam_map or upd.name in seen:
                    continue
                seen.add(upd.name)
                dist = math.dist(upd.position, upd.target)
                if not (0.5 <= dist <= 500.0):
                    msg = f'invalid distance {dist:.2f}m'
                    round_rec['rejected_updates'].append({'name': upd.name, 'reason': msg})
                    prior_failures.append({'round': rnd, 'name': upd.name, 'reason': msg})
                    continue
                proposals.append(
                    cam_map[upd.name].model_copy(
                        update={
                            'position': [round(float(x), 3) for x in upd.position],
                            'target': [round(float(x), 3) for x in upd.target],
                            'fov': round(float(upd.fov), 2),
                        }
                    )
                )

            if proposals and hasattr(backend, 'precheck_cameras'):
                pc = backend.precheck_cameras(
                    ws,
                    out / f'round-{rnd}/precheck',
                    ir=ir,
                    camera_specs=[dict(c.model_dump(), formal=False, clip_start=0.1) for c in proposals],
                    check_near_occlusion=True,
                    interior=ir.interior,
                )
                by_pc = {r['name']: r for r in pc.get('results', [])}
                valid_props: list[CameraSpec] = []
                for c in proposals:
                    row = by_pc.get(c.name, {})
                    if row.get('status') == 'valid':
                        valid_props.append(c)
                    else:
                        reason = ', '.join(row.get('reasons') or [str(row.get('status', 'invalid'))])
                        round_rec['rejected_updates'].append({'name': c.name, 'reason': f'precheck:{reason}'})
                        prior_failures.append({'round': rnd, 'name': c.name, 'reason': f'precheck:{reason}'})
                proposals = valid_props

            if proposals:
                try:
                    upd_cap = backend.capture_views_and_masks(
                        ws, out / f'round-{rnd}/views', ir=ir, cameras=proposals
                    )
                except Failure as exc:
                    if exc.code != 'invalid_capture':
                        raise
                    for c in proposals:
                        round_rec['rejected_updates'].append({'name': c.name, 'reason': str(exc)})
                        prior_failures.append({'round': rnd, 'name': c.name, 'reason': str(exc)})
                    history.append(round_rec)
                    continue

                good_names: set[str] = set()
                for c in proposals:
                    rgb = upd_cap.rgb_paths.get(c.name)
                    chk = verify_rendered_frame(Path(rgb), camera_name=c.name, formal=False) if rgb else None
                    if chk is None or chk.status in ('capture_failure', 'scene_defect'):
                        reason = f'frame:{chk.status if chk else "missing"}'
                        round_rec['rejected_updates'].append({'name': c.name, 'reason': reason})
                        prior_failures.append({'round': rnd, 'name': c.name, 'reason': reason})
                    else:
                        good_names.add(c.name)

                if good_names:
                    candidate_cap = _replace_views(cap, upd_cap, good_names)
                    cand_vis = _core_visible_count(candidate_cap.coverage, core_ids, {c.name for c in cameras})
                    if cand_vis < min_visible:
                        reason = f'core_visibility_drop:{cand_vis}<{min_visible}'
                        for n in sorted(good_names):
                            round_rec['rejected_updates'].append({'name': n, 'reason': reason})
                            prior_failures.append({'round': rnd, 'name': n, 'reason': reason})
                    else:
                        upd_by_name = {c.name: c for c in proposals if c.name in good_names}
                        cameras = [upd_by_name.get(c.name, c) for c in cameras]
                        cap = candidate_cap
                        round_rec['applied_updates'] = sorted(good_names)

            history.append(round_rec)

    report = {
        'qualified': qualified,
        'rounds': len(history),
        'baseline_core_visible': baseline_visible,
        'final_core_visible': _core_visible_count(cap.coverage, core_ids, {c.name for c in cameras}),
        'cameras': [c.model_dump() for c in cameras],
        'history': history,
    }
    write(out / 'cameras.json', report)
    return cameras, cap, report
