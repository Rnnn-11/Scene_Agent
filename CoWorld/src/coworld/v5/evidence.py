"""Reopened scene evidence. Model responses never supply mask measurements."""

import inspect as py_inspect
import json
import math
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image
from pydantic import BaseModel, Field, ValidationError

from ..performance import worker_limit
from ..backends import build_inspection_cameras
from ..contracts import Strict
from ..optimization import QualityEntry, QualityMap
from ..optimization.hero_refine import anonymous_views
from ..workspace import Failure, canonical, digest, filehash, read, write
from .inspector import DeterministicInspector, generate_focus_candidates, verify_rendered_frame


def _merge(row, extra, threshold):
    row['per_view'].update(extra['per_view'])
    values = row['per_view'].values()
    row.update(
        pixels=sum(values),
        views=sum(p > 0 for p in values),
        verified_views=sum(p >= threshold for p in values),
        status='verified' if max(values) >= threshold else 'unverified',
    )


def _recompute_row(row, threshold):
    values = row['per_view'].values()
    row.update(
        pixels=sum(values),
        views=sum(p > 0 for p in values),
        verified_views=sum(p >= threshold for p in values),
        status='verified' if (values and max(values) >= threshold) else 'unverified',
    )


def _apply_post_render_gate(cap, *, post_checks: list[dict], dark_scene_expected: bool = False):
    """Run verify_rendered_frame on every captured RGB frame and exclude black/blown auto frames from verified coverage."""
    invalid_auto_views: set[str] = set()
    for cam in cap.cameras:
        rgb_path = cap.rgb_paths.get(cam.name)
        if not rgb_path or not Path(rgb_path).is_file():
            continue
        is_formal = cam.track is not None or cam.name.startswith('shot_')
        chk = verify_rendered_frame(
            Path(rgb_path),
            camera_name=cam.name,
            formal=is_formal,
            dark_scene_expected=dark_scene_expected,
        )
        post_checks.append(chk.model_dump())
        if not is_formal and chk.status == 'capture_failure':
            invalid_auto_views.add(cam.name)

    if invalid_auto_views:
        for row in cap.coverage.values():
            for vname in invalid_auto_views:
                if vname in row.get('per_view', {}):
                    row['per_view'][vname] = 0
            _recompute_row(row, 512)
            for part in row.get('components', {}).values():
                for vname in invalid_auto_views:
                    if vname in part.get('per_view', {}):
                        part['per_view'][vname] = 0
                _recompute_row(part, 64)
    return invalid_auto_views


def inspect_views(
    backend,
    ws,
    out,
    ir,
    cfg,
    *,
    view_offset=0,
    clip_start: float = 0.10,
    overview_cameras=None,
    denoise: bool = False,
    samples: int | None = None,
    focus_samples: int | None = None,
):
    cap_params = py_inspect.signature(backend.capture_views_and_masks).parameters

    def capture(folder, **kwargs):
        for attempt in range(cfg.max_capture_attempts + 1):
            dest = folder if not attempt else folder / f'recapture-{attempt}'
            try:
                if hasattr(backend, 'precheck_cameras'):
                    kwargs.setdefault('clip_start', clip_start)
                if denoise and 'denoise' in cap_params:
                    kwargs.setdefault('denoise', True)
                if samples is not None and 'samples' in cap_params:
                    kwargs.setdefault('samples', int(samples))
                return backend.capture_views_and_masks(ws, dest, ir=ir, **kwargs)
            except Failure as exc:
                if (
                    exc.code not in ('invalid_capture', 'blender_timeout')
                    or attempt == cfg.max_capture_attempts
                ):
                    raise
                write(dest / 'capture-error.json', {'reason': exc.code, 'detail': str(exc)})

    post_checks: list[dict] = []
    cap_kw: dict = {'interior': ir.interior}
    if overview_cameras is not None and 'overview_cameras' in cap_params:
        cap_kw['overview_cameras'] = overview_cameras
    cap = capture(out, **cap_kw)
    _apply_post_render_gate(cap, post_checks=post_checks)
    width, height = cfg.blender_capture_size
    total = width * height * len(cap.cameras)
    node_proto = {n.id: (n.prototype_id or n.id) for n in ir.nodes}
    for attempt in range(cfg.max_capture_attempts):
        focus = []
        auto_candidates = {}
        # Cap component-only close-ups on already-verified repeated instances to <=2 representatives per prototype
        # so scenes with dozens of identical railings/lamps/houses don't explode to 200+ redundant focus cameras.
        proto_verified_focus_counts: dict[str, int] = {}
        for nid, row in cap.coverage.items():
            if row['verified_views'] >= 2 and all(
                p['status'] == 'verified' for p in row['components'].values()
            ):
                continue
            if row['status'] == 'verified' and row['verified_views'] >= 2:
                pid = node_proto.get(nid, nid)
                if proto_verified_focus_counts.get(pid, 0) >= 2:
                    continue
                proto_verified_focus_counts[pid] = proto_verified_focus_counts.get(pid, 0) + 1
            _, cams = build_inspection_cameras(ir, hero_target=nid)
            built = []
            for i, c in enumerate(cams):
                if attempt + view_offset:
                    x, y, z = [a - b for a, b in zip(c.position, c.target)]
                    angle = math.radians(37 * (attempt + view_offset))
                    c.position = [
                        c.target[0] + x * math.cos(angle) + z * math.sin(angle),
                        c.target[1] - abs(y) * 0.36,
                        c.target[2] + z * math.cos(angle) - x * math.sin(angle),
                    ]
                c.name = f'focus_{attempt}_{nid}_{i}'
                built.append(c)
            if hasattr(backend, 'precheck_cameras'):
                extra_cands = generate_focus_candidates(
                    ir,
                    nid,
                    azimuths_deg=(0.0, 60.0, 120.0, 180.0, 240.0, 300.0),
                    elevation_scales=(0.3, 0.9),
                    distance_scales=(1.6,),
                )
                for j, ec in enumerate(extra_cands):
                    ec.name = f'focus_{attempt}_{nid}_alt_{j}'
                auto_candidates[nid] = built + extra_cands
            else:
                focus.extend(built)
        if hasattr(backend, 'precheck_cameras') and auto_candidates:
            inspector = DeterministicInspector(backend)
            w, h = max(width, 256), max(height, 192)
            selected, _, summary = inspector.precheck_and_select(
                workspace=ws,
                out_dir=out / f'inspector-{attempt}',
                ir=ir,
                auto_target_candidates=auto_candidates,
                width=w,
                height=h,
                clip_start=clip_start,
                max_select_per_target=2,
            )
            write(out / f'precheck-attempt-{attempt}.json', summary.model_dump())
            focus = selected
        if not focus:
            break
        w, h = max(width, 256), max(height, 192)
        focus_batches = [(start, focus[start : start + 32]) for start in range(0, len(focus), 32)]
        max_workers = worker_limit(backend, ws)
        workers = min(len(focus_batches), max_workers)

        supports_parallel = (
            'parallel' in py_inspect.signature(backend.capture_views_and_masks).parameters
        )

        def _capture_focus_batch(item):
            start, cams_slice = item
            extra_kw = {'parallel': False} if (workers > 1 and supports_parallel) else {}
            if focus_samples is not None and 'samples' in cap_params:
                extra_kw['samples'] = int(focus_samples)
            return capture(
                out / f'focus-{attempt}-{start}',
                cameras=cams_slice,
                width=w,
                height=h,
                **extra_kw,
            )

        if workers > 1:
            if hasattr(backend, '_ensure'):
                backend._ensure(ws, ir)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                extras = list(pool.map(_capture_focus_batch, focus_batches))
        else:
            extras = [_capture_focus_batch(item) for item in focus_batches]

        for extra in extras:
            _apply_post_render_gate(extra, post_checks=post_checks)
            total += w * h * len(extra.cameras)
            cap.cameras.extend(extra.cameras)
            cap.rgb_paths.update(extra.rgb_paths)
            cap.mask_paths.update(extra.mask_paths)
            cap.temporal.update(extra.temporal)
            for nid, row in cap.coverage.items():
                more = extra.coverage[nid]
                _merge(row, more, 512)
                row['coverage_ratio'] = row['pixels'] / total
                for name, part in row['components'].items():
                    _merge(part, more['components'][name], 64)
                    part['coverage_ratio'] = part['pixels'] / total
    write(out / 'post-render-checks.json', {'checks': post_checks})
    write(out / 'capture-bundle.json', cap.model_dump())
    return cap


def unverified_targets(cap):
    """List coverage gaps on the final reopened scene, including small components."""
    missing = []
    for node_id, row in cap.coverage.items():
        if row['status'] == 'unverified':
            missing.append(node_id)
        missing.extend(
            f'{node_id}/{part_id}'
            for part_id, part in row['components'].items()
            if part['status'] == 'unverified'
        )
    return sorted(missing)


def quality_map(ir, cfg, cap, updates):
    qm = QualityMap(
        target_score=cfg.target_score,
        min_coverage=cfg.min_coverage,
        min_gain_delta=cfg.min_gain_delta,
        max_capture_attempts=cfg.max_capture_attempts,
        max_failed_repairs=cfg.max_failed_repairs,
    )
    groups = {}
    motion = {t['node_id'] for t in ir.motion_graph}
    for node in ir.nodes:
        if node.prototype_id:
            for key in (node.prototype_id, 'region/' + node.region):
                groups.setdefault(key, []).append(node)
    for key, nodes in groups.items():
        region = key.startswith('region/')
        proto = ir.prototype_map().get(key)
        views = min(cap.coverage[n.id]['verified_views'] for n in nodes)
        evidence = min(1.0, views / 2)
        visibility = min(cap.coverage[n.id]['views'] for n in nodes) / len(cap.cameras)
        if region:
            editable = any(
                all(m.region == key[7:] and m.editable for m in groups[n.prototype_id])
                for n in nodes
            )
        else:
            editable = all(n.editable for n in nodes)
        qm.upsert(
            QualityEntry(
                editable=editable,
                screen_coverage=min(1.0, sum(cap.coverage[n.id].get('coverage_ratio', 0.0) for n in nodes)),
                target_id=key,
                target_kind='region' if region else 'prototype',
                requirement_importance=proto.priority / 100 if proto else 0.5,
                instance_coverage=len(nodes) / len(cap.coverage),
                multiview_visibility=visibility,
                is_motion=any(n.id in motion or n.authoring_mode == 'motion_code' for n in nodes),
            )
        )
        if getattr(cfg, 'active_views', False):
            from .p4_quality import populate
            populate(qm, key, nodes, cap, updates)
            continue
        # A missing instance assessment can inherit a prototype inspection, never its visibility.
        rows = [
            updates.get(key) or updates.get(n.id) or updates.get(n.prototype_id, {}) for n in nodes
        ]
        scores = {}
        for dim in ('geometry', 'material', 'spatial', 'motion'):
            vals = [item.get(dim) for item in rows]
            if all(v is not None for v in vals) and views:
                if any(type(v) not in (int, float) or not 0 <= v <= 1 for v in vals):
                    raise Failure('invalid_inspection', dim)
                scores[dim] = min(vals)
        qm.record_evidence(
            key,
            evidence_coverage=evidence,
            view_count=views,
            issues=sorted({issue for item in rows for issue in item.get('issues', [])}),
            **scores,
        )
        if not views:
            qm.entries[key].capture_attempts = cfg.max_capture_attempts
    return qm


def lock_style(style, anchor):
    path = Path(anchor.bundle_dir) / 'target.png'
    with Image.open(path) as img:
        palette = img.convert('RGB').quantize(colors=6)
        colors = [
            '#' + bytes(rgb).hex()
            for _, rgb in sorted(palette.convert('RGB').getcolors(), reverse=True)
        ]
    return style.promote_to_v1(str(path), color_palette=colors, anchor_sha256=filehash(path))


class Finding(Strict):
    index: int = Field(ge=0)
    passed: bool
    evidence: str = Field(min_length=1)
    views: list[str] = Field(min_length=1)


class _RubricFields(BaseModel):
    # Keys go straight to the native scorer. Version metadata belongs only on the outer verdict.
    model_config = Strict.model_config


class SceneV2DimensionScores(_RubricFields):
    """Official 3DCodeVerse Scene v2 eight-dimension rubric scores (all required, 0..1)."""

    brief_fidelity: float = Field(ge=0.0, le=1.0)
    composition_and_camera: float = Field(ge=0.0, le=1.0)
    lighting_atmosphere: float = Field(ge=0.0, le=1.0)
    asset_quality_detail: float = Field(ge=0.0, le=1.0)
    spatial_coherence_scale: float = Field(ge=0.0, le=1.0)
    materials_shaders_effects: float = Field(ge=0.0, le=1.0)
    animation_life: float = Field(ge=0.0, le=1.0)
    technical_cleanliness: float = Field(ge=0.0, le=1.0)


class SceneV2DefectsPresent(_RubricFields):
    """All 20 official 3DCodeVerse Scene v2 binary defect flags from pinned scene.yaml (extra keys forbidden)."""

    wrong_place: bool
    camera_unusable: bool
    unlit_or_blown: bool
    floating_asset: bool
    sunken_asset: bool
    interpenetration: bool
    wrong_scale: bool
    hard_edged_particles: bool
    missing_planned_element: bool
    hero_misplaced: bool
    empty_zone: bool
    placeholder_material: bool
    nothing_moves: bool
    world_edge_visible: bool
    flat_ground: bool
    monotonous_vegetation: bool
    empty_midground: bool
    diorama_look: bool
    undressed_scene: bool
    thin_atmosphere: bool


class Verdict(Strict):
    overall: float = Field(ge=0.0, le=1.0)
    passed: bool
    findings: list[Finding] = Field(min_length=1)
    motion_pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    scores: dict[str, float] | None = None
    defects_present: dict[str, bool] = Field(default_factory=dict)


class SceneV2Verdict(Strict):
    """Strict V5.3.1 final judge schema requiring all 8 Scene v2 dimensions & all 20 official scene.yaml defects."""

    overall: float = Field(ge=0.0, le=1.0)
    passed: bool
    scores: SceneV2DimensionScores
    defects_present: SceneV2DefectsPresent
    findings: list[Finding] = Field(min_length=1)
    motion_pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)


def classify_judge_views(cap, view_labels: dict[str, str]) -> dict[str, list[str]]:
    """Separate anonymous judge views into authored camera shots, overviews, and inspection focus close-ups."""
    cam_by_name = {c.name: c for c in getattr(cap, 'cameras', ()) or ()}
    authored: list[str] = []
    overviews: list[str] = []
    inspection: list[str] = []
    for orig_name, anon_label in view_labels.items():
        cam = cam_by_name.get(orig_name)
        if orig_name.startswith('shot_') or (cam is not None and getattr(cam, 'track', None) is not None):
            authored.append(anon_label)
        elif orig_name.startswith('overview'):
            overviews.append(anon_label)
        else:
            inspection.append(anon_label)
    return {
        'authored_shots': authored,
        'overviews': overviews,
        'inspection_focus': inspection,
    }


def judge_final(
    driver,
    brief,
    cap,
    samples,
    *,
    coworld_root: Path | None = None,
    deliverable_blend_sha256: str | None = None,
    case_sha256: str | None = None,
    require_scene_v2: bool = False,
):
    if not driver:
        raise Failure('missing_independent_judge', 'independent judge required')
    with tempfile.TemporaryDirectory() as folder:
        views = anonymous_views(cap.rgb_paths, Path(folder), 'render')
        dynamic = []
        labels = dict(zip(cap.rgb_paths, views))
        view_roles = classify_judge_views(cap, labels)
        for frame in samples:
            if frame['motion'] or frame['cameras']:
                dynamic.append(
                    dict(
                        frame=frame['frame'],
                        motion=[
                            dict(object_index=i, **frame['motion'][key])
                            for i, key in enumerate(sorted(frame['motion']))
                        ],
                        cameras=list(frame['cameras'].values()),
                        views=[
                            labels[name]
                            for name, item in cap.temporal.items()
                            if item['frame'] == frame['frame'] and name.startswith('shot_')
                        ],
                    )
                )
        has_role_split = bool(
            (view_roles['authored_shots'] or view_roles['overviews'])
            and view_roles['inspection_focus']
        )
        sig = py_inspect.signature(driver)
        accepts_roles = 'view_roles' in sig.parameters or any(
            p.kind == py_inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if accepts_roles and has_role_split:
            raw_out = driver(brief, views, dynamic, view_roles=view_roles)
        else:
            raw_out = driver(brief, views, dynamic)
        schema_cls = SceneV2Verdict if require_scene_v2 else Verdict
        try:
            verdict = schema_cls.model_validate(raw_out)
        except (ValidationError, ValueError, TypeError) as exc:
            raise Failure('invalid_score', 'invalid independent judgment') from exc
        validate_verdict(verdict, brief, views)
        rows = verdict.findings
        dumped = verdict.model_dump()
        out = dict(dumped, must_pass_rate=sum(r.passed for r in rows) / len(rows))
        if has_role_split:
            out['view_roles'] = view_roles
        if deliverable_blend_sha256:
            out['deliverable_blend_sha256'] = deliverable_blend_sha256
        if case_sha256:
            out['case_sha256'] = case_sha256
        # When 8-dimension Scene v2 scores are supplied, compute authoritative overall & passed
        # directly via pinned 3DCodeVerse Scene v2 rubric (weights, floors, defect penalties & caps).
        scores_dict = dumped.get('scores')
        if scores_dict is not None:
            from .protocol_align import score_with_native_scene_v2

            root = Path(coworld_root).resolve() if coworld_root is not None else Path(__file__).resolve().parents[3]
            try:
                s2 = score_with_native_scene_v2(
                    coworld_root=root,
                    scores=scores_dict,
                    defects_present=dumped.get('defects_present'),
                    acceptance_results={f'item_{r.index}': r.passed for r in rows},
                )
            except (ValueError, FileNotFoundError) as exc:
                raise Failure('invalid_score', f'invalid Scene v2 scores: {exc}') from exc
            out['overall'] = s2.overall
            out['passed'] = bool(s2.passed and all(r.passed for r in rows))
            out['rubric_version'] = '3dcodeverse_scene_v2'
            out['scene_v2_score'] = s2.model_dump()
        return out


def validate_verdict(verdict, brief, views):
    rows = verdict.findings
    if sorted(r.index for r in rows) != list(range(len(brief['must_have']) or 1)) or any(
        not r.evidence.strip() or set(r.views) - views.keys() for r in rows
    ):
        raise Failure('invalid_score', 'missing or unsupported item findings')
    if verdict.passed and not all(r.passed for r in rows):
        raise Failure('invalid_score', 'failed mandatory item')
    return verdict

def paired_cameras(baseline):
    """World-space poses from the neutral S3 only. No final layout or camera replanning."""
    cameras = build_inspection_cameras(baseline, interior=baseline.interior)[1][:4]
    frames = sorted({f for track in baseline.motion_graph
                     for f in track.get('frames', [1+24*i for i in range(len(track['points']))])})
    if frames:
        for frame in sorted({frames[0], frames[len(frames)//2], frames[-1]}):
            cameras.append(cameras[0].model_copy(update={'name': f'shot_fixed_{frame}', 'frame': frame}))
    return cameras


def paired_samples(cap, samples):
    frames = {c.frame for c in cap.cameras if c.name.startswith('shot_fixed_')}
    return [dict(frame=s['frame'], motion=s['motion'], cameras={}) for s in samples if s['frame'] in frames]


def verify_final_evidence(run, checkpoints, brief, score, *, fixed=False):
    """Replay the anonymous judge inputs from immutable Blender evidence, without invoking a model."""
    from ..backends import CaptureBundle
    from .visual_calls import sheets

    def checkpoint(name):
        key = checkpoints[name]
        data = read(run / 'receipts' / f'{key}.json')
        if digest(canonical(data)) != key:
            raise ValueError(f'changed {name} checkpoint')
        return data

    def replay(original, views, temporal, view_roles=None):
        # Reconstruct the exact attachments sent to the isolated judge, including large tiled atlases.
        images = [Path(v) for v in views.values()]
        layout = None
        if len(images) > 32:
            images, layout = sheets(images, list(views), images[0].parent)
        hashes = [filehash(image) for image in images]
        expected = dict(brief=original, views=list(views), temporal=temporal)
        if view_roles is not None:
            expected['view_roles'] = view_roles
        for path in sorted((run / 'calls/v5_final').rglob('receipt.json')):
            log = path.parent
            invocation = read(log / 'invocation.json')
            receipt = read(path)
            prompt = (log / 'prompt.txt').read_text()
            payload = json.loads(prompt.rsplit('\n', 1)[-1])
            if (invocation.get('stage') == 'v5_final' and invocation.get('status') == 'succeeded'
                    and invocation.get('shell_tool') is False and invocation.get('key') == receipt['key']
                    and invocation.get('image_sha256') == hashes
                    and invocation.get('prompt_sha256') == digest(prompt.encode())
                    and payload.get('input') == expected and payload.get('view_sheets') == layout
                    and receipt['result_sha256'] == filehash(log / 'result.json')):
                raw = read(log / 'result.json')
                raw = json.loads(raw) if isinstance(raw, str) else raw
                try:
                    verdict = SceneV2Verdict.model_validate(raw)
                    validate_verdict(verdict, brief, views)
                except (ValueError, Failure):
                    continue
                if all(verdict.model_dump()[key] == score.get(key) for key in ('findings', 'scores', 'defects_present')):
                    return raw
        raise ValueError('missing matching independent invocation')

    labels, temporal_ok = set(), False
    try:
        atlas = checkpoint('fixed-atlas' if fixed else 'atlas')
        cap = CaptureBundle.model_validate(atlas['capture'])
        if not cap.cameras or not cap.rgb_paths or cap.backend != 'blender':
            return labels, False, False
        if not set(cap.rgb_paths).issubset({c.name for c in cap.cameras}):
            return labels, False, False
        for path in (*cap.rgb_paths.values(), *cap.mask_paths.values()):
            if not Path(path).resolve().is_relative_to(run / 'atlas') or filehash(path) != atlas['hashes'][path]:
                return labels, False, False
        labels = {f'view_{i:03d}' for i in range(len(cap.rgb_paths))}
        samples = checkpoint('samples')
        gate = read(run / 'stage6/final-gates/v5-gates.json')
        temporal_ok = bool(samples and gate['passed'] and samples == read(run / 'atlas/temporal.json')
                           and samples == gate['checks']['blender_reopen_and_bvh']['samples']
                           and all(type(x['frame']) is int and isinstance(x['motion'], dict)
                                   and isinstance(x['cameras'], dict) for x in samples))
        if not temporal_ok or not score or checkpoint('fixed-verdict' if fixed else 'verdict') != score:
            return labels, temporal_ok, False
        expected_score = judge_final(
            replay, brief, cap, paired_samples(cap, samples) if fixed else samples, require_scene_v2=True,
            deliverable_blend_sha256=filehash(run / 'deliverable/scene.blend'),
            case_sha256=read(run / 'case.json')['content_sha256'],
        )
        return labels, temporal_ok, expected_score == score
    except (Failure, OSError, KeyError, TypeError, ValueError, AttributeError):
        return labels, temporal_ok, False
