"""Serial Codex drivers. Only validated text is applied to the disposable Blender sources."""

import contextvars
import json
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image
from pydantic import Field

from ..adapters.codex import CodexAgent
from ..backends.blender import PARAMETRIC_KIT_PY
from ..contracts import Strict
from ..performance import invocation, timing, wait_for
from ..optimization import BlindABVerdict
from ..scene_records import SceneIntent, ScenePlan
from ..workspace import Failure, canonical, digest, filehash, lock, read, write
from ..world.ir import WorldIR
from ..world.massing import ir_conflicts
from ..world.style import StyleBible
from .evidence import SceneV2Verdict, Verdict, validate_verdict
from . import layout as procedural
from . import path_patch
from .agent_decisions import (
    ActiveQueryDecision,
    LookdevAdjustment,
    apply_lookdev_adjustment,
    build_active_query_context,
    build_lookdev_context,
    resolve_active_query_modality,
)
from .local_patch import PlanPatch, apply_patch, patch_context
from .media_camera import (
    StillCameraReview,
    StillCameraSpec,
    VideoTrajectoryReview,
    VideoTrajectorySpec,
)
from .pipeline import V5Drivers
from .requirements import Inventory
from .wm0_ideation import WM0ConceptPlan, P9ConceptPlan, wm0_shot_entries
from .visual_calls import (
    SplitComparison,
    combine,
    coverage_summary,
    disconnected,
    merge_inspections,
    sheets,
    transient_rate_limit_or_5xx,
)


def _changed_members(before, after, node_to_proto, pair):
    """Require a visible pixel change on each member in matched before/after Blender masks."""
    import numpy as np

    def pixels(path):
        with Image.open(path) as image:
            return np.asarray(image.convert('RGB'), dtype=np.int32)

    def palette(cap):
        report = read(Path(cap.out_dir) / 'blender-capture.json')
        return {
            (r << 16) | (g << 8) | b: node_to_proto.get(report['owners'][component])
            for component, (r, g, b) in report['id_palette'].items()
        }

    if before.rgb_paths.keys() != after.rgb_paths.keys():
        return set()
    palettes = [palette(before), palette(after)]
    changed = set()
    for name, path in before.rgb_paths.items():
        diff = np.abs(pixels(path) - pixels(after.rgb_paths[name])).max(axis=-1) > 2
        for cap, owners in zip((before, after), palettes):
            codes = pixels(cap.mask_paths[name])[diff] @ np.array([65536, 256, 1])
            for code in np.unique(codes):
                if owners.get(code) in pair:
                    changed.add(owners[code])
    return changed


_VISUAL_LOG_LOCK = threading.Lock()


def _llm_concurrency() -> int:
    try:
        return max(1, min(8, int(os.environ.get('COWORLD_LLM_CONCURRENCY', '1'))))
    except (TypeError, ValueError):
        return 1


def _record_visual_consumption(run: Path, *, stage: str, attachments: list[dict]) -> None:
    """Append verifiable visual-attachment consumption receipt for Codex calls."""
    if not attachments:
        return
    out = Path(run) / 'v531/visual-consumption.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({'stage': stage, 'count': len(attachments), 'attachments': attachments}) + '\n'
    with _VISUAL_LOG_LOCK, out.open('a', encoding='utf-8') as fh:
        fh.write(line)


class Proposal(Strict):
    plan: ScenePlan
    ir: WorldIR
    style: StyleBible


class LayoutProposal(Proposal):
    model_config = {'title': 'Proposal'}
    layout: procedural.Layout = Field(default_factory=procedural.Layout)


class Modules(Strict):
    files: dict[str, str]


class Scores(Strict):
    geometry: float = Field(ge=0, le=1)
    material: float = Field(ge=0, le=1)
    spatial: float = Field(ge=0, le=1)
    motion: float | None = Field(default=None, ge=0, le=1)
    issues: list[str] = Field(default_factory=list)


class Inspection(Strict):
    scores: dict[str, Scores] = Field(min_length=1)


def model_settings(config):
    def freeze(settings):
        return {key: settings[key] for key in ('model', 'effort', 'timeout_s') if key in settings}

    codex = config.get('codex', {})
    return dict(author=freeze(codex), judge=freeze(config.get('independent_judge', codex)))


def check_input(stage, payload):
    # Include the template and JSON separators used by CodexAgent.invoke.
    template = Path(__file__).parents[1] / 'prompts' / (stage + '.md')

    def size():
        text = template.read_text() + '\n' + json.dumps(payload, ensure_ascii=False)
        return len(text.encode('utf-16-le')) // 2

    limit = 1_048_576
    if 'previous_response' in payload and size() > limit:
        payload = dict(payload)
        payload.pop('previous_response')
        payload['repair_instruction'] = (
            'Regenerate using the validation error. Prior output omitted for size.'
        )
    count = size()
    if count > limit:
        raise Failure('input_too_large', f'{stage}: {count} exceeds {limit} before invocation')
    if stage == 'v5_inspect':
        print(f'[V5] {stage} input length {count}', flush=True)
    return payload


_EFFORT_RANK = {'minimal': 0, 'low': 1, 'medium': 2, 'high': 3, 'xhigh': 4}
_AUX_DESIGN_STAGES = frozenset({
    'p4_inspection_plan', 'p4_visual_gap', 'p4_camera', 'p5_overview_camera',
    'v5_requirements', 'v5_wm0_plan', 'v5_lookdev', 'v5_video_camera', 'v5_image_camera',
    'p9_wm0', 'p9_concepts', 'p9_qwen', 'p9_tour', 'p9_action', 'p9_gaps', 'p9_solar_revise',
})
_AUX_REVIEW_STAGES = frozenset({
    'p4_inspection_review', 'p5_ref_audit', 'p5_video_frames', 'p5_partial',
    'p6_audit', 'v5_video_camera_review', 'v5_image_camera_review', 'v5_active_query',
    'p9_pick', 'p9_review', 'p9_signoff',
})


def _effective_effort(stage: str, configured: str, *, judge: bool = False, critical_audit=False) -> str:
    """Lower reasoning effort on lightweight auxiliary stages without ever upgrading configured effort."""
    if judge or (stage not in _AUX_DESIGN_STAGES and stage not in _AUX_REVIEW_STAGES):
        return configured
    cfg_rank = _EFFORT_RANK.get(configured, 3)
    env_override = (os.environ.get('COWORLD_AUX_EFFORT') or '').strip().lower()
    if env_override in ('minimal', 'low', 'medium', 'high'):
        target = env_override
    elif stage == 'p6_audit' and critical_audit:
        target = 'medium'
    elif stage in _AUX_REVIEW_STAGES:
        target = 'low'
    else:
        target = 'medium'
    return target if _EFFORT_RANK[target] < cfg_rank else configured


def make_live_drivers(run, cfg, *, cached_only=False):
    run = Path(run).resolve()
    llm_conc = _llm_concurrency()
    llm_sem = threading.Semaphore(llm_conc) if llm_conc > 1 else None

    def call(
        stage, context, schema, images=(), *, judge=False, check=None, candidates=None, once=False
    ):
        role = 'independent_judge' if judge else 'coworld'
        config = cfg.model_config_frozen['judge' if judge else 'author']
        if not all(k in config for k in ('model', 'effort', 'timeout_s')):
            raise Failure('invalid_config', 'incomplete model settings')
        critical_audit = (stage == 'p6_audit' and getattr(cfg, 'p8', False) and
                          (bool(context.get('prior')) or any(f.get('mandatory') for f in context['families'].values())))
        effective_config = dict(
            config,
            effort=_effective_effort(stage, config['effort'], judge=judge, critical_audit=critical_audit),
            shell_tool=False,
        )
        agent = CodexAgent(
            dict(codex=effective_config, budgets=dict(budget_mode='track_only')), True
        )
        payload = dict(input=context, response_schema=schema.model_json_schema())
        images = [Path(p) for p in images]

        def _p9_serial_active() -> bool:
            if not getattr(cfg, 'p9', False):
                return False
            sf = run / 'p9/serial.json'
            if not sf.exists():
                return False
            try:
                until = read(sf).get('until')
                expiry = float(until) if until is not None else (sf.stat().st_mtime + 600.0)
                return time.time() < expiry
            except Exception:
                return time.time() < (sf.stat().st_mtime + 600.0)

        serial = _p9_serial_active()
        guard = llm_sem if llm_sem is not None and not serial else lock(run.parent / '.v5-model.lock')
        with tempfile.TemporaryDirectory() as tmp, wait_for(guard, 'model_wait'):
            root = Path(tmp)
            attachments = []
            for i, path in enumerate(images):
                dest = root / f'image-{i:03d}.png'
                with Image.open(path) as img:
                    clean = img.convert('RGB')
                    clean.info.clear()
                    clean.save(dest)
                attachments.append(dest)
            key = digest(canonical([stage, payload, [filehash(p) for p in attachments]]))
            first = run / 'calls' / stage / key / '0'
            # Retain the exact schema, prompt and request key for existing plan receipts.
            if not first.exists() and schema in (Proposal, PlanPatch):
                if schema is Proposal:
                    schema = LayoutProposal
                    context = dict(context, layout_instructions=procedural.INSTRUCTIONS)
                elif any(c['kind'] == 'adjacency_gap' for c in context['conflicts']):
                    schema = path_patch.PathPatch
                    context = dict(context, path_instructions=path_patch.INSTRUCTIONS)
                payload = dict(input=context, response_schema=schema.model_json_schema())
                key = digest(canonical([stage, payload, [filehash(p) for p in attachments]]))
                first = run / 'calls' / stage / key / '0'
            if not cached_only and (not first.exists() or disconnected(first)):
                if stage == 'v5_compare' and len(attachments) > 16:
                    raise SplitComparison
                labels = context.get('views') or context.get('real_views') or []
                if stage in ('v5_build', 'v5_inspect', 'v5_final') and len(labels) > (
                    8 if stage == 'v5_inspect' else 32
                ):
                    n_views = len(labels)
                    tiled, layout = sheets(attachments[:n_views], labels, root)
                    n_sheets = len(tiled)
                    attachments = tiled + attachments[n_views:]
                    payload['view_sheets'] = layout
                    payload['image_instruction'] = (
                        'Each sheet contains original renders in row-major order. '
                        'Use individual view IDs. Ignore empty cells. Any reference stays separate.'
                    )
                    # P1-7 (R4): Rebuild visual attachment indices AFTER montage tiling so refs point to exact sent indices!
                    shift = n_views - n_sheets
                    if isinstance(payload.get('input'), dict):
                        ctx_copy = json.loads(json.dumps(payload['input']))

                        def _remap_ref(val: Any) -> Any:
                            if isinstance(val, str) and val.startswith('attachment_'):
                                tail = val.split('_', 1)[1]
                                if tail.isdigit():
                                    idx = int(tail)
                                    if idx >= n_views:
                                        return f'attachment_{idx - shift}'
                            return val

                        if isinstance(ctx_copy.get('visual_attachments'), list):
                            rebuilt = [
                                {'role': f'real_view_sheet:{si}', 'index': si}
                                for si in range(n_sheets)
                            ]
                            for entry in ctx_copy['visual_attachments']:
                                if isinstance(entry, dict) and isinstance(entry.get('index'), int):
                                    old_i = entry['index']
                                    if old_i >= n_views:
                                        rebuilt.append({**entry, 'index': old_i - shift})
                            ctx_copy['visual_attachments'] = rebuilt
                        for attempt in ctx_copy.get('prior_feedback', []):
                            attempt['views'] = {k: _remap_ref(v) for k, v in attempt['views'].items()}
                        for ref in ctx_copy.get('reference_selection', []):
                            ref['path'] = _remap_ref(ref['path'])
                        trial = ctx_copy.get('visual_retry')
                        if trial:
                            trial['views'] = {k: _remap_ref(v) for k,v in trial['views'].items()}
                        if isinstance(ctx_copy.get('qwen_reference'), dict):
                            qref = ctx_copy['qwen_reference']
                            if 'target_image' in qref:
                                qref['target_image'] = _remap_ref(qref['target_image'])
                        if isinstance(ctx_copy.get('video_reference'), dict):
                            vref = ctx_copy['video_reference']
                            if isinstance(vref.get('attached_frames'), list):
                                vref['attached_frames'] = [_remap_ref(x) for x in vref['attached_frames']]
                        if isinstance(ctx_copy.get('material_previews'), dict):
                            for _fam, m_entry in ctx_copy['material_previews'].items():
                                if isinstance(m_entry, dict):
                                    for slot in ('primary_rgb', 'secondary_rgb'):
                                        if slot in m_entry:
                                            m_entry[slot] = _remap_ref(m_entry[slot])
                        payload['input'] = ctx_copy
                        if isinstance(ctx_copy.get('visual_attachments'), list):
                            _record_visual_consumption(
                                run,
                                stage=f'{stage}_post_tiling',
                                attachments=ctx_copy['visual_attachments'],
                            )
                    key = digest(canonical([stage, payload, [filehash(p) for p in attachments]]))
            for retry in range(1 if once else cfg.max_failed_repairs + 1):
                log = run / 'calls' / stage / key / str(retry)
                if candidates and not log.exists():
                    raise Failure('invalid_response', 'spatial conflicts require local repair')
                if cached_only:
                    receipt = log / 'receipt.json'
                    result = log / 'result.json'
                    template = Path(__file__).parents[1] / 'prompts' / (stage + '.md')
                    prompt = template.read_text() + '\n' + json.dumps(payload, ensure_ascii=False)
                    expected = digest(canonical([str(log.resolve()), prompt, agent.cfg, [], None]))
                    if not receipt.is_file() or not result.is_file() or attachments:
                        raise Failure('missing_cache', str(log))
                    record = read(receipt)
                    if record['key'] != expected or record['result_sha256'] != filehash(result):
                        raise Failure('stale_revision', str(log))
                    raw = read(result)
                    print('Replaying', log)
                else:
                    payload = check_input(stage, payload)
                    slots = (
                        log,
                        log / 'stream-retry',
                        *(log / f'retry-{n}' for n in range(2, 100)),
                    )
                    max_live_attempts = 12
                    live_attempts = 0
                    for idx, dest in enumerate(slots):
                        if idx < len(slots) - 1 and disconnected(dest):
                            if idx == 0 or transient_rate_limit_or_5xx(dest):
                                continue
                        try:
                            live_attempts += 1
                            with invocation(stage, dest, bool(idx or retry), len(attachments),
                                            len(canonical(payload)) if getattr(cfg, 'perf', False) else 0):
                                raw = agent.invoke(
                                    stage,
                                    root,
                                    dest,
                                    payload,
                                    images=attachments,
                                    role=role,
                                    target_id=key,
                                )
                            break
                        except Failure as exc:
                            is_429 = transient_rate_limit_or_5xx(dest)
                            if is_429 and getattr(cfg, 'p9', False):
                                write(
                                    run / 'p9/serial.json',
                                    dict(stage=stage, reason='rate_limit_or_5xx', until=time.time() + 600.0),
                                )
                            is_disc = bool(attachments) and disconnected(dest)
                            can_retry = (
                                exc.code == 'blocked_live'
                                and idx < len(slots) - 1
                                and live_attempts < max_live_attempts
                                and (is_429 or (idx == 0 and is_disc))
                            )
                            if not can_retry:
                                raise
                            if is_429 and config.get('timeout_s', 0) > 5:
                                delay = min(120.0, 15.0 * (2 ** (live_attempts - 1)))
                                if os.environ.get('COWORLD_RETRY_BACKOFF_S') is not None:
                                    delay = max(0.0, float(os.environ['COWORLD_RETRY_BACKOFF_S']))
                                if delay > 0.0:
                                    with timing('model_backoff'):
                                        time.sleep(delay)
                response = None
                try:
                    if isinstance(raw, str):
                        try:
                            parsed = json.loads(raw)
                        except ValueError:
                            stripped = raw.strip()
                            if stripped.startswith('```') and stripped.endswith('```'):
                                inner = stripped.split('\n', 1)[1] if '\n' in stripped else ''
                                inner = inner[:-3].strip()
                                parsed = json.loads(inner)
                            else:
                                raise
                    else:
                        parsed = raw
                    response = schema.model_validate(parsed)
                    return check(response) if check else response
                except (ValueError, Failure) as exc:
                    if cached_only:
                        print('Rejected', str(exc)[:1000])
                    if once or retry == cfg.max_failed_repairs:
                        raise Failure(
                            'invalid_score' if judge else 'invalid_response',
                            f'{stage}: {str(exc)[:1000]}',
                        ) from exc
                    payload = dict(payload, validation_error=str(exc)[:2000])
                    # Preserve the exact prompt of pre-upgrade receipts on resume.
                    previous = log.parent / str(retry + 1) / 'prompt.txt'
                    if not previous.exists() or 'previous_response' in json.loads(
                        previous.read_text().rsplit('\n', 1)[-1]
                    ):
                        if isinstance(response, Proposal):
                            from .plan_repair import tree_issues

                            payload['tree_issues'] = list(tree_issues(response.ir))
                        payload['previous_response'] = raw
                        payload['repair_instruction'] = (
                            'Correct the listed errors only. Preserve valid content.'
                        )
        raise Failure('invalid_response', stage)

    def intent(brief):
        def anchored(response):
            if response.prompt != brief['prompt'] or not response.items:
                raise Failure('invalid_intent', 'copy prompt exactly')
            return response

        return call('v5_intent', brief, SceneIntent, check=anchored)

    def plan(prompt, context, folder, ledger):
        from .local_patch import ReferencePatch, invalid_references, repair_references

        candidates = []
        reference_candidates = []

        def validate(proposal, slides=None):
            if isinstance(proposal, LayoutProposal):
                scene, slides = procedural.expand(proposal.ir, proposal.layout)
                if proposal.layout.arrays:
                    print('Expanded layout', len(proposal.ir.nodes), '->', len(scene.nodes), flush=True)
                proposal = Proposal(plan=proposal.plan, ir=scene, style=proposal.style)
            scene = proposal.ir
            pending = any(n.needs_subdivision for n in scene.nodes)
            if cached_only:
                from .plan_repair import diagnose_tree

                diagnose_tree(scene)
            try:
                scene.validate_tree(proposal.plan, allow_pending_groups=pending)
            except Failure as exc:
                if exc.code == 'invalid_ir' and str(exc).startswith('spatial relation '):
                    missing = invalid_references(proposal)
                    if missing:
                        reference_candidates.append((proposal, missing, slides))
                raise
            if (
                proposal.style.version != 'V0'
                or proposal.style.anchor_ref
                or proposal.style.anchor_sha256
            ):
                raise Failure('invalid_style', 'expected a V0 style')
            for node in scene.nodes:
                if node.authoring_mode == 'motion_code' and not any(
                    t['node_id'] == node.id for t in scene.motion_graph
                ):
                    raise Failure('invalid_ir', 'motion prototype requires track')
            if any(c.hard and c.method == 'temporal' for c in proposal.plan.acceptance) and not (
                scene.motion_graph or any(len(t['points']) > 1 for t in scene.camera_graph)
            ):
                raise Failure('invalid_ir', 'temporal criterion without animation')
            errors = ir_conflicts(scene, proposal.plan, cameras=scene.camera_graph)
            if errors:
                from .plan_repair import align

                from .plan_normalize import normalize

                proposal, errors, actions = normalize(proposal, errors)
                proposal, errors, shifts = procedural.solve_slides(proposal, errors, slides)
                if shifts:
                    print('Resolved layout conflicts', shifts, flush=True)
                scene = proposal.ir
                if actions:
                    print('Normalized plan', actions, flush=True)
                repaired = scene if not errors else align(scene, proposal.plan, errors, debug=cached_only)
                if repaired is None:
                    candidates.append((proposal, errors))
                    raise Failure('invalid_ir', str(errors[:8]))
                repaired.validate_tree(proposal.plan, allow_pending_groups=pending)
                for old, new in zip(scene.nodes, repaired.nodes, strict=True):
                    if old.base != new.base:
                        print(
                            'Aligned attachment',
                            old.id,
                            old.base,
                            '->',
                            new.base,
                            flush=True,
                        )
                scene = repaired
            proposal.plan.intent_sha256 = filehash(run / 'intent.json')
            return proposal.plan, scene, proposal.style

        entries = wm0_shot_entries(context.get('wm0_ideation'))
        wm0_images = [s['path'] for s in entries]
        if entries:
            context = dict(context, attached_images=wm0_attachments('v5_plan', entries))

        try:
            result = call(
                'p9_plan' if getattr(cfg, 'p9', False) else 'v5_plan', context, Proposal, wm0_images, check=validate, candidates=candidates
            )
        except Failure as exc:
            if exc.code != 'invalid_response' or not (candidates or reference_candidates):
                raise
        else:
            # A previously rejected proposal can now validate without either old patch.
            path = run / 'optimization' / 'plan-repair.json'
            if not cached_only and path.is_file():
                write(path, dict(kind='revalidation', status='accepted', nodes=len(result[1].nodes),
                                 conflicts=0, attempt=0, limit=cfg.max_failed_repairs))
            return result
        if not candidates:
            # Replay old proposals unchanged before requesting a new, bounded repair.
            original, missing, slides = min(reversed(reference_candidates), key=lambda pair: len(pair[1]))
            request = {
                'task': (
                    'Repair only the invalid relation slots. Return replacements keyed exactly '
                    'as missing. Use a node ID for physical subjects. Region-to-region contained_in '
                    'and uniquely named camera clearance_from a physical leaf are also supported. '
                    'Do not substitute a nearby physical object for a camera or region. '
                    'For passes_through inspect the intended path and declared passage volumes. '
                    'Target must be an existing node, region or valid medium. allowed_regions '
                    'must be region IDs. Preserve the intended relationship. If no faithful '
                    'mapping exists return empty replacements.'
                ),
                'brief': context.get('brief', context),
                'missing': missing,
                'relations': {str(i): rel.model_dump() for i, rel in enumerate(original.ir.spatial_relations)
                              if any(k.startswith(f'{i}.') for k in missing)},
                'nodes': [n.model_dump(include={'id','region','parent','prototype_id','brief','base','size'})
                          for n in original.ir.nodes],
                'regions': [r.model_dump() for r in original.plan.regions],
                'cameras': original.ir.camera_graph,
                'motion': original.ir.motion_graph,
                'voids': [{'owner': n.id, 'volume': v.model_dump()} for n in original.ir.nodes
                          for v in n.volumes if v.kind == 'void'],
            }

            for attempt in range(1, cfg.max_failed_repairs + 1):
                record = {
                    'kind': 'reference', 'attempt': attempt, 'limit': cfg.max_failed_repairs,
                    'status': 'requested', 'nodes': len(original.ir.nodes), 'conflicts': len(missing),
                }
                path = run / 'optimization' / 'plan-repair.json'
                if not cached_only:
                    write(path, record)
                request['attempt'] = attempt
                patch = None
                try:
                    patch = call('v5_plan', dict(request), ReferencePatch, once=True)
                    result = validate(repair_references(original, patch), slides)
                except (ValueError, Failure) as exc:
                    if isinstance(exc, Failure) and exc.code not in (
                        'invalid_response', 'invalid_ir', 'invalid_patch', 'invalid_style',
                    ):
                        raise
                    if not cached_only:
                        write(path, dict(record, status='rolled_back', error=str(exc)[:1000]))
                    if candidates:
                        break
                    request['feedback'] = {'error': str(exc)[:1000], 'patch': patch.model_dump() if patch else None}
                    if attempt == cfg.max_failed_repairs:
                        raise Failure('invalid_response', f'v5_plan: {str(exc)[:1000]}') from exc
                else:
                    if not cached_only:
                        write(path, dict(record, status='accepted', conflicts=0, patch=patch.model_dump()))
                    return result
        best, errors = min(candidates, key=lambda pair: len(pair[1]))
        feedback = None

        def progress(attempt, status):
            if not cached_only:
                write(
                    run / 'optimization' / 'plan-repair.json',
                    {
                        'attempt': attempt,
                        'limit': cfg.max_failed_repairs,
                        'status': status,
                        'nodes': len(best.ir.nodes),
                        'conflicts': len(errors),
                    },
                )

        for index in range(cfg.max_failed_repairs):
            request = patch_context(context.get('brief', context), best, errors)
            request['attempt'] = index + 1
            request['feedback'] = feedback
            patch = None
            progress(index + 1, 'requested')
            try:
                patch = call('v5_plan', request, PlanPatch, once=True)
                compiled = path_patch.compile_paths(best, patch)
                best, errors = apply_patch(best, errors, compiled)
            except (ValueError, Failure) as exc:
                if isinstance(exc, Failure) and exc.code not in (
                    'invalid_response',
                    'invalid_patch',
                    'invalid_ir',
                ):
                    if cached_only and exc.code == 'missing_cache':
                        print('Local plan repair requires an uncached model call. No call made.')
                    raise
                feedback = {
                    'error': str(exc)[:2000],
                    'rejected_patch': patch.model_dump() if patch else None,
                }
            else:
                feedback = {'remaining': len(errors)}
            if not cached_only:
                write(
                    run / 'optimization' / f'plan-patch-{index}.json',
                    {
                        'patch': patch.model_dump() if patch else None,
                        'feedback': feedback,
                        'proposal': best.model_dump(),
                        'conflicts': errors,
                    },
                )
            progress(index + 1, 'rolled_back' if 'error' in feedback else 'accepted')
            if not errors:
                return validate(best)
        raise Failure('invalid_response', f'v5_plan: {errors[:4]} {str(feedback)[:600]}')

    def subdivide(name, stage, context, images, schema, validate):
        return call('v5_subdivide', context, schema, check=lambda draft: (draft, validate(draft)))

    def modules(context, allowed, images=(), required=False):
        def validate(out):
            if context.get('previous') is not None and not any(
                context['previous'].get(k) != v for k, v in out.files.items()
            ):
                raise Failure('missing_source', 'repair needs at least one corrected module')
            if set(out.files) - allowed or (required and set(out.files) != allowed):
                raise Failure('invalid_paths', 'respect exact module names')
            for path, source in out.files.items():
                if not source.strip():
                    raise Failure('missing_source', path)
                try:
                    compile(source, path, 'exec')
                except SyntaxError as exc:
                    raise Failure('bad_source', str(exc)) from exc
            return out.files

        if getattr(cfg, 'p4', None) == 'D':
            context = dict(context, craft_instruction=(
                'Separate structure, interfaces, surface details and materials into small helpers. '
                'Use deterministic instance_spec id variations where allowed. Preserve frozen '
                'contact faces, animation, occupancy, lighting and world boundaries. Use named '
                'visual gaps and authorized paths. Never change requirements to improve framing.'))
        if getattr(cfg, 'p6', False) and not cfg.shared_s3_baseline:
            context = dict(context, kit_extensions=(
                'assets.parametric_kit exports: '
                'sweep_profile(name, centers, radii, mat, anchor, collection, sides=10, horizontal=False), '
                'lathe(name, profile, mat, anchor, collection, sides=16) with ascending (height, radius) pairs, '
                'bevelled_panel(name, dims, center, mat, anchor, collection, radius=.01), '
                'branch_network(name, trunk_points, trunk_radii, branches, mat, anchor, collection, sides=8), '
                'foliage_cluster(name, lobes, mats, anchor, collection) with (center, radii_xyz) lobes, '
                'window_recess(name, center, width, height, depth, wall_side, frame_mat, glass_mat, anchor, collection, sill=True, lintel=True, mullions=1, shutter_mat=None), '
                'trim_moulding(name, span_xyz, center, mat, anchor, collection, profile="stepped", tiers=2), '
                'material_weathering(mat, grain_xyz, relief=.006), '
                'scatter_surface(name, bounds_min, bounds_max, count, item_size, mat, anchor, collection, seed_salt="scatter", shape="pebble", jitter=.35). '
                'Use positive radii. Set anchor["coworld_id"] before calling.'))
        needs_kit = not (
            getattr(cfg, 'p4', None) == 'D' and context.get('sources')
            and all('parametric' not in src for src in context['sources'].values())
        )
        if getattr(cfg, 'p7', False):
            from .p7 import build_context
            context = build_context(context, PARAMETRIC_KIT_PY if needs_kit else None)
            needs_kit = False
        return call(
            'v5_build',
            dict(context, allowed_paths=sorted(allowed), require_all=required,
                 **(dict(kit=PARAMETRIC_KIT_PY) if needs_kit else {})),
            Modules,
            images,
            check=validate,
        )

    def wm0_attachments(stage, entries):
        _record_visual_consumption(
            run, stage=stage,
            attachments=[dict(role='wm0_ideation', path=s['path'], sha256=filehash(Path(s['path'])))
                         for s in entries],
        )
        return [dict(role='wm0_ideation', index=i, ref=f'attachment_{i}', shot_id=s['shot_id'],
                     purpose=s['purpose'], focus_zones=s['focus_zones']) for i, s in enumerate(entries)]

    def coarse(ir, plan, *_, prior=None, error=None):
        from . import p8
        ids = {p.id for p in ir.prototypes if p.authoring_mode != 'parametric'}
        if not ids:
            return {}
        case = read(run / 'case.json')
        entries = []
        if cfg.enable_wm0 or cfg.extension_profile == 'Q3_WM0':
            entries = wm0_shot_entries(read(run / 'v531/wm0-ideation.json'))
        updates = modules(
            dict(
                **({'attached_images': wm0_attachments('v5_build', entries)} if entries else {}),
                brief={
                    k: case[k]
                    for k in ('prompt', 'must_have', 'dimensions_m', 'constraints')
                    if k in case
                },
                scene=ir.model_dump(),
                **({'exterior_design': p8.DESIGN} if getattr(cfg, 'p8', False) else {}),
                **({'family_designs': {k: v for k,v in read(run / 'stage2/p6-design.json').items() if k in ids}}
                   if getattr(cfg, 'p6', False) and not cfg.shared_s3_baseline and (run / 'stage2/p6-design.json').is_file() else {}),
                previous=prior,
                error=error,
                **({'contact_repair': (
                    'Repair all reported prototype pairs, including repeated instances. '
                    'Hit bounds are XYZ intervals around intersecting triangle pairs in metres, '
                    'not penetration depths. Preserve the approved poses and visible contacts. '
                    'Trim surfaces at interfaces instead of overlapping them. For a supported '
                    'side contact keep a gap below 1 mm. For a physical link seat its end '
                    'against the fitting surface. Honor cutouts in thin surface panels. '
                    'Do not fill reserved voids. Change only implicated modules.'
                )} if error and 'l4_mesh_overlap' in error else {}),
            ),
            ids,
            images=[s['path'] for s in entries],
            required=prior is None,
        )
        return {**(prior or {}), **updates}

    def inspect(ir, cap, folder, ledger):
        views = cap['rgb_paths']
        names = list(views)
        if not names:
            raise Failure('invalid_capture', 'inspection requires real renders')
        requirements = read(run / 'case.json').get('must_have', [])
        from . import p4_quality, p4_views
        active = getattr(cfg, 'active_views', False)
        subjects = set(cap['subject_ids']) if 'subject_ids' in cap else None
        if getattr(cfg, 'p7', False) and subjects is not None:
            from .p7 import inspection_views
            names = inspection_views(cap, subjects)
            if not names:
                return {}
        scene = p4_views.compact(ir, subjects) if active else ir.model_dump()

        def validate(out):
            valid = (
                {n.id for n in ir.nodes}
                | set(ir.prototype_map())
                | {'region/' + n.region for n in ir.nodes}
            )
            if out.scores.keys() - valid:
                raise Failure('invalid_inspection', 'unknown target')
            return {key: val.model_dump() for key, val in out.scores.items()}

        # At most eight 3x3 sheets per request. Preserve every original view.
        batch_size = 12 if active else 72
        count = (len(names) + batch_size - 1) // batch_size
        width = (len(names) + count - 1) // count
        starts = list(range(0, len(names), width))

        def run_batch(start):
            group = names[start : start + width]
            payload = {
                'scene': scene,
                'requirements': requirements,
                'views': group,
                'coverage': coverage_summary(cap['coverage'], group),
                'coverage_note': 'Counts apply only to this batch. Top view indexes are zero-based. Score only visible evidence.',
            }
            print(
                f'[V5] inspection views {start + 1}-{start + len(group)}/{len(names)}', flush=True
            )
            if active:
                if subjects is not None:
                    payload['coverage'] = {k:v for k,v in payload['coverage'].items() if k in subjects}
                payload['cameras'] = [c for c in cap['cameras'] if c['name'] in group]
                payload['temporal'] = {k: cap['temporal'].get(k) for k in group}
                return call('p4_inspect', payload, p4_quality.Inspection,
                            [views[name] for name in group],
                            check=lambda out: p4_quality.measured(ir, cap, group, validate(out)))
            return call(
                'v5_inspect',
                payload,
                Inspection,
                [views[name] for name in group],
                check=validate,
            )

        if llm_conc > 1 and len(starts) > 1:
            with ThreadPoolExecutor(max_workers=min(len(starts), llm_conc)) as pool:
                futs = [pool.submit(contextvars.copy_context().run, run_batch, s) for s in starts]
                batches = [f.result() for f in futs]
        else:
            batches = [run_batch(s) for s in starts]
        if active:
            return {k: p4_quality.combine([b[k] for b in batches if k in b])
                    for k in sorted({k for b in batches for k in b})}
        return merge_inspections(batches)

    def author(packet, ws):
        allowed = set(packet['allowed_paths'])
        views = packet['real_views']
        case = read(run / 'case.json')
        payload = dict(
            packet,
            brief={
                k: case[k]
                for k in ('prompt', 'must_have', 'dimensions_m', 'constraints')
                if k in case
            },
            real_views=list(views),
            sources={p: (ws / p).read_text() for p in sorted(allowed)},
        )
        images: list[str] = []
        attachments_meta: list[dict] = []

        def _attach(role: str, path_val: str | None) -> int | None:
            if not path_val:
                return None
            p = Path(path_val)
            if not p.is_file():
                return None
            idx = len(images)
            images.append(str(p))
            attachments_meta.append({'role': role, 'index': idx, 'path': str(p), 'sha256': filehash(p)})
            return idx

        for vname, vpath in views.items():
            _attach(f'real_view:{vname}', vpath)

        if packet.get('prior_feedback'):
            prior = []
            for attempt in packet['prior_feedback']:
                refs = {}
                for side, item in attempt.get('views', {}).items():
                    path = Path(item['path'])
                    if not path.is_file() or filehash(path) != item['sha256']:
                        raise Failure('stale_revision', 'Previous comparison image changed')
                    idx = _attach(f'prior_attempt_{side}', str(path))
                    refs[side] = f'attachment_{idx}'
                prior.append(dict(attempt, views=refs))
            payload['prior_feedback'] = prior

        if packet.get('visual_retry'):
            trial = packet['visual_retry']
            values = {}
            for label, item in trial['views'].items():
                if filehash(item['path']) != item['sha256']:
                    raise Failure('stale_revision', 'candidate feedback changed')
                values[label] = 'attachment_' + str(_attach('candidate_' + label, item['path']))
            payload['visual_retry'] = dict(trial, views=values)
        if packet.get('reference_selection'):
            payload.pop('qwen_reference', None)
            payload.pop('video_reference', None)
            payload['reference_selection'] = []
            for entry in packet['reference_selection']:
                if filehash(entry['path']) != entry['sha256']:
                    raise Failure('stale_revision', 'selected reference changed')
                idx = _attach(entry['role'], entry['path'])
                payload['reference_selection'].append(dict(entry, path=f'attachment_{idx}'))
        elif packet.get('qwen_reference'):
            ref = packet['qwen_reference']
            q_idx = _attach('qwen_reference', ref.get('target_image'))
            payload['qwen_reference'] = dict(
                ref,
                target_image=f'attachment_{q_idx}' if q_idx is not None else ref.get('target_image'),
            )

        if packet.get('video_reference') and not packet.get('reference_selection'):
            vref = packet['video_reference']
            v_indices: list[str] = []
            p_idx = _attach('video_reference:preview', vref.get('preview_frame_png'))
            if p_idx is not None:
                v_indices.append(f'attachment_{p_idx}')
            for kf_i, kf in enumerate(vref.get('keyframe_paths') or []):
                k_idx = _attach(f'video_reference:keyframe_{kf_i}', kf)
                if k_idx is not None:
                    v_indices.append(f'attachment_{k_idx}')
            payload['video_reference'] = dict(vref, attached_frames=v_indices)

        if isinstance(packet.get('material_previews'), dict):
            mat_attached: dict[str, dict] = {}
            for fam, mentry in sorted(packet['material_previews'].items()):
                if not isinstance(mentry, dict):
                    continue
                m_map: dict[str, Any] = {'rep_geometry': mentry.get('rep_geometry')}
                for slot in ('primary_rgb', 'secondary_rgb'):
                    m_idx = _attach(f'material_preview:{fam}:{slot}', mentry.get(slot))
                    if m_idx is not None:
                        m_map[slot] = f'attachment_{m_idx}'
                if len(m_map) > 1:
                    mat_attached[fam] = m_map
            if mat_attached:
                payload['material_previews'] = mat_attached

        payload['visual_attachments'] = [
            {'role': a['role'], 'index': a['index']} for a in attachments_meta
        ]
        if getattr(cfg, 'p4', None) == 'D':
            for duplicate in ('current_source', 'whitebox_constraints', 'spatial_relations'):
                payload.pop(duplicate, None)
        if not getattr(cfg, 'p4', None):
            _record_visual_consumption(run, stage='v5_build', attachments=attachments_meta)
        updates = modules(payload, allowed, images)
        if getattr(cfg, 'p4', None):
            _record_visual_consumption(run, stage='v5_build', attachments=attachments_meta)
        for path, source in updates.items():
            (ws / path).write_text(source)
        if getattr(cfg, 'p4', None):
            return [a['sha256'] for a in attachments_meta]

    def compare(a, b, meta):
        if not a or list(a) != list(b):
            raise Failure('invalid_capture', 'A/B view keys must match in order')

        if 'weights' in meta:
            from .p4_judge import Comparison, aggregate, assessable_motion
            keys = list(a)
            starts = list(range(0, len(keys), 8))

            def run_group(start):
                group = keys[start:start + 8]
                frames = meta.get('frames', [])[start:start+8]
                sequences = meta.get('sequences', [])[start:start+8]
                motion = assessable_motion(frames, sequences)

                def validate(row):
                    if [pair.view for pair in row.pairs] != group:
                        raise Failure('invalid_score', 'missing or reordered pairs')
                    for i, pair in enumerate(row.pairs):
                        if i not in motion:
                            pair.A.motion = pair.B.motion = None
                    return row
                return call('p4_compare', dict(A=group, B=group, weights=meta['weights'],
                                               frames=frames, sequences=sequences,
                                               **({'targeted_checks': meta['checks'],
                                                   'task': 'Compare both sides against these issues. Prefer a clear fix with no substantive regression.'}
                                                  if meta.get('checks') else {})),
                            Comparison, [views[k] for views in (a, b) for k in group],
                            check=validate, judge=True)

            if llm_conc > 1 and len(starts) > 1:
                with ThreadPoolExecutor(max_workers=min(len(starts), llm_conc)) as pool:
                    futs = [pool.submit(contextvars.copy_context().run, run_group, s) for s in starts]
                    rows = [f.result() for f in futs]
            else:
                rows = [run_group(s) for s in starts]
            return aggregate(rows, keys, meta['weights'], flexible=bool(meta.get('flexible')))

        def compare_group(keys):
            return call(
                'v5_compare',
                dict(A=keys, B=keys),
                BlindABVerdict,
                [views[k] for views in (a, b) for k in keys],
                judge=True,
            )

        keys = list(a)
        try:
            return compare_group(keys)
        except SplitComparison:
            rows = []
            for start in range(0, len(keys), 8):
                group = keys[start : start + 8]
                print(
                    f'[V5] blind comparison pairs {start + 1}-{start + len(group)}/{len(keys)}',
                    flush=True,
                )
                rows.append(compare_group(group))
            return combine(rows)

    is_v531_arm = cfg.arm in ('Q0', 'Q1', 'Q2', 'Q3', 'E0', 'E1', 'E2', 'E3')

    def final(brief, views, temporal, view_roles=None):
        schema_cls = SceneV2Verdict if is_v531_arm else Verdict
        payload = dict(brief=brief, views=list(views), temporal=temporal)
        if view_roles is not None:
            payload['view_roles'] = view_roles
        return call(
            'v5_final',
            payload,
            schema_cls,
            views.values(),
            check=lambda verdict: validate_verdict(verdict, brief, views),
            judge=True,
        ).model_dump()

    def _has_live_author() -> bool:
        acfg = (cfg.model_config_frozen or {}).get('author') or {}
        return isinstance(acfg, dict) and all(k in acfg for k in ('model', 'effort', 'timeout_s'))

    def lookdev(ir, view_checks, trial, run_dir, coarse_views=None):
        """LLM-driven S4 Lookdev tuning inspecting actual S3 coarse renders before S4 freeze."""
        if not _has_live_author():
            return None
        ctx, imgs = build_lookdev_context(
            ir=ir,
            trial=trial,
            view_checks=view_checks,
            coarse_views=coarse_views,
        )
        if imgs:
            _record_visual_consumption(
                run,
                stage='v5_lookdev',
                attachments=[{'role': f's3_coarse:{i}', 'index': i, 'path': str(p)} for i, p in enumerate(imgs)],
            )
        if getattr(cfg, 'p4', None) == 'D':
            ctx['environment_review'] = (
                'Use the actual wide and authored views to evaluate sky-ground transitions, '
                'scale cues and layered depth. Preserve brief lighting and temporal readability. '
                'Where supported adjust atmosphere, exposure and sky before lighting is locked. '
                'Do not use haze to conceal geometry or mask missing subjects.')
        adj = call('v5_lookdev', ctx, LookdevAdjustment, images=imgs, once=True)
        updated = apply_lookdev_adjustment(trial, adj)
        write(
            Path(run_dir) / 'v531/s4-lookdev-decision.json',
            {
                'keep_current': adj.keep_current,
                'rationale': adj.rationale,
                'adjustment': adj.model_dump(),
                'before_hash': trial.lookdev_hash(),
                'after_hash': updated.lookdev_hash(),
                'attached_views': ctx['attached_views'],
            },
        )
        return None if adj.keep_current else updated

    def active_query(
        *,
        ir,
        target_id,
        stage,
        router,
        readiness,
        image_executor=None,
        video_executor=None,
        lookdev_hash='',
        source_image_ref=None,
        issues=(),
        score=None,
        target_score=0.85,
        wm1_coverage_summary=None,
        remaining_image_budget=None,
        remaining_video_budget=None,
        first_frame_ref=None,
        instance_id=None,
        **_extra,
    ):
        """Decision-driven active ReferenceRequest hook for live Q2/Q3/E1-E3 runs (routed strictly via ReferenceRouter)."""
        from ..guidance import ProposedDesignDelta, ReferenceRequest

        needs_ref = bool(issues) or (score is not None and score < target_score)
        if not needs_ref:
            return None
        node = next((n for n in ir.nodes if (n.prototype_id == target_id or n.id == target_id)
                     and (instance_id is None or n.id == instance_id)), None)
        if node is None:
            return None

        allow_video = bool(router.policy.allow_video)
        if getattr(cfg, 'p4', None) == 'D' and remaining_video_budget == 0:
            allow_video = False
            if not router.policy.allow_image:
                return None
        purpose = 'WM3' if stage == 'S10' else 'WM2'
        default_modality = 'video' if (router.policy.allow_video and not router.policy.allow_image) else 'image'
        question = f'Resolve visual & material defects on {target_id}: {", ".join(issues) or "below target quality"}'
        unknowns = list(issues) or ['surface_craft', 'material_response']
        req_views = ['hero_front']
        modality: str | None = default_modality

        if _has_live_author():
            q_ctx, q_imgs = build_active_query_context(
                ir=ir,
                target_id=target_id,
                stage=stage,
                issues=list(issues),
                score=score,
                target_score=target_score,
                allow_image=bool(router.policy.allow_image),
                allow_video=allow_video,
                remaining_image_budget=remaining_image_budget,
                remaining_video_budget=remaining_video_budget,
                wm1_coverage_summary=wm1_coverage_summary,
                source_image_ref=source_image_ref,
            )
            if q_imgs:
                _record_visual_consumption(
                    run,
                    stage='v5_active_query',
                    attachments=[{'role': f'target_view:{target_id}', 'index': 0, 'path': q_imgs[0]}],
                )
            decision = call('v5_active_query', q_ctx, ActiveQueryDecision, images=q_imgs, once=True)
            modality = resolve_active_query_modality(
                decision,
                allow_image=bool(router.policy.allow_image),
                allow_video=allow_video,
            )
            log_path = run / 'v531/active-query-decisions.jsonl'
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open('a', encoding='utf-8') as fh:
                fh.write(
                    json.dumps(
                        {
                            'stage': stage,
                            'target_id': target_id,
                            'action': decision.action,
                            'resolved_modality': modality,
                            'rationale': decision.rationale,
                            'question': decision.question,
                            'unknowns': decision.unknowns,
                            'wm1_coverage_summary': wm1_coverage_summary,
                        }
                    )
                    + '\n'
                )
            if modality is None:
                return None
            if decision.question.strip():
                question = decision.question.strip()
            if decision.unknowns:
                unknowns = list(decision.unknowns)
            if decision.requested_views:
                req_views = list(decision.requested_views)

        if modality != 'video' or router.policy.group != 'E3':
            first_frame_ref = None
        req = ReferenceRequest(
            first_frame_ref=first_frame_ref,
            request_id=f'rq-live-active-{stage.lower()}-{target_id}',
            task=node.id,
            world_revision=readiness.current_world_revision,
            source_scene='committed',
            stage=stage,
            purpose=purpose,
            trigger_kind='active',
            question=question,
            known=['committed_whitebox', 'frozen_lookdev'],
            unknown=unknowns,
            already_checked=['hero_front'],
            requested_modality=modality,
            requested_views=req_views,
            preserve=['whitebox_envelope', 'spatial_relations'],
            decision_if_useful=f'Update {target_id} geometry/material craft while preserving whitebox bounds',
            fallback='Continue code-only design refinement',
            source_image_ref=source_image_ref if modality == 'image' else None,
            structure_video_ref=source_image_ref if modality == 'video' else None,
            concrete_defect=', '.join(issues) if (purpose == 'WM3' and issues) else ('below_target_score' if purpose == 'WM3' else None),
            exported_conditions=(
                ['structure_video', 'prompt'] + (['first_frame'] if first_frame_ref else [])
                if modality == 'video'
                else (['rgb'] if source_image_ref else [])
            ),
        )
        rcpt = router.request_design_reference(
            req,
            readiness=readiness,
            image_executor=image_executor,
            video_executor=video_executor,
        )
        if not rcpt.allowed:
            return rcpt, None
        proposal = ProposedDesignDelta(
            design_id=f'design-live-{stage.lower()}-{target_id}',
            request_id=rcpt.request_id,
            source_world_revision=readiness.current_world_revision,
            source_lookdev_hash=lookdev_hash,
            target_node_id=node.id,
            scope='G2',
            decision=f'Apply active {purpose} guidance to resolve {", ".join(issues) or "quality gap"} on {target_id}',
            next_check='l4_mesh_and_blind_ab',
        )
        return rcpt, proposal

    def diagnose(*, ir, world_revision, committed_ws, diagnoser, backend=None, quality=None, target_score=0.85):
        """Real live counterfactual diagnosis hook: negative control + single-variable material edit verified by pixel diff."""
        if not diagnoser.enabled or backend is None:
            return None
        import re as _re

        from ..optimization.counterfactual import (
            DiagnosisTrigger,
            InterventionSpec,
            measure_blender_intervention,
        )

        editable_protos = [
            p.id
            for p in ir.prototypes
            if all(n.editable for n in ir.nodes if n.prototype_id == p.id)
            and (Path(committed_ws) / f'assets/{p.id}.py').is_file()
        ]
        if not editable_protos:
            return None
        if quality is not None:
            eligible = [
                e for pid, e in quality.entries.items()
                if pid in editable_protos and e.material.score is not None
                and e.material.score < target_score and e.evidence_coverage > 0
                and (e.view_count > 1 or e.failed_repairs)
            ]
            if not eligible:
                return None
            target = min(eligible, key=lambda e: (e.material.score, -e.requirement_importance, e.target_id))
            target_pid = target.target_id
        else:
            # Explicit standalone diagnostic, without a pipeline inspection.
            target_pid = max(editable_protos, key=lambda pid: ir.prototype_map()[pid].priority)

        def _mutate_single_material_scalar(diag_copy: Path) -> None:
            src_path = diag_copy / f'assets/{target_pid}.py'
            text = src_path.read_text(encoding='utf-8')
            # Single-variable intervention: shift the first Principled BSDF Base Color or Roughness value.
            m_color = _re.search(
                r"(inputs\['Base Color'\]\.default_value\s*=\s*\(\s*)([0-9.]+)(\s*,\s*[0-9.]+\s*,\s*[0-9.]+\s*,\s*[0-9.]+\s*\))",
                text,
            )
            if m_color:
                old_r = float(m_color.group(2))
                new_r = 0.92 if old_r < 0.65 else 0.12
                updated = text[: m_color.start(2)] + f'{new_r:.2f}' + text[m_color.end(2) :]
                src_path.write_text(updated, encoding='utf-8')
                return
            m_rough = _re.search(r"(inputs\['Roughness'\]\.default_value\s*=\s*)([0-9.]+)", text)
            if m_rough:
                old_v = float(m_rough.group(2))
                new_v = 0.15 if old_v > 0.5 else 0.90
                updated = text[: m_rough.start(2)] + f'{new_v:.2f}' + text[m_rough.end(2) :]
                src_path.write_text(updated, encoding='utf-8')
                return
            # Fallback: append a minimal Principled BSDF Base Color shift wrapper on returned anchor meshes.
            src_path.write_text(
                text
                + "\n\n_cw_orig_build = build\ndef build(instance_spec, collection, root_origin):\n"
                "    import bpy\n"
                "    res = _cw_orig_build(instance_spec, collection, root_origin)\n"
                "    for obj in collection.objects:\n"
                "        if getattr(obj, 'type', None) == 'MESH' and obj.data.materials:\n"
                "            mat = obj.data.materials[0]\n"
                "            if mat and mat.use_nodes and 'Principled BSDF' in mat.node_tree.nodes:\n"
                "                mat.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.92, 0.18, 0.12, 1.0)\n"
                "    return res\n",
                encoding='utf-8',
            )

        trigger = DiagnosisTrigger(
            diagnosis_id=f'diag-{world_revision[:10]}',
            observation_gap=f'material_response:{target_pid}',
            affected_views=['overview_main'],
            prior_local_repair_failures=target.failed_repairs if quality is not None else 0,
            is_global_or_cross_view=quality is None or target.view_count > 1,
        )
        specs = [
            InterventionSpec(
                intervention_id='int-negative-control',
                hypothesis='Verify zero-edit control produces zero pixel change despite PNG metadata jitter',
                variables=['none_control'],
                frozen_controls=['lookdev', 'world_bounds', 'assets'],
                expected_observation='mean_abs_pixel_diff == 0 and visual_changed == False',
            ),
            InterventionSpec(
                intervention_id='int-surface-response',
                hypothesis=f'Single-variable Base Color / Roughness intervention on {target_pid} changes rendered pixels',
                variables=[f'{target_pid}.base_color_or_roughness'],
                frozen_controls=['lookdev', 'world_bounds'],
                expected_observation='mean_abs_pixel_diff > 0.002 and visual_changed == True',
            ),
        ]

        control = None

        def _eval_diag(diag_copy: Path, sp: InterventionSpec):
            nonlocal control
            is_control = sp.intervention_id == 'int-negative-control'
            before_m, after_m = measure_blender_intervention(
                backend,
                diag_copy,
                ir,
                run / 'v531/diag-renders' / world_revision[:10] / sp.intervention_id,
                apply_edit_fn=(lambda _p: None) if is_control else _mutate_single_material_scalar,
            )
            changed = bool(after_m.get('visual_changed', False))
            if is_control:
                control = (before_m['pixel_sha256'], after_m['mean_abs_pixel_diff'], changed)
                return (
                    before_m,
                    after_m,
                    'ambiguous' if changed else 'ruled_out',
                    f'negative_control_pixel_diff={after_m.get("mean_abs_pixel_diff", 0.0)}',
                )
            if control is None or control[2] or before_m['pixel_sha256'] != control[0]:
                return before_m, after_m, 'ambiguous', 'unstable negative control or baseline'
            excess = after_m['mean_abs_pixel_diff'] - control[1]
            return (
                before_m,
                after_m,
                ('supported' if excess > 0.002 else 'ambiguous') if changed else 'ruled_out',
                f'pixel_diff={after_m.get("mean_abs_pixel_diff", 0.0)},frac={after_m.get("changed_pixel_fraction", 0.0)}',
            )

        return diagnoser.run_diagnosis(
            trigger=trigger,
            world_revision=world_revision,
            committed_ws=committed_ws,
            interventions=specs,
            evaluate_intervention_fn=_eval_diag,
        )

    def joint_edit(*, ir, world_revision, committed_ws, revision_store, coordinator, backend=None):
        """Real live multi-object joint transaction hook: coupled selection, real views, non-empty check & 4 distinct verifiers."""
        if not coordinator.enabled or backend is None:
            return None
        from ..optimization.joint_transaction import JointMemberTask, JointTransactionSpec
        from .inspector import verify_rendered_frame

        editable_set = {
            p.id
            for p in ir.prototypes
            if all(n.editable for n in ir.nodes if n.prototype_id == p.id)
        }
        node_to_proto = {n.id: n.prototype_id for n in ir.nodes if n.prototype_id in editable_set}

        # Select genuinely coupled editable prototypes (spatial_relations first, then same-region neighbors).
        pair: list[str] = []
        for rel in ir.spatial_relations:
            p_sub = node_to_proto.get(rel.subject)
            p_tgt = node_to_proto.get(rel.target)
            if p_sub and p_tgt and p_sub != p_tgt:
                pair = [p_sub, p_tgt]
                break
        if len(pair) < 2:
            by_region: dict[str, list[str]] = {}
            for n in ir.nodes:
                if n.prototype_id in editable_set:
                    lst = by_region.setdefault(n.region, [])
                    if n.prototype_id not in lst:
                        lst.append(n.prototype_id)
            for _rid, pids in sorted(by_region.items()):
                if len(pids) >= 2:
                    pair = pids[:2]
                    break
        if len(pair) < 2:
            return None

        # Capture real before-edit views so joint authors receive genuine visual attachments.
        baseline_gate = backend.validate_gates(committed_ws, run / 'v531/joint-before-gates', ir=ir)
        if not baseline_gate.passed:
            return None
        bcap = backend.capture_views_and_masks(committed_ws, run / 'v531/joint-before-views', ir=ir)
        before_views = dict(bcap.rgb_paths)

        before_bytes = {
            pid: (Path(committed_ws) / f'assets/{pid}.py').read_bytes()
            for pid in pair
            if (Path(committed_ws) / f'assets/{pid}.py').is_file()
        }

        spec = JointTransactionSpec(
            tx_id=f'joint-{world_revision[:10]}',
            parent_owner='scene_root',
            members=[
                JointMemberTask(
                    member_id=pid,
                    allowed_paths=[f'assets/{pid}.py'],
                    objective=f'Jointly harmonize {pid} with coupled neighbor',
                )
                for pid in pair
            ],
            regression_views=list(before_views.keys()) or ['overview_main'],
        )

        def _verify_four_distinct(cand_ws: Path) -> tuple[bool, dict[str, bool], str]:
            # 1. local: every participating module genuinely edited and compiles cleanly.
            local_ok = True
            for pid in pair:
                fp = cand_ws / f'assets/{pid}.py'
                if not fp.is_file():
                    local_ok = False
                    break
                data = fp.read_bytes()
                if pid in before_bytes and data == before_bytes[pid]:
                    local_ok = False
                    break
                try:
                    compile(data.decode('utf-8'), str(fp), 'exec')
                except SyntaxError:
                    local_ok = False
                    break

            # 2. regional: Blender reopen + spatial/clearance gates pass.
            gate = backend.validate_gates(cand_ws, run / 'v531/joint-gates', ir=ir)
            regional_ok = bool(gate.passed)

            # 3. global: real post-edit views are readable and coupled nodes stay visible.
            global_ok = False
            if regional_ok:
                acap = backend.capture_views_and_masks(
                    cand_ws, run / 'v531/joint-after-views', ir=ir, cameras=bcap.cameras
                )
                frame_ok = bool(acap.rgb_paths) and all(
                    verify_rendered_frame(Path(vp), camera_name=vn, formal=True).status
                    not in ('scene_defect', 'capture_failure')
                    for vn, vp in acap.rgb_paths.items()
                )
                coupled_nodes = [n.id for n in ir.nodes if n.prototype_id in pair]
                vis_ok = all(
                    (acap.coverage.get(nid) or {}).get('pixels', 0) > 0 for nid in coupled_nodes
                ) if coupled_nodes else True
                global_ok = frame_ok and vis_ok and _changed_members(bcap, acap, node_to_proto, pair) == set(pair)

            # 4. motion: temporal samples exist and cameras/motions remain valid.
            def tracks(report):
                data = report.checks['blender_reopen_and_bvh']
                return [
                    (sample['frame'], sample['cameras'], sample['motion'])
                    for sample in data['samples']
                ]

            samples = tracks(gate)
            motion_ok = bool(samples) and samples == tracks(baseline_gate)

            checks = {
                'local': local_ok,
                'regional': regional_ok,
                'global': global_ok,
                'motion': motion_ok,
            }
            all_ok = all(checks.values())
            msg = 'four_distinct_joint_checks_passed' if all_ok else f'joint_check_failed:{checks}:{gate.errors}'
            return all_ok, checks, msg

        return coordinator.execute_joint(
            spec=spec,
            committed_ws=committed_ws,
            revision_store=revision_store,
            member_executors={
                pid: (
                    lambda cand_ws, p_id=pid: author(
                        {
                            'allowed_paths': [f'assets/{p_id}.py'],
                            'real_views': before_views,
                            'mode': 'code_only',
                            'joint_partner': [x for x in pair if x != p_id],
                        },
                        cand_ws,
                    )
                )
                for pid in pair
            },
            joint_verifier=_verify_four_distinct,
        )

    def plan_video_trajectory(context: dict[str, Any], images: list[str]) -> VideoTrajectorySpec:
        if images:
            _record_visual_consumption(
                run,
                stage='v5_video_camera',
                attachments=[{'role': f'scene_view:{i}', 'index': i, 'path': str(p)} for i, p in enumerate(images)],
            )
        return call('v5_video_camera', context, VideoTrajectorySpec, images=images)

    def review_video_trajectory(context: dict[str, Any], images: list[str]) -> VideoTrajectoryReview:
        if images:
            _record_visual_consumption(
                run,
                stage='v5_video_camera_review',
                attachments=[{'role': f'traj_preview:{i}', 'index': i, 'path': str(p)} for i, p in enumerate(images)],
            )
        return call('v5_video_camera_review', context, VideoTrajectoryReview, images=images, once=True)

    def plan_image_camera(context: dict[str, Any], images: list[str]) -> StillCameraSpec:
        if images:
            _record_visual_consumption(
                run,
                stage='v5_image_camera',
                attachments=[{'role': f'scene_view:{i}', 'index': i, 'path': str(p)} for i, p in enumerate(images)],
            )
        return call('v5_image_camera', context, StillCameraSpec, images=images)

    def review_image_camera(context: dict[str, Any], images: list[str]) -> StillCameraReview:
        if images:
            _record_visual_consumption(
                run,
                stage='v5_image_camera_review',
                attachments=[{'role': f'still_preview:{i}', 'index': i, 'path': str(p)} for i, p in enumerate(images)],
            )
        return call('v5_image_camera_review', context, StillCameraReview, images=images, once=True)

    return V5Drivers(
        live_media=not cached_only,
        intent_fn=intent,
        requirements_fn=lambda ctx: call('v5_requirements', ctx, Inventory, check=lambda obj: obj.validate_ids(ctx)),
        wm0_plan_fn=lambda ctx: (call('p9_wm0', ctx, P9ConceptPlan)
                                 if getattr(cfg, 'p9', False) else call('v5_wm0_plan', ctx, WM0ConceptPlan)),
        plan_fn=plan,
        subdivide_call=subdivide,
        coarse_hero_fn=coarse,
        repair_coarse_fn=lambda ir, plan, prior, error, attempt: coarse(
            ir, plan, prior=prior, error=error
        ),
        author_global_fn=author,
        author_hero_fn=author,
        author_region_fn=author,
        author_boundary_fn=author,
        observation_fn=call,
        inspect_fn=inspect,
        ab_judge_fn=compare,
        independent_judge_fn=final,
        active_query_fn=active_query,
        lookdev_fn=lookdev,
        diagnose_fn=diagnose,
        joint_edit_fn=joint_edit,
        plan_video_trajectory_fn=plan_video_trajectory,
        review_video_trajectory_fn=review_video_trajectory,
        plan_image_camera_fn=plan_image_camera,
        review_image_camera_fn=review_image_camera,
    )
