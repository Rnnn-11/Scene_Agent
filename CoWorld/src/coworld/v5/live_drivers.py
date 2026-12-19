"""Serial Codex drivers. Only validated text is applied to the disposable Blender sources."""

import json
import tempfile
from pathlib import Path

from PIL import Image
from pydantic import Field

from ..adapters.codex import CodexAgent
from ..backends.blender import PARAMETRIC_KIT_PY
from ..contracts import Strict
from ..optimization import BlindABVerdict
from ..scene_records import SceneIntent, ScenePlan
from ..workspace import Failure, canonical, digest, filehash, lock, read, write
from ..world.ir import WorldIR
from ..world.massing import ir_conflicts
from ..world.style import StyleBible
from .evidence import Verdict, validate_verdict
from .local_patch import PlanPatch, apply_patch, patch_context
from .pipeline import V5Drivers
from .visual_calls import (
    SplitComparison,
    combine,
    coverage_summary,
    disconnected,
    merge_inspections,
    sheets,
)


class Proposal(Strict):
    plan: ScenePlan
    ir: WorldIR
    style: StyleBible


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


def make_live_drivers(run, cfg, *, cached_only=False):
    run = Path(run).resolve()

    def call(
        stage, context, schema, images=(), *, judge=False, check=None, candidates=None, once=False
    ):
        role = 'independent_judge' if judge else 'coworld'
        config = cfg.model_config_frozen['judge' if judge else 'author']
        if not all(k in config for k in ('model', 'effort', 'timeout_s')):
            raise Failure('invalid_config', 'incomplete model settings')
        agent = CodexAgent(
            dict(codex=dict(config, shell_tool=False), budgets=dict(budget_mode='track_only')), True
        )
        payload = dict(input=context, response_schema=schema.model_json_schema())
        images = [Path(p) for p in images]

        with tempfile.TemporaryDirectory() as tmp, lock(run.parent / '.v5-model.lock'):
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
            if not cached_only and (not first.exists() or disconnected(first)):
                if stage == 'v5_compare' and len(attachments) > 16:
                    raise SplitComparison
                labels = context.get('views') or context.get('real_views') or []
                if stage in ('v5_build', 'v5_inspect', 'v5_final') and len(labels) > (
                    8 if stage == 'v5_inspect' else 32
                ):
                    tiled, layout = sheets(attachments[: len(labels)], labels, root)
                    attachments = tiled + attachments[len(labels) :]
                    payload['view_sheets'] = layout
                    payload['image_instruction'] = (
                        'Each sheet contains original renders in row-major order. '
                        'Use individual view IDs. Ignore empty cells. Any reference stays separate.'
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
                    for transport in range(2):
                        dest = log if transport == 0 else log / 'stream-retry'
                        if transport == 0 and attachments and disconnected(dest):
                            continue
                        try:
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
                            if (
                                transport
                                or not attachments
                                or exc.code != 'blocked_live'
                                or not disconnected(dest)
                            ):
                                raise
                response = None
                try:
                    response = schema.model_validate(
                        json.loads(raw) if isinstance(raw, str) else raw
                    )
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
        candidates = []

        def validate(proposal):
            scene = proposal.ir
            pending = any(n.needs_subdivision for n in scene.nodes)
            if cached_only:
                from .plan_repair import diagnose_tree

                diagnose_tree(scene)
            scene.validate_tree(proposal.plan, allow_pending_groups=pending)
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

                repaired = align(scene, proposal.plan, errors, debug=cached_only)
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

        try:
            return call('v5_plan', context, Proposal, check=validate, candidates=candidates)
        except Failure as exc:
            if exc.code != 'invalid_response' or not candidates:
                raise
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
                best, errors = apply_patch(best, errors, patch)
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

        return call(
            'v5_build',
            dict(
                context, allowed_paths=sorted(allowed), kit=PARAMETRIC_KIT_PY, require_all=required
            ),
            Modules,
            images,
            check=validate,
        )

    def coarse(ir, plan, *_, prior=None, error=None):
        ids = {p.id for p in ir.prototypes if p.authoring_mode != 'parametric'}
        if not ids:
            return {}
        case = read(run / 'case.json')
        updates = modules(
            dict(
                brief={
                    k: case[k]
                    for k in ('prompt', 'must_have', 'dimensions_m', 'constraints')
                    if k in case
                },
                scene=ir.model_dump(),
                previous=prior,
                error=error,
            ),
            ids,
            required=prior is None,
        )
        return {**(prior or {}), **updates}

    def inspect(ir, cap, folder, ledger):
        views = cap['rgb_paths']
        names = list(views)
        if not names:
            raise Failure('invalid_capture', 'inspection requires real renders')
        requirements = read(run / 'case.json').get('must_have', [])
        scene = ir.model_dump()

        def validate(out):
            valid = (
                {n.id for n in ir.nodes}
                | set(ir.prototype_map())
                | {'region/' + n.region for n in ir.nodes}
            )
            if out.scores.keys() - valid:
                raise Failure('invalid_inspection', 'unknown target')
            return {key: val.model_dump() for key, val in out.scores.items()}

        batches = []
        # At most eight 3x3 sheets per request. Preserve every original view.
        count = (len(names) + 71) // 72
        width = (len(names) + count - 1) // count
        for start in range(0, len(names), width):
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
            batches.append(
                call(
                    'v5_inspect',
                    payload,
                    Inspection,
                    [views[name] for name in group],
                    check=validate,
                )
            )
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
        images = list(views.values())
        if packet.get('qwen_reference'):
            ref = packet['qwen_reference']
            images.append(ref['target_image'])
            payload['qwen_reference'] = dict(ref, target_image='last attachment')
        for path, source in modules(payload, allowed, images).items():
            (ws / path).write_text(source)

    def compare(a, b, meta):
        if not a or list(a) != list(b):
            raise Failure('invalid_capture', 'A/B view keys must match in order')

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

    def final(brief, views, temporal):
        return call(
            'v5_final',
            dict(brief=brief, views=list(views), temporal=temporal),
            Verdict,
            views.values(),
            check=lambda verdict: validate_verdict(verdict, brief, views),
            judge=True,
        ).model_dump()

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
        **_extra,
    ):
        """Decision-driven active ReferenceRequest hook for live Q2/Q3 runs (routed strictly via ReferenceRouter)."""
        from ..guidance import ProposedDesignDelta, ReferenceRequest

        needs_ref = bool(issues) or (score is not None and score < target_score)
        if not needs_ref:
            return None
        node = next((n for n in ir.nodes if n.prototype_id == target_id or n.id == target_id), None)
        if node is None:
            return None
        modality = 'video' if (router.policy.allow_video and not router.policy.allow_image) else 'image'
        purpose = 'WM3' if stage == 'S10' else 'WM2'
        req = ReferenceRequest(
            request_id=f'rq-live-active-{stage.lower()}-{target_id}',
            task=node.id,
            world_revision=readiness.current_world_revision,
            source_scene='committed',
            stage=stage,
            purpose=purpose,
            trigger_kind='active',
            question=f'Resolve visual & material defects on {target_id}: {", ".join(issues) or "below target quality"}',
            known=['committed_whitebox', 'frozen_lookdev'],
            unknown=list(issues) or ['surface_craft', 'material_response'],
            already_checked=['hero_front'],
            requested_modality=modality,
            requested_views=['hero_front'],
            preserve=['whitebox_envelope', 'spatial_relations'],
            decision_if_useful=f'Update {target_id} geometry/material craft while preserving whitebox bounds',
            fallback='Continue code-only design refinement',
            source_image_ref=source_image_ref,
            concrete_defect=', '.join(issues) if (purpose == 'WM3' and issues) else ('below_target_score' if purpose == 'WM3' else None),
            exported_conditions=['rgb'] if source_image_ref else [],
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

    return V5Drivers(
        intent_fn=intent,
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
        inspect_fn=inspect,
        ab_judge_fn=compare,
        independent_judge_fn=final,
        active_query_fn=active_query,
    )
