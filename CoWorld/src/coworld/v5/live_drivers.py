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
from ..workspace import Failure, canonical, digest, filehash, lock, read
from ..world.ir import WorldIR
from ..world.massing import ir_conflicts
from ..world.style import StyleBible
from .evidence import Verdict
from .pipeline import V5Drivers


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


def make_live_drivers(run, cfg, *, cached_only=False):
    run = Path(run).resolve()

    def call(stage, context, schema, images=(), *, judge=False, check=None):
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
            for retry in range(1 if judge else cfg.max_failed_repairs + 1):
                log = run / 'calls' / stage / key / str(retry)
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
                    raw = agent.invoke(
                        stage,
                        root,
                        log,
                        payload,
                        images=attachments,
                        role=role,
                        target_id=key,
                    )
                try:
                    response = schema.model_validate(
                        json.loads(raw) if isinstance(raw, str) else raw
                    )
                    return check(response) if check else response
                except (ValueError, Failure) as exc:
                    if cached_only:
                        print('Rejected', str(exc)[:1000])
                    if judge or retry == cfg.max_failed_repairs:
                        raise Failure(
                            'invalid_score' if judge else 'invalid_response',
                            f'{stage}: {str(exc)[:1000]}',
                        ) from exc
                    payload = dict(payload, validation_error=str(exc)[:2000])
        raise Failure('invalid_response', stage)

    def intent(brief):
        def anchored(response):
            if response.prompt != brief['prompt'] or not response.items:
                raise Failure('invalid_intent', 'copy prompt exactly')
            return response

        return call('v5_intent', brief, SceneIntent, check=anchored)

    def plan(prompt, context, folder, ledger):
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
                    from .mooring import route_lines

                    repaired = route_lines(scene, proposal.plan, errors, debug=cached_only)
                if repaired is None:
                    raise Failure('invalid_ir', str(errors[:8]))
                repaired.validate_tree(proposal.plan, allow_pending_groups=pending)
                for old, new in zip(scene.nodes, repaired.nodes[:len(scene.nodes)], strict=True):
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

        return call('v5_plan', context, Proposal, check=validate)

    def subdivide(name, stage, context, images, schema, validate):
        return call('v5_subdivide', context, schema, check=lambda draft: (draft, validate(draft)))

    def modules(context, allowed, images=(), required=False):
        def validate(out):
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
            dict(context, allowed_paths=sorted(allowed), kit=PARAMETRIC_KIT_PY, require_all=required),
            Modules,
            images,
            check=validate,
        )

    def coarse(ir, plan, *_, prior=None, error=None):
        ids = {p.id for p in ir.prototypes if p.authoring_mode != 'parametric'}
        if not ids:
            return {}
        case = read(run / 'case.json')
        return modules(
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
            required=True,
        )

    def inspect(ir, cap, folder, ledger):
        views = cap['rgb_paths']
        payload = dict(
            scene=ir.model_dump(),
            requirements=read(run / 'case.json').get('must_have', []),
            views=list(views),
            coverage=cap['coverage'],
        )

        def validate(out):
            valid = (
                {n.id for n in ir.nodes}
                | set(ir.prototype_map())
                | {'region/' + n.region for n in ir.nodes}
            )
            if out.scores.keys() - valid:
                raise Failure('invalid_inspection', 'unknown target')
            return {key: val.model_dump() for key, val in out.scores.items()}

        return call('v5_inspect', payload, Inspection, views.values(), check=validate)

    def author(packet, ws):
        allowed = set(packet['allowed_paths'])
        views = packet['real_views']
        case = read(run / 'case.json')
        payload = dict(
            packet,
            brief={
                k: case[k] for k in ('prompt', 'must_have', 'dimensions_m', 'constraints') if k in case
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
        return call(
            'v5_compare',
            dict(A=list(a), B=list(b)),
            BlindABVerdict,
            [*a.values(), *b.values()],
            judge=True,
        )

    def final(brief, views, temporal):
        return call(
            'v5_final',
            dict(brief=brief, views=list(views), temporal=temporal),
            Verdict,
            views.values(),
            judge=True,
        ).model_dump()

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
    )
