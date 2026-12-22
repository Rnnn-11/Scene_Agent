"""Serial, content-bound task queue. The existing adapter owns live reservations and receipts."""
import tempfile
from functools import partial
from pathlib import Path

from pydantic import ValidationError

from ..adapters.codex import CodexAgent
from ..contracts import Strict
from ..ledger import is_track_only
from ..scene_records import artifact, verify_artifact
from ..workspace import Failure, canonical, digest, filehash, read, write
from .compiler import FACADES, SDK, SPECIALISTS, compile_modules
from .graph import World
from .media import references
from .syntax import check_module


class Module(Strict):
    source: str


def configure(cfg):
    cfg.update(world3=True, coverage_repair=True, review_layout_media=True,
               world_sdk_sha256=filehash(SDK))
    cfg.setdefault('layout_proposals', [])
    return cfg


def _call(run, cfg, name, stage, payload, images, schema, *, validate=None):
    job = run / 'world/tasks' / name
    refs = [artifact(run, p).model_dump() for p in images]
    request = dict(stage=stage, payload=payload, images=refs, model=cfg['codex'],
                   sdk=filehash(SDK), schema=schema.model_json_schema(),
                   prompt=filehash(Path(__file__).parents[1]/'prompts'/(stage+'.md')))
    key = digest(canonical(request))
    if (job/'request.json').exists() and read(job/'request.json') != request:
        raise Failure('stale_revision', name)
    done = job/'done.json'
    if done.exists():
        receipt = read(done)
        if receipt['key'] != key:
            raise Failure('stale_revision', name)
        cached = schema.model_validate(read(verify_artifact(run, receipt['output'])))
        return (cached, validate(cached)) if validate else cached
    write(job/'request.json', request)
    write(job/'state.json', dict(status='running', key=key))
    try:
        agent = CodexAgent({**cfg, 'codex': {**cfg['codex'], 'shell_tool': False}}, True)
        inputs = payload
        for attempt in range(3):
            call = job / ('call' if not attempt else f'repair-{attempt}')
            with tempfile.TemporaryDirectory() as tmp:
                response = agent.invoke(stage, Path(tmp), call, inputs, images=images,
                                        schema=schema.model_json_schema())
            try:
                result = schema.model_validate(response)
                validated = validate(result) if validate else None
            except (ValidationError, Failure) as exc:
                if not cfg.get('specialists'):
                    raise
                issue = dict(attempt=attempt, error=str(exc)[:1600], previous=response)
                write(job / f'rejected-{attempt}.json', issue)
                if attempt == 2:
                    raise Failure('invalid_specialist_output', f'{name}: {issue["error"]}') from exc
                inputs = {**payload, 'validation_feedback': issue}
                continue
            if schema is not Module:
                break
            source, error = check_module(result.source, job / f'syntax-{attempt}.json')
            if (not error and stage == 'world_animation' and 'update' not in source):
                error = 'Attach a deterministic userData.update(t, dt) to the returned Object3D.'
            if not error:
                result = Module(source=source)
                break
            if attempt == 2:
                raise Failure('invalid_module', f'{name}: {error[:400]}')
            inputs = {**payload, 'syntax_repair': {
                'instruction': 'Fix only the reported error. Preserve the scene and return the complete module. Use ASCII digits in numeric literals.',
                'source': source, 'diagnostic': error[:2000], 'attempt': attempt + 1}}
        write(job/'result.json', result.model_dump())
        write(done, dict(key=key, output=artifact(run,job/'result.json').model_dump()))
        write(job/'state.json', dict(status='generated', key=key))
        return (result, validated) if validate else result
    except Exception as exc:
        write(job/'state.json', dict(status='blocked', key=key, reason=str(exc)[:500]))
        raise


def schedule(run, plan, case, cfg, images):
    if cfg['world_sdk_sha256'] != filehash(SDK):
        raise Failure('stale_revision', 'SDK changed')
    images, roles = references(run, images, motion=True)
    context = dict(reference_roles=roles, prompt=case['prompt'], requirements=case['must_have'], plan=plan.model_dump())
    if cfg.get('world_library'):
        context['optional_recipes'] = cfg['world_library']
    layers = {}
    designs, extra = None, []
    if cfg.get('specialists'):
        if not cfg.get('world4') or cfg['specialists'] != filehash(SPECIALISTS):
            raise Failure('stale_revision', 'Specialist runtime changed')
        track_only = is_track_only(cfg.get('budgets', {}))
        context['delegation'] = (
            'Plan non-overlapping, fully contained house volumes. Districts may adjust local poses '
            'and decompose groups later. Use building for every suitable house, including rear rows. '
            'The environment team owns key and fill lights, motion authors own moving objects. '
            'The assembler owns routes, sky and terrain.'
            + ('' if track_only else ' Keep custom and motion tasks within the call ceiling.')
        )
    if cfg.get('world4'):
        from .atlas import BRIEF, LayerWorld
        if cfg['facades_sha256'] != filehash(FACADES):
            raise Failure('stale_revision', 'Building geometry changed')
        context['spatial_contract'] = BRIEF
        if not is_track_only(cfg.get('budgets', {})):
            context['author_call_ceiling'] = max(0, cfg['budgets']['model_calls'] - 4
                                                 - int(bool(cfg['layout_proposals'])))
            if cfg.get('specialists'):
                context['author_call_ceiling'] = max(0, context['author_call_ceiling'] - 2*len(plan.regions) - 2)
        if cfg.get('specialists'):
            layered, _ = _call(run, cfg, 'director', 'world_director', context, images, LayerWorld,
                               validate=lambda draft: draft.order(plan))
        else:
            layered = _call(run, cfg, 'director', 'world_director', context, images, LayerWorld)
        world, layers = layered.split()
    else:
        world = _call(run,cfg,'director','world_director',context,images,World)
    if cfg.get('specialists'):
        from .specialists import design_world

        world, designs, extra = design_world(run, plan, case, world, layers, images, partial(_call, run, cfg))
    order = world.order(plan)
    base = run/'world'
    write(base/'graph.json',world.model_dump())
    if layers:
        write(base / 'layers.json', layers)
    tasks, custom = [], {}
    for node in order:
        role = {'custom':'asset', 'motion':'motion', 'group':'district'}.get(node.kind,node.kind)
        if designs:
            role = {'motion': 'animation', 'building': 'building', 'group': 'district',
                    'path': 'district', 'tree': 'environment'}.get(node.kind, 'asset')
        task = dict(id=node.id, role=role, parent=node.parent, region=node.region,
                    children=[p.id for p in order if p.parent==node.id],
                    module=node.path if node.kind!='group' else None, checks=node.checks)
        if layers:
            task['layer'] = layers[node.id]
        if node.kind in ('custom','motion'):
            local, labels = references(run, images, node.region, node.kind=='motion')
            payload = dict(role=role,reference_roles=labels,task=node.model_dump(),style=world.style,
                           neighbors=[p.model_dump() for p in order if p.region==node.region and p.id!=node.id],
                           relations=plan.spatial_relations, requirements=case['must_have'],sdk=SDK.read_text())
            if layers:
                payload['spatial_contract'] = dict(layer=layers[node.id], requirements=BRIEF)
            stage = 'world_author'
            if designs:
                payload['environment'] = designs['environment']
                neighbors = next(r.neighbors for r in plan.regions if r.id == node.region)
                payload['adjacent'] = [p.model_dump() for p in order
                                       if p.region in neighbors]
                if node.kind == 'motion':
                    stage = 'world_animation'
            custom[node.id] = _call(run, cfg, 'author-'+node.id, stage, payload, local, Module).source
        if designs and node.kind == 'building':
            task['checks'] = [*node.checks, *designs['buildings'][node.id]['checks']]
        tasks.append(task)
    modules = compile_modules(world, plan, custom, facades=bool(layers), designs=designs)
    for task in tasks:
        if task['module']:
            task['sha256'] = digest(modules[task['module']].encode())
    write(base/'queue.json',dict(concurrency=1, order='bottom-up',tasks=tasks))
    for rel, source in modules.items():
        path=base/'modules'/rel
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(source)
    return [*extra, base/'graph.json',base/'queue.json', *([base/'layers.json'] if layers else []),*sorted((base/'modules').rglob('*.js')),
            *sorted((base/'tasks').glob('*/*.json'))]


def mount(run, ws, payload, install_modules, *, specialists=False):
    from .compiler import install
    base = run/'world/modules'
    modules = {p.relative_to(base).as_posix():p.read_text() for p in base.rglob('*.js')}
    if install_modules:
        install(ws,modules)
    payload['world_assembly'] = dict(
        graph=read(run/'world/graph.json'), owned_modules=sorted(modules),
        contract="Import {mountWorld} from './assets/cw3_assembly.js' in src/scene.js. "
        "After adding all zone roots to scene with userData.c3d_zone set to their exact native names, "
        "call const tickWorld=mountWorld(THREE,scene) once. Call tickWorld(t,dt) from update. "
        "Leave owned modules intact. Implement the remaining native assets, environment, zone structure, "
        "lighting and camera routes. Avoid duplicating mounted objects. Keep accessible buildings out of env.js.")
    decisions = run / 'world/specialists.json'
    if specialists:
        design = read(decisions)
        payload['world_assembly'].update(
            environment=design['environment'],
            districts=[dict(region=d['region'], rationale=d['design']['rationale']) for d in design['districts']],
            lighting_contract='mountWorld installs the directional key and hemisphere fill. '
            'Do not duplicate them. Use tickWorld.lighting.sun for shadows. Implement terrain, '
            'sky, fog and reflection maps according to the environment design. Preserve component IDs.')
        wb = run / 'world/whitebox/review.json'
        if wb.is_file():
            advisories = read(wb).get('advisories') or []
            if advisories:
                payload['world_assembly']['whitebox_advisories'] = advisories
    return {rel:digest(source.encode()) for rel,source in modules.items()}


def check_bindings(world, plan, capture):
    registry = {}
    for row in capture['registry']:
        oid = row['object_id']
        if oid in registry:
            raise Failure('invalid_registry', f'duplicate object ID: {oid}')
        registry[oid] = row
    zones = {r.id: r.zone for r in plan.regions}
    errors = []
    for n in world.order(plan):
        if n.kind == 'group':
            continue
        row = registry.get(n.oid)
        if row is None:
            errors.append(f'{n.oid}: missing anchor')
            continue
        if row.get('zone_id') != zones[n.region]:
            errors.append(f'{n.oid}: expected zone {zones[n.region]}')
        # Registry paths include dependencies. Edit authority remains scoped
        # to node.path by coverage_repair, never to the registry list.
        paths = row.get('edit_paths')
        if not isinstance(paths, list) or paths.count(n.path) != 1:
            errors.append(f'{n.oid}: expected one occurrence of {n.path}')
        if not row.get('world_aabb_m'):
            errors.append(f'{n.oid}: missing world bounds')
    if errors:
        raise Failure('unassembled_tasks', '; '.join(errors))
