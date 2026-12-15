"""Resumable free-prompt construction using existing native probes and snapshots."""
import shutil
import subprocess
import tempfile
from pathlib import Path

from .adapters.codex import CodexAgent
from .case_import import init_args, load_case
from .scene_adapter import ThreeSceneAdapter
from .scene_layout import propose_layouts
from .scene_records import (BlockoutReview, DeliveryManifest, Finding, LayoutProposal,
    RunState, SceneCandidate, SceneIntent, ScenePlan, SceneValidationReport,
    artifact, handoff, verify_artifact, verify_handoffs)
from .workspace import (Failure, canonical, copy_source, describe, digest, filehash,
    lock, materialize_internal_symlinks, read, snapshot, verified, write)


def _timed_out_edit(log, stage, images, cfg):
    """A timeout may leave source, but never a successful model receipt."""
    if not (log / 'pending.json').is_file() or (log / 'receipt.json').exists():
        return False
    if not (log / 'invocation.json').is_file():
        return False
    invocation = read(log / 'invocation.json')
    if (invocation.get('status'), invocation.get('error_type')) != ('uncertain', 'TimeoutExpired'):
        return False
    if read(log / 'pending.json').get('status') != 'pending':
        raise Failure('reconcile_required', f'Unexpected reservation state: {log}')
    expected = {
        'stage': stage, 'model': cfg['codex']['model'], 'effort': cfg['codex']['effort'],
        'prompt_sha256': filehash(log / 'prompt.txt'),
        'images': [image.name for image in images],
        'image_sha256': [filehash(image) for image in images],
    }
    if any(invocation.get(k) != value for k, value in expected.items()):
        raise Failure('stale_revision', f'Timed-out call inputs changed: {log}')
    return True


def _isolate_timeout(run, dest, log, plan_ws):
    ws = dest / 'workspace'
    protected = {'spec.json': plan_ws / 'spec.json', 'plan.json': plan_ws / 'plan.json',
                 'scene-plan.json': run / 'scene-plan.json'}
    for name, original in protected.items():
        if not (ws / name).is_file() or filehash(ws / name) != filehash(original):
            raise Failure('protected_change', f'Timed-out edit changed {name}')
    entry = ws / 'src/scene.js'
    if not entry.is_file() or not entry.read_bytes().strip():
        raise Failure('reconcile_required', f'Timed-out call has no scene entry: {log}')
    hashes = describe(ws)
    recovered = dest / 'timeout-source'
    if not recovered.exists():
        with tempfile.TemporaryDirectory(dir=dest) as folder:
            copy = Path(folder) / 'workspace'
            copy_source(ws, copy)
            if describe(copy) != hashes:
                raise Failure('stale_revision', 'Timed-out source changed during isolation')
            copy.rename(recovered)
    elif describe(recovered) != hashes:
        raise Failure('stale_revision', 'Timed-out source differs from isolated copy')
    write(dest / 'timeout.json', {
        'status': 'uncertain', 'action': 'validate_isolated_source', 'source': hashes,
        'invocation': artifact(run, log / 'invocation.json').model_dump(),
        'pending': artifact(run, log / 'pending.json').model_dump(),
    })
    return recovered


def generate_scene(run, prompt, cfg, *, live=False, resume=False, prepare_only=False, case_id=None):
    run.mkdir(parents=True, exist_ok=True)
    with lock(run / '.generate.lock'):
        return _generate(run, prompt, cfg, live=live, resume=resume, prepare_only=prepare_only, case_id=case_id)


def _generate(run, prompt, cfg, *, live, resume, prepare_only, case_id):
    state_path = run / 'generation-state.json'
    checkpoints = {}
    if state_path.exists():
        if not resume:
            raise Failure('run_exists', 'use generate --resume')
        state = RunState.model_validate(read(state_path))
        stored = (run / 'prompt.txt').read_text()
        if prompt is not None and prompt != stored:
            raise Failure('stale_revision', 'prompt changed')
        prompt = stored
        case = read(run / 'case.json')
        if case_id is not None and case_id != case['case_id']:
            raise Failure('stale_revision', 'case changed')
        if 'blob_sha' in case['provenance']:
            registered = load_case(case['case_id'], repo=Path(cfg['verse']))
            if registered != case or registered['prompt'] != prompt:
                raise Failure('stale_revision', 'registered case changed')
        if digest(prompt.encode()) != state.prompt_sha256 or digest(canonical(cfg)) != state.config_sha256:
            raise Failure('stale_revision', 'prompt or generation configuration changed')
        verify_handoffs(run)
        for stage in state.completed:
            refs = read(run / 'checkpoints' / (stage + '.json'))
            checkpoints[stage] = [verify_artifact(run, ref) for ref in refs]
    else:
        if resume:
            raise Failure('missing_run', str(run))
        if case_id and prompt is not None:
            raise Failure('invalid_prompt', '--prompt and --case are mutually exclusive')
        case = load_case(case_id, repo=Path(cfg['verse'])) if case_id else None
        if case:
            if (case['track'], case['language']) != ('scene', 'scene_threejs'):
                raise Failure('unsupported_case', case_id)
            prompt = case['prompt']
        if not prompt or not prompt.strip():
            raise Failure('invalid_prompt', 'a nonempty --prompt or --case is required')
        if any(p.name != '.generate.lock' for p in run.iterdir()):
            raise Failure('run_exists', str(run))
        (run / 'prompt.txt').write_text(prompt)
        write(run / 'generation-config.json', cfg)
        state = RunState(prompt_sha256=digest(prompt.encode()), config_sha256=digest(canonical(cfg)),
            status='prepared', stage='intent', completed=[], candidates=[], verified_revision=None, error=None)
        write(state_path, state.model_dump())
        case = case or dict(schema_version=1, case_id='prompt-' + state.prompt_sha256[:16],
            prompt=prompt, must_have=[], track='scene', language='scene_threejs',
            dimensions_m={}, constraints={}, tier='custom', category='free_prompt',
            provenance={'source': 'user_prompt'}, content_sha256=state.prompt_sha256)
        write(run / 'case.json', case)
    if prepare_only:
        return state.model_dump()
    if state.status == 'delivered':
        snap = read(run / 'head.json')
        verified(run, snap)
        manifest = DeliveryManifest.model_validate(read(run / 'delivery.json'))
        for ref in [*manifest.artifacts, manifest.reopen_report, manifest.validation_report]:
            verify_artifact(run, ref)
        return state.model_dump()
    if not live:
        raise Failure('live_required', 'free-prompt modeling requires --live; --prepare-only is offline')
    adapter = ThreeSceneAdapter(cfg)
    agent = CodexAgent(cfg, live)
    case = read(run / 'case.json')

    def begin(name):
        state.stage, state.status, state.error = name, 'running', None
        write(state_path, state.model_dump())

    def complete(name, paths):
        write(run / 'checkpoints' / (name + '.json'), [artifact(run, p).model_dump() for p in paths])
        if name not in state.completed:
            state.completed.append(name)
        write(state_path, state.model_dump())

    try:
        if 'intent' not in state.completed:
            begin('intent')
            result = agent.invoke('intent', run, run / 'calls/intent', {'prompt': prompt},
                                  schema=SceneIntent.model_json_schema())
            intent = SceneIntent.model_validate(result)
            if intent.prompt != prompt:
                raise Failure('invalid_intent', 'model changed prompt')
            write(run / 'intent.json', intent.model_dump())
            handoff(run, '01-intent', intent, [artifact(run, run / 'prompt.txt')])
            complete('intent', [run / 'intent.json'])
        intent = SceneIntent.model_validate(read(run / 'intent.json'))
        # Registered requirements are part of the benchmark; custom prompts derive theirs from source spans.
        if 'blob_sha' not in case['provenance']:
            case['must_have'] = [i.text for i in intent.items if i.kind == 'requirement']
            write(run / 'case.json', case)
        plan_ws = run / 'planning/workspace'
        author_ws = run / 'planning/authored'
        if 'plan' not in state.completed:
            begin('plan')
            author_ws.mkdir(parents=True, exist_ok=True)
            if not (author_ws / 'spec.json').exists():
                adapter.harness.run('init', author_ws, args=init_args(case), log=run / 'planning/init.json')
            spec_hash = filehash(author_ws / 'spec.json')
            coverage = {}
            if cfg.get('coverage_repair'):
                coverage['coverage_requirements'] = (
                    'Give each explorable district explicit ownership, including secondary rows, side streets '
                    'and accessible backs. Plan nested building and facade groups with independent, editable '
                    'region modules. Distinguish inaccessible skyline from reachable streets. Mark shared paths.'
                )
            if cfg.get('world4'):
                from .world.atlas import BRIEF
                coverage['spatial_contract'] = BRIEF
            agent.invoke('scene_plan', author_ws, run / 'calls/plan', {**coverage,
                'intent': intent.model_dump(), 'intent_sha256': filehash(run / 'intent.json'),
                'schema': ScenePlan.model_json_schema(),
                'native_contract': (Path(cfg['verse']) / 'harness/skills/3dcodeverse/references/plan-scene.md').read_text()}, edit=True)
            if filehash(author_ws / 'spec.json') != spec_hash:
                raise Failure('protected_change', 'planner changed spec')
            # Normalization may rewrite plan.json; never mutate the model receipt tree.
            copy_source(author_ws, plan_ws)
            shutil.copyfile(author_ws / 'scene-plan.json', plan_ws / 'scene-plan.json')
            adapter.harness.run('validate-plan', plan_ws, log=run / 'planning/validate.json')
            plan = ScenePlan.model_validate(read(plan_ws / 'scene-plan.json'))
            if plan.intent_sha256 != filehash(run / 'intent.json'):
                raise Failure('stale_revision', 'plan intent hash')
            ids = {x.id for x in intent.items}
            if any(i not in ids for a in plan.acceptance for i in a.intent_ids):
                raise Failure('invalid_plan', 'unknown intent reference')
            native_zones = {z['name'] for z in read(plan_ws / 'plan.json')['zones']}
            if {r.zone for r in plan.regions} != native_zones:
                raise Failure('invalid_plan', 'native zones and regions must match')
            write(run / 'scene-plan.json', plan.model_dump())
            handoff(run, '02-plan', plan, [artifact(run, run / 'intent.json'), artifact(run, plan_ws / 'plan.json')])
            complete('plan', [run / 'scene-plan.json', plan_ws / 'plan.json', plan_ws / 'spec.json'])
        plan = ScenePlan.model_validate(read(run / 'scene-plan.json'))
        reference_images = []
        if 'layout_proposals' in cfg:
            layout_pending = 'prebuild-layout' not in state.completed
            if layout_pending:
                begin('prebuild-layout')
                proposals, reference_images = propose_layouts(run, plan, prompt, cfg)
                complete('prebuild-layout', [*proposals, *reference_images])
            else:
                # Reuse the exact admitted inputs, even when a recovery copy has new paths.
                paths = checkpoints['prebuild-layout']
                proposals = [path for path in paths if path.suffix == '.json']
                reference_images = [path for path in paths if path.suffix != '.json']
        if cfg.get('world3') and 'world' not in state.completed:
            from .world.scheduler import schedule
            begin('world')
            complete('world', schedule(run, plan, case, cfg, reference_images))
        selected = None
        eligible = {}
        search_stop = run / 'candidate-search-stop.json'
        target_candidates = 2 if cfg.get('retain_blockout_alternatives') else 1
        for attempt in range(cfg.get('max_repairs', 1) + target_candidates):
            alternative = bool(attempt and eligible)
            dest = run / f'candidates/c{attempt:03}'
            ws = dest / 'workspace'
            build_stage = f'build-{attempt}'
            stop_stage = f'budget-stop-{build_stage}'
            if stop_stage in state.completed:
                break
            if build_stage not in state.completed:
                begin(build_stage)
                if not ws.exists():
                    source = plan_ws if not attempt or alternative else verified(
                        run, read(run / f'candidates/c{attempt-1:03}/snapshot.json'))
                    copy_source(source, ws)
                    shutil.copyfile(run / 'scene-plan.json', ws / 'scene-plan.json')
                protected = {p: filehash(ws / p) for p in ('spec.json', 'plan.json', 'scene-plan.json')}
                payload = {'scene_plan': plan.model_dump(), 'native_contract':
                    (Path(cfg['verse']) / 'harness/skills/3d-lang-scene-threejs/SKILL.md').read_text()}
                if cfg.get('coverage_repair'):
                    payload['coverage_requirements'] = (
                        'Keep a stable hierarchy of zones, buildings and components. For explorable buildings '
                        'finish reachable side and rear walls, roof edges and transitions with coherent scale '
                        'and detail, including distant rows. Reuse facade functions with controlled variation. '
                        'Do not bake permanent simplification by distance to the first camera. Keep skyline '
                        'proxies outside the explorable area. Preserve the user style and triangle budget.'
                    )
                if cfg.get('world3'):
                    from .world.scheduler import mount
                    protected.update(mount(run, ws, payload, not attempt or alternative,
                                           specialists=bool(cfg.get('specialists'))))
                    if cfg.get('world4'):
                        payload['spatial_layers'] = read(run / 'world/layers.json')
                        payload['perimeter_checks'] = (
                            'Close visible ground edges, preserve continuity behind the main subject, '
                            'and provide a traversable secondary view when relevant. Never hide unfinished '
                            'surfaces by restricting cameras or replacing reachable objects with proxies.')
                if 'layout_proposals' in cfg:
                    payload['layout_proposals'] = [read(path) for path in proposals]
                    payload['reference_context'] = (
                        'Use these assets for their stated purpose. '
                        'Build spatial relationships from the native plan and verify them in the scene.'
                    )
                if alternative:
                    payload['comparison_objective'] = (
                        'Author a separate blockout for the same fixed plan. Focus on the spatial '
                        'relations that still lack native or visual evidence.'
                    )
                elif attempt:
                    payload['failures'] = read(run / f'candidates/c{attempt-1:03}/validation/gates.json')
                stage = 'scene_build' if not attempt or alternative else 'scene_repair'
                log = run / 'calls' / build_stage
                timed_out = not alternative and _timed_out_edit(log, stage, reference_images, cfg)
                try:
                    if not timed_out:
                        agent.invoke(stage, ws, log, payload, images=reference_images, edit=True)
                except (Failure, subprocess.TimeoutExpired) as exc:
                    budget_stop = isinstance(exc, Failure) and exc.code == 'budget_exceeded' and bool(state.candidates)
                    alt_stop = alternative and bool(eligible)
                    if budget_stop or alt_stop:
                        write(search_stop, {
                            'code': getattr(exc, 'code', type(exc).__name__), 'detail': str(exc), 'stage': build_stage,
                            'validated_revisions': state.candidates, 'eligible_revisions': list(eligible),
                        })
                        complete(stop_stage, [search_stop])
                        break
                    if not isinstance(exc, subprocess.TimeoutExpired) or not _timed_out_edit(log, stage, reference_images, cfg):
                        raise
                    timed_out = True
                if not timed_out:
                    materialize_internal_symlinks(ws)
                if any(filehash(ws / p) != h for p, h in protected.items()):
                    raise Failure('protected_change', 'builder changed plan or spec')
                if timed_out:
                    ws = _isolate_timeout(run, dest, log, plan_ws)
                    records = [dest / 'timeout.json', log / 'invocation.json', log / 'pending.json', log / 'prompt.txt']
                    complete(build_stage, records + [p for p in ws.rglob('*') if p.is_file()])
                else:
                    complete(build_stage, [p for p in ws.rglob('*') if p.is_file() and 'lib' not in p.parts])
            validation_stage = f'validate-{attempt}'
            if validation_stage not in state.completed:
                if (dest / 'timeout.json').is_file():
                    ws = dest / 'timeout-source'
                    if describe(ws) != read(dest / 'timeout.json')['source']:
                        raise Failure('corrupt_snapshot', str(ws))
                begin(validation_stage)
                gates = adapter.validate(ws, dest / 'validation')
                if (dest / 'timeout.json').is_file() and describe(ws) != read(dest / 'timeout.json')['source']:
                    raise Failure('stale_revision', 'Isolated source changed during validation')
                parent = None
                if attempt and not alternative:
                    parent = read(run / f'candidates/c{attempt-1:03}/snapshot.json')['revision']
                snap = snapshot(run, ws, case['case_id'], parent)
                write(dest / 'snapshot.json', snap)
                findings = [Finding(id=k, status='pass' if v['status'] == 'pass' else 'fail',
                    evidence=[artifact(run, dest / 'validation' / (k + '.json'))], reason=v['status'])
                    for k, v in gates.items()]
                findings.extend(Finding(id=a.id, status='unverified', evidence=[],
                    reason='Semantic/temporal acceptance requires independent evidence: ' + a.text)
                    for a in plan.acceptance)
                report = SceneValidationReport(revision=snap['revision'], findings=findings,
                    tradeoffs=[], selection_reason='Technical gate selection only; semantic acceptance is unverified')
                write(dest / 'validation/report.json', report.model_dump())
                candidate = SceneCandidate(revision=snap['revision'], parent_revision=parent,
                    task_sha256=None, scope_proposals=[], status='eligible' if all(v['status'] == 'pass' for v in gates.values()) else 'rejected')
                handoff(run, f'candidate-{attempt}', candidate, [artifact(run, dest / 'snapshot.json')])
                handoff(run, f'validation-{attempt}', report, [artifact(run, dest / 'validation/gates.json')])
                if snap['revision'] not in state.candidates:
                    state.candidates.append(snap['revision'])
                complete(validation_stage, [dest / 'snapshot.json', dest / 'validation/report.json', dest / 'validation/gates.json'])
            gates = read(dest / 'validation/gates.json')
            if len(gates) == 5 and all(v['status'] == 'pass' for v in gates.values()):
                revision = read(dest / 'snapshot.json')['revision']
                eligible.setdefault(revision, dest)
                if selected is None:
                    selected = dest
                if len(eligible) == target_candidates:
                    break
        if selected is None:
            raise Failure('repair_exhausted', 'no candidate passed native gates; candidates retained')
        snap = read(selected / 'snapshot.json')
        ws = verified(run, snap)
        if 'capture' not in state.completed:
            begin('capture')
            captured = []
            albums = {}
            for revision, candidate_dir in eligible.items():
                main = revision == snap['revision']
                capture_dir = run / 'capture' if main else candidate_dir / 'capture'
                survey_stage = f'survey-{candidate_dir.name}'
                if survey_stage not in state.completed:
                    candidate = read(candidate_dir / 'snapshot.json')
                    adapter.capture(verified(run, candidate), capture_dir, revision, survey=True)
                    if cfg.get('world3'):
                        from .world.graph import World
                        from .world.scheduler import check_bindings
                        check_bindings(World.model_validate(read(run/'world/graph.json')), plan,
                                       read(capture_dir/'registry.json'))
                    complete(survey_stage, sorted(p for p in capture_dir.rglob('*') if p.is_file()))
                files = sorted(p for p in capture_dir.rglob('*') if p.is_file())
                captured.extend(files)
                albums[revision] = {
                    'snapshot': artifact(run, candidate_dir / 'snapshot.json').model_dump(),
                    'manifest': artifact(run, capture_dir / 'manifest.json').model_dump(),
                    'registry': artifact(run, capture_dir / 'registry.json').model_dump(),
                    'rgb': [artifact(run, p).model_dump() for p in files if p.name.startswith('rgb-')],
                }
            albums_path = run / 'blockout-evidence.json'
            write(albums_path, albums)
            # The immutable source snapshot already exists from validation. Bind its
            # newly measured registry by reference, without rewriting that snapshot.
            snap = {**snap, 'registry_ref': 'capture/registry.json'}
            write(run / 'selected.json', snap)
            proposal = LayoutProposal(source='program', status='succeeded',
                artifacts=[artifact(run, run / 'capture/manifest.json')], intended_uses=['inspect layout and scale'],
                unverified_relations=plan.spatial_relations, source_snapshot=snap['revision'])
            handoff(run, '03-layout', proposal, [artifact(run, run / 'scene-plan.json')])
            report = SceneValidationReport.model_validate(read(selected / 'validation/report.json'))
            delivery_only = {a.id for a in plan.acceptance if a.phase == 'delivery'}
            review = BlockoutReview(candidate_revision=snap['revision'],
                findings=[f for f in report.findings if f.id not in delivery_only],
                stable=False, retained_candidates=list(eligible),
                local_trial_questions=[a.text for a in plan.acceptance if a.id not in delivery_only])
            handoff(run, '04-blockout', review, [artifact(run, selected / 'validation/report.json'),
                artifact(run, albums_path)])
            complete('capture', [run / 'selected.json', albums_path, *captured])
        snap = read(run / 'selected.json')
        if 'delivery' not in state.completed:
            begin('delivery')
            result = adapter.reopen(verified(run, snap), run / 'delivery')
            if result['status'] != 'pass':
                raise Failure('reopen_failed', str(run / 'delivery/reopen.json'))
            files = [p for p in (run / 'delivery/workspace').rglob('*') if p.is_file()]
            manifest = DeliveryManifest(revision=snap['revision'], backend='threejs',
                artifacts=[artifact(run, p) for p in files], reopen_report=artifact(run, run / 'delivery/reopen.json'),
                validation_report=artifact(run, selected / 'validation/report.json'),
                capabilities=['editable Three.js source', 'native build and isolated reopen'],
                unverified=[a.text for a in plan.acceptance] + ['planned capability: ' + c for c in plan.capabilities])
            write(run / 'delivery.json', manifest.model_dump())
            evidence = [artifact(run, run / 'selected.json')]
            if search_stop.is_file():
                evidence.append(artifact(run, search_stop))
            handoff(run, '05-delivery', manifest, evidence)
            complete('delivery', [run / 'delivery.json', run / 'delivery/reopen.json'])
        # Only publish after isolated native reopen. Unverified semantics remain explicit.
        write(run / 'base.json', snap)
        write(run / 'head.json', snap)
        write(run / 'run.json', {'status': 'technical_delivery', 'backend': 'live-stack',
            'capture_ref': 'capture', 'case_id': case['case_id'], 'revision': snap['revision'],
            'judge_status': 'unverified', 'completed_round': 0})
        state.verified_revision, state.status, state.stage, state.error = snap['revision'], 'delivered', 'done', None
        write(state_path, state.model_dump())
        return state.model_dump()
    except (Exception, KeyboardInterrupt) as exc:
        state.status, state.error = 'blocked', f'{getattr(exc, "code", type(exc).__name__)}: {exc}'
        write(state_path, state.model_dump())
        raise
