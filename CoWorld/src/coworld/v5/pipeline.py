"""Resumable native Blender stages with C–G ablations and token-only accounting."""

import shutil
import tempfile
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..backends import CaptureBundle, make_backend
from ..backends.blender import source_hashes
from ..guidance import (
    GuidanceResult,
    NullWorldModelGuide,
    QwenDaemonClient,
    run_visual_guidance,
)
from ..ledger import Ledger
from ..optimization import (
    BlindABVerdict,
    QualityMap,
    coordinate_boundary,
    rebalance_heroes,
    refine_hero_prototype,
    refine_region,
)
from ..optimization.hero_refine import transact
from ..scene_records import SceneIntent, ScenePlan
from ..workspace import Failure, canonical, digest, filehash, lock, read, write
from ..world.ir import (
    WorldIR,
    boundary_region_pairs,
    choose_backend,
    diagnose_repetition,
)
from ..world.massing import ir_conflicts
from ..world.recursive_plan import plan_recursively
from ..world.style import StyleBible
from .evidence import (
    inspect_views,
    judge_final,
    lock_style,
    quality_map,
    unverified_targets,
)
from .state import V5Config, V5State


@dataclass
class V5Drivers:
    """Pluggable stage callables (cleanly injectable for offline deterministic tests or live Codex runs)."""

    plan_fn: Callable[[str, dict, Path, Ledger], tuple[ScenePlan, WorldIR, StyleBible]]
    intent_fn: Callable | None = None
    author_global_fn: Callable | None = None
    repair_coarse_fn: Callable | None = None
    subdivide_call: Callable[..., Any] | None = None
    coarse_hero_fn: Callable[[WorldIR, ScenePlan, str, Path, Ledger], dict[str, str]] | None = None
    inspect_fn: Callable[[WorldIR, dict, Path, Ledger], dict[str, dict]] | None = None
    author_hero_fn: Callable[[dict, Path], None] | None = None
    author_region_fn: Callable[[dict, Path], None] | None = None
    author_boundary_fn: Callable[[dict, Path], None] | None = None
    ab_judge_fn: Callable[[dict[str, str], dict[str, str], dict], BlindABVerdict] | None = None
    independent_judge_fn: Callable[[dict, dict, list], dict] | None = None
    world_model_guide: Any = None
    backend_cfg: dict | None = None


def _default_ab_judge(_before, _after, _meta) -> BlindABVerdict:
    return BlindABVerdict(winner='tie', accepted=False, gain=0.0, reason='no_ab_judge_configured')


def _make_daemon_ctx(cfg: V5Config, run: Path):
    flags = cfg.flags()
    if not (flags.use_global_anchor or flags.use_hero_r2e or flags.use_region_r2e):
        return nullcontext(None)
    if cfg.qwen_mock:
        return QwenDaemonClient(
            mock=True,
            steps=min(4, cfg.qwen_steps),
            log_path=run / 'guidance/qwen-daemon.log',
        )
    if cfg.qwen_weights:
        return QwenDaemonClient(
            weights=cfg.qwen_weights,
            python_bin=cfg.qwen_python,
            steps=cfg.qwen_steps,
            log_path=run / 'guidance/qwen-daemon.log',
        )
    raise Failure('missing_guidance', 'supply Qwen weights or explicit offline mock')


def _compute_metrics(
    ir: WorldIR,
    plan: ScenePlan,
    state: V5State,
    qm: QualityMap | None,
    usage_summary: dict,
    gpu_telemetry: dict,
    wall_elapsed_s: float,
) -> dict:
    """Assemble the 10 research & ablation metrics without fabricating unavailable signals."""
    repetition = diagnose_repetition(ir)
    ir_errs = ir_conflicts(ir, plan, cameras=ir.camera_graph)

    # Accessible coverage & front/rear quality gap from QualityMap
    core_scores, secondary_scores = [], []
    accessible_verified, accessible_total = 0, 0
    if qm is not None:
        node_by_proto: dict[str, list] = {}
        for n in ir.nodes:
            if n.prototype_id:
                node_by_proto.setdefault(n.prototype_id, []).append(n)
        for tid, entry in qm.entries.items():
            nodes = node_by_proto.get(tid, [])
            if any(n.accessible for n in nodes):
                accessible_total += 1
                if entry.is_verified(qm.min_coverage):
                    accessible_verified += 1
            score = entry.overall_score(qm.min_coverage)
            if score is None:
                continue
            if any(n.layer == 'core' for n in nodes):
                core_scores.append(score)
            elif any(n.layer == 'secondary' for n in nodes):
                secondary_scores.append(score)

    front_rear_gap = (
        round(
            abs((sum(core_scores) / len(core_scores)) - (sum(secondary_scores) / len(secondary_scores))),
            4,
        )
        if core_scores and secondary_scores
        else None
    )
    accessible_completeness = (
        round(accessible_verified / accessible_total, 4) if accessible_total > 0 else None
    )

    qwen_calls = 0
    qwen_admitted = 0
    if state.anchor_result is not None:
        qwen_calls += 1 + state.anchor_result.get('generation_metrics', {}).get('rejected_attempts', 0)
        if state.anchor_result.get('admitted'):
            qwen_admitted += 1
    ref_edit_attempts = 0
    ref_edit_success = 0
    total_edits = len(state.refinement_outcomes)
    retained_edits = sum(1 for o in state.refinement_outcomes if o.get('accepted'))
    for o in state.refinement_outcomes:
        tier = o.get('guidance_tier', 'code_only')
        total_edits += o.get('gate_retries', 0)
        qwen_calls += o.get('reference_retries', 0)
        if o.get('stage') == 'global_refine':
            ref_edit_attempts += 1
            ref_edit_success += int(o['accepted'])
        elif tier != 'code_only':
            qwen_calls += 1
            if tier != 'Rejected':
                qwen_admitted += 1
                ref_edit_attempts += 1
                if o.get('accepted'):
                    ref_edit_success += 1

    ind = state.independent_score or {}
    return {
        'ablation_arm': state.ablation_arm,
        'backend': state.backend,
        'independent_overall': ind.get('overall'),
        'independent_passed': ind.get('passed'),
        'must_pass_rate': ind.get('must_pass_rate'),
        'front_rear_quality_gap': front_rear_gap,
        'accessible_completeness': accessible_completeness,
        'building_repetition_score': repetition['repetition_score'],
        'geometric_conflict_count': len(ir_errs),
        'motion_pass_rate': ind.get('motion_pass_rate'),
        'qwen_admission_rate': round(qwen_admitted / qwen_calls, 4) if qwen_calls > 0 else None,
        'reference_edit_success_rate': round(ref_edit_success / ref_edit_attempts, 4)
        if ref_edit_attempts > 0
        else None,
        'candidate_retention_rate': round(retained_edits / total_edits, 4) if total_edits > 0 else None,
        'tokens_overall': usage_summary.get('overall', {}),
        'tokens_by_role': usage_summary.get('by_role', {}),
        'gpu_telemetry': gpu_telemetry,
        'wall_elapsed_s': round(wall_elapsed_s, 3),
    }


def workspace_hash(ws):
    try:
        return digest(
            canonical([source_hashes(ws), filehash(ws / 'scene.blend'), filehash(ws / 'build.json')])
        )
    except OSError as exc:
        raise Failure('stale_revision', 'incomplete Blender workspace') from exc


def _brief(cfg, prompt):
    case = cfg.case or {}
    if case.get('prompt', prompt) != prompt:
        raise Failure('stale_revision', 'case prompt mismatch')
    return dict(
        prompt=prompt,
        must_have=case.get('must_have', []),
        dimensions_m=case.get('dimensions_m', {}),
        constraints=case.get('constraints', {}),
    )


def _store(run, payload):
    key = digest(canonical(payload))
    file = run / 'receipts' / f'{key}.json'
    if not file.exists():
        write(file, payload)
    return key


def _load(run, key):
    data = read(run / 'receipts' / f'{key}.json')
    if digest(canonical(data)) != key:
        raise Failure('stale_revision', 'corrupt receipt')
    return data


def run_v5(run_dir, prompt, cfg: V5Config, drivers: V5Drivers, *, resume=False, prepare_only=False):
    run = Path(run_dir).resolve()
    run.mkdir(parents=True, exist_ok=True)
    with lock(run.parent / f'.{run.name}.v5.lock'):
        state_path = run / 'v5-state.json'
        prompt_path = run / 'prompt.txt'
        config_path = run / 'v5-config.json'
        runtime = dict(size=cfg.blender_capture_size, samples=cfg.blender_capture_samples)
        runtime.update(drivers.backend_cfg or {})
        source_root = Path(__file__).resolve().parents[1]
        templates = list((source_root / 'prompts').glob('v5_*.md'))
        workers = list((source_root.parents[1] / 'runtime/blender').glob('v5_*.py'))
        if cfg.qwen_weights and not cfg.qwen_mock and cfg.flags().use_global_anchor:
            index = Path(cfg.qwen_weights) / 'model_index.json'
            if index.is_file():
                runtime['qwen_index_sha256'] = filehash(index)
        files = {p.name: filehash(p) for p in templates + workers}
        runtime['runtime_sha256'] = digest(canonical(files))
        if state_path.exists():
            if not resume and not prepare_only:
                raise Failure('run_exists', str(run))
            state = V5State.model_validate(read(state_path))
            stored = prompt_path.read_text()
            prompt = stored if prompt is None else prompt
            current = digest(canonical([prompt, cfg.model_dump(), runtime]))
            if (
                state.fingerprint != current
                and resume
                and state.current_stage == 'stage2_coarse'
                and not state.workspace
                and not state.deliverable
                and stored == prompt
                and read(config_path) == cfg.model_dump()
                and files.get('v5_runner.py')
                == '982c52b2f9129ad99837b238fc3738a29a08af8c479a655f4c9515eb4e47b278'
            ):
                # Only unbuilt checkpoints from known validator versions can advance.
                for previous_runner in (
                    '311b6fec177ad6126827f65c039a1252fd3d3190fc50d649a25f308d3a8b1482',
                    '9077728cd95552343bcb4226227c0132fff4758b4490852ae79039ddf9e5ef74',
                    '5b790455548715bceaf8c90a31ac0058cd32a1b54a12221dfa1beea768c7c2fc',
                ):
                    old_files = files.copy()
                    old_files['v5_runner.py'] = previous_runner
                    old_runtime = dict(runtime, runtime_sha256=digest(canonical(old_files)))
                    if state.fingerprint == digest(canonical([prompt, cfg.model_dump(), old_runtime])):
                        state.fingerprint = current
                        break
            if (
                stored != prompt
                or read(config_path) != cfg.model_dump()
                or state.fingerprint != current
            ):
                raise Failure('stale_revision', 'prompt, configuration or backend changed')
        else:
            if not prompt or not prompt.strip():
                raise Failure('missing_prompt', 'prompt required')
            if any(run.iterdir()):
                raise Failure('run_exists', 'refusing to reuse foreign run')
            state = V5State(
                fingerprint=digest(canonical([prompt, cfg.model_dump(), runtime])), ablation_arm=cfg.arm
            )
            prompt_path.write_text(prompt)
            write(config_path, cfg.model_dump())
            write(state_path, state.model_dump())
        brief = _brief(cfg, prompt)
        if state.workspace and (
            Path(state.workspace) != run / 'versions' / state.workspace_hash
            or workspace_hash(Path(state.workspace)) != state.workspace_hash
        ):
            raise Failure('stale_revision', 'workspace changed')
        if state.deliverable:
            dest = Path(state.deliverable['deliverable_dir'])
            if dest != run / 'deliverable' or read(dest / 'manifest.json') != state.deliverable:
                raise Failure('stale_revision', 'delivery manifest changed')
            for rel, sha in state.deliverable['hashes'].items():
                if not (dest / rel).is_file() or filehash(dest / rel) != sha:
                    raise Failure('stale_revision', 'delivery changed')
        if state.snapshot:
            snapshot = _load(run, state.snapshot)
            for name, field in (('world/ir.json', 'ir'), ('world/scene-plan.json', 'plan')):
                if not (run / name).is_file() or read(run / name) != snapshot[field]:
                    # Projections are regenerated after an interrupted multi-file publication.
                    write(run / name, snapshot[field])
            ir = WorldIR.model_validate(snapshot['ir'])
            plan = ScenePlan.model_validate(snapshot['plan'])
            qm = QualityMap.model_validate(snapshot['qm']) if snapshot['qm'] else None
            if ir.style_bible and ir.style_bible.locked:
                if filehash(ir.style_bible.anchor_ref) != ir.style_bible.anchor_sha256:
                    raise Failure('stale_revision', 'anchor changed')
        else:
            ir = plan = qm = None
        if state.current_stage == 'done':
            for key in state.checkpoints.values():
                _load(run, key)
            atlas = _load(run, state.checkpoints['atlas'])
            if any(
                not Path(path).is_file() or filehash(path) != sha
                for path, sha in atlas['hashes'].items()
            ):
                raise Failure('stale_revision', 'atlas changed')
        if prepare_only or state.current_stage == 'done':
            return state.model_dump()

        backend = make_backend('blender', runtime)
        flags = cfg.flags()
        ledger = Ledger(run / 'ledger.sqlite')
        judge = drivers.ab_judge_fn or _default_ab_judge
        started, previous = time.monotonic(), state.elapsed_s
        daemon = None
        accumulated = state.telemetry.copy()

        def save():
            state.elapsed_s = previous + time.monotonic() - started
            if daemon:
                state.telemetry = dict(daemon.telemetry)
                for key in ('requests', 'total_inference_s', 'load_s', 'restarts'):
                    state.telemetry[key] += accumulated.get(key, 0)
                state.telemetry['peak_allocated_mib'] = max(
                    accumulated.get('peak_allocated_mib', 0), state.telemetry['peak_allocated_mib']
                )
            if ir is not None and plan is not None:
                data = dict(
                    ir=ir.model_dump(), plan=plan.model_dump(), qm=qm.model_dump() if qm else None
                )
                state.snapshot = _store(run, data)
                write(run / 'world/ir.json', data['ir'])
                write(run / 'world/scene-plan.json', data['plan'])
                if qm:
                    write(run / 'optimization/quality-map.json', data['qm'])
            write(state_path, state.model_dump())

        def finish(next_stage):
            state.completed_stages.append(state.current_stage)
            state.current_stage = next_stage
            save()

        def receipt(name, fn):
            if name not in state.checkpoints:
                state.checkpoints[name] = _store(run, fn())
                save()
            return _load(run, state.checkpoints[name])

        def freeze(ws):
            nonlocal ir
            bound = []
            for p in ir.prototypes:
                rel = 'assets/' + p.id + '.py'
                ref = dict(source_ref=rel, source_sha256=filehash(ws / rel))
                state.prototype_refs[p.id] = ref
                bound.append(p.model_copy(update=ref))
            ir = ir.model_copy(update={'prototypes': bound})
            backend._ensure(ws, ir)
            key = workspace_hash(ws)
            dest = run / 'versions' / key
            dest.parent.mkdir(exist_ok=True)
            if not dest.exists():
                ws.rename(dest)
            if workspace_hash(dest) != key:
                raise Failure('stale_revision', 'version hash mismatch')
            state.workspace_hash, state.workspace = key, str(dest)

        def edit(name, fn, **kwargs):
            if name in state.checkpoints:
                return
            with tempfile.TemporaryDirectory(dir=run) as tmp:
                scratch = Path(tmp) / 'workspace'
                shutil.copytree(state.workspace, scratch)
                wd = run / 'optimization' / name
                parent = state.workspace_hash
                if fn is transact:
                    result = fn(
                        ir=ir,
                        plan=plan,
                        backend=backend,
                        ws=scratch,
                        wd=wd,
                        judge=judge,
                        qm=qm,
                        max_repairs=cfg.max_failed_repairs,
                        **kwargs,
                    )
                else:
                    result = fn(
                        ir=ir,
                        plan=plan,
                        backend=backend,
                        workspace=scratch,
                        work_dir=wd,
                        ab_judge_fn=judge,
                        quality_map=qm,
                        max_repairs=cfg.max_failed_repairs,
                        **kwargs,
                    )
                if result.accepted:
                    freeze(scratch)
                outcome = result.model_dump()
                outcome['gate_retries'] = sum(1 for _ in wd.rglob('rejected-edit.json'))
                outcome['reference_retries'] = sum(1 for _ in wd.glob('reference-repair-*/generation.json'))
                state.refinement_outcomes.append(outcome)
                state.checkpoints[name] = _store(
                    run, dict(parent=parent, version=state.workspace_hash, outcome=outcome)
                )
                save()

        def inspect(cap, key):
            def analyze():
                rows = (
                    drivers.inspect_fn(ir, cap.model_dump(), run, ledger) if drivers.inspect_fn else {}
                )
                write(run / 'inspection' / f'{key}.json', rows)
                return rows

            return receipt('inspect-' + key, analyze)

        def refresh(cap, key):
            nonlocal qm
            measured = quality_map(ir, cfg, cap, inspect(cap, key))
            if qm:
                measured.history, measured.recent_gains = qm.history, qm.recent_gains
                for tid, entry in measured.entries.items():
                    old = qm.entries[tid]
                    entry.failed_repairs, entry.repair_attempts = old.failed_repairs, old.repair_attempts
                    entry.capture_attempts = max(entry.capture_attempts, old.capture_attempts)
            qm = measured

        def checked_cap(key):
            item = _load(run, state.checkpoints[key])
            if any(filehash(path) != sha for path, sha in item['hashes'].items()):
                raise Failure('stale_revision', 'capture changed')
            return CaptureBundle.model_validate(item['capture'])

        def keep_cap(key, cap):
            state.checkpoints[key] = _store(
                run,
                dict(
                    capture=cap.model_dump(),
                    hashes={p: filehash(p) for p in [*cap.rgb_paths.values(), *cap.mask_paths.values()]},
                ),
            )

        try:
            state.status, state.error = 'running', None
            save()
            backend._require_blender()
            if (
                flags.use_global_anchor
                and not cfg.qwen_mock
                and not (cfg.qwen_weights and (Path(cfg.qwen_weights) / 'model_index.json').is_file())
            ):
                raise Failure('missing_guidance', 'Qwen weights or explicit --qwen-mock required')
            if 'stage0_intent' in state.completed_stages:
                if read(run / 'case.json') != (cfg.case or brief) or read(run / 'intent.json') != _load(
                    run, state.checkpoints['intent']
                ):
                    raise Failure('stale_revision', 'intent or case changed')
            if state.current_stage == 'stage0_intent':
                choice = choose_backend(
                    prompt, explicit=cfg.backend, protocol_language=cfg.protocol_language
                )
                state.backend, state.backend_choice = choice.backend, choice.model_dump()
                write(run / 'stage0/backend-choice.json', state.backend_choice)
                write(run / 'case.json', cfg.case or brief)
                default = dict(
                    prompt=prompt,
                    items=[
                        dict(
                            id='prompt',
                            text=prompt,
                            kind='requirement',
                            source=dict(start=0, end=len(prompt), quote=prompt),
                        )
                    ],
                    unresolved=[],
                )
                intent = SceneIntent.model_validate(
                    drivers.intent_fn(brief) if drivers.intent_fn else default
                )
                if intent.prompt != prompt or not intent.items:
                    raise Failure('invalid_intent', 'unanchored prompt')
                write(run / 'intent.json', intent.model_dump())
                state.checkpoints['intent'] = _store(run, intent.model_dump())
                finish('stage1_plan')

            if state.current_stage == 'stage1_plan':

                def initial():
                    return [
                        obj.model_dump()
                        for obj in drivers.plan_fn(
                            prompt,
                            dict(
                                state.backend_choice,
                                brief=brief,
                                intent=_load(run, state.checkpoints['intent']),
                            ),
                            run,
                            ledger,
                        )
                    ]

                raw_plan, raw_ir, style = receipt('initial', initial)
                plan = ScenePlan.model_validate(raw_plan)
                seed = WorldIR.model_validate(raw_ir)
                style = StyleBible.model_validate(style)
                if style.version != 'V0' or style.anchor_ref or style.anchor_sha256:
                    raise Failure('invalid_style', 'expected unanchored V0')
                seed.style_bible = style
                if drivers.subdivide_call:

                    def subdivide(name, stage, context, images, schema, validate):
                        if name not in state.checkpoints:
                            draft, _ = drivers.subdivide_call(
                                name, stage, context, images, schema, validate=validate
                            )
                            state.checkpoints[name] = _store(run, draft.model_dump())
                            save()
                        draft = schema.model_validate(_load(run, state.checkpoints[name]))
                        return draft, validate(draft)

                    ir, _, _ = plan_recursively(
                        run,
                        plan,
                        brief,
                        seed,
                        subdivide,
                        max_depth=cfg.max_depth,
                        max_subdivisions=cfg.max_subdivisions,
                        cameras=seed.camera_graph,
                    )
                else:
                    ir = seed
                    ir.validate_tree(plan)
                    backend.render_proxy(ir, plan, run, cameras=ir.camera_graph)
                errors = ir_conflicts(ir, plan, cameras=ir.camera_graph)
                if errors:
                    raise Failure('invalid_ir', str(errors[:12]))
                if any(c.method == 'temporal' and c.hard for c in plan.acceptance) and not (
                    ir.motion_graph or any(len(c['points']) > 1 for c in ir.camera_graph)
                ):
                    raise Failure(
                        'missing_temporal', 'temporal acceptance requires motion or camera path'
                    )
                write(run / 'world/repetition.json', diagnose_repetition(ir))
                finish('stage2_coarse')

            if state.current_stage == 'stage2_coarse' and not state.workspace:
                sources = receipt(
                    'coarse-sources',
                    lambda: (
                        drivers.coarse_hero_fn(ir, plan, 'blender', run, ledger)
                        if drivers.coarse_hero_fn
                        else {}
                    ),
                )
                attempts = list(range(cfg.max_failed_repairs + 1))
                exhausted = all(f'coarse-repair-{i}' in state.checkpoints for i in attempts[:-1])
                if exhausted:
                    attempts.reverse()
                for attempt in attempts:
                    if exhausted:
                        key = f'coarse-repair-{attempt - 1}' if attempt else 'coarse-sources'
                        sources = _load(run, state.checkpoints[key])
                    with tempfile.TemporaryDirectory(dir=run) as tmp:
                        ws = Path(tmp) / 'scene'
                        try:
                            backend.assemble(ir, plan, ws, custom_sources=sources)
                            gate = backend.validate_gates(ws, run / 'stage2' / f'gates-{attempt}', ir=ir)
                            if not gate.passed:
                                raise Failure('coarse_gate_failed', str(gate.errors))
                        except Failure as exc:
                            if exc.code not in {'coarse_gate_failed', 'blender_failed', 'missing_source'}:
                                raise
                            if exhausted and attempt:
                                continue
                            if exhausted or not drivers.repair_coarse_fn or attempt >= cfg.max_failed_repairs:
                                raise
                            sources = receipt(
                                f'coarse-repair-{attempt}',
                                lambda old=sources, error=str(exc), index=attempt: (
                                    drivers.repair_coarse_fn(ir, plan, old, error, index)
                                ),
                            )
                            continue
                        freeze(ws)
                        save()
                        break
            if state.current_stage == 'stage2_coarse':
                coarse = inspect_views(
                    backend, Path(state.workspace), run / 'stage2/coarse-capture', ir, cfg
                )
                keep_cap('coarse', coarse)
                finish('stage3_anchor')

            needs_guidance = state.current_stage in ('stage3_anchor', 'stage4_hero', 'stage5_region')
            with _make_daemon_ctx(cfg, run) if needs_guidance else nullcontext(None) as daemon:
                if state.current_stage == 'stage3_anchor':
                    coarse = checked_cap('coarse')
                    if daemon:
                        main = coarse.cameras[0].name
                        anchor = GuidanceResult.model_validate(
                            receipt(
                                'anchor',
                                lambda: run_visual_guidance(
                                    daemon,
                                    dest_dir=run / 'reference/global-anchor',
                                    scope='global_anchor',
                                    target_id='scene_global',
                                    source_image=coarse.rgb_paths[main],
                                    source_mask=coarse.mask_paths[main],
                                    style_bible=ir.style_bible,
                                    style_fallback=ir.style,
                                    visible_context='Full scene',
                                    refinement_focus=prompt,
                                    steps=cfg.qwen_steps,
                                    seed=0,
                                    max_repairs=cfg.max_failed_repairs,
                                ).model_dump(),
                            )
                        )
                        state.anchor_result = anchor.model_dump()
                        if anchor.admitted and not ir.style_bible.locked:
                            ir.style_bible = lock_style(ir.style_bible, anchor)
                            with tempfile.TemporaryDirectory(dir=run) as tmp:
                                ws = Path(tmp) / 'scene'
                                shutil.copytree(state.workspace, ws)
                                freeze(ws)
                            guide = drivers.world_model_guide or NullWorldModelGuide()
                            result = guide.explore_views(
                                Path(ir.style_bible.anchor_ref),
                                [],
                                ir.style_bible,
                                run / 'guidance/world-model',
                            )
                            write(run / 'guidance/world-model-status.json', result.model_dump())
                            save()
                        if anchor.admitted and drivers.author_global_fn:
                            if 'global-before' not in state.checkpoints:
                                coarse = backend.capture_views_and_masks(
                                    Path(state.workspace),
                                    run / 'stage3/global-before',
                                    ir=ir,
                                    interior=ir.interior,
                                )
                                keep_cap('global-before', coarse)
                                save()
                            else:
                                coarse = checked_cap('global-before')
                            edit(
                                'global',
                                transact,
                                stage='global_refine',
                                target='global',
                                before=coarse,
                                allowed={
                                    v['source_ref']
                                    for pid, v in state.prototype_refs.items()
                                    if all(n.editable for n in ir.nodes if n.prototype_id == pid)
                                },
                                author=drivers.author_global_fn,
                                packet=dict(
                                    real_views=coarse.rgb_paths,
                                    style_bible=ir.style_bible.model_dump(),
                                    qwen_reference=dict(
                                        target_image=ir.style_bible.anchor_ref,
                                        admission_tier=anchor.tier,
                                        whitebox_has_priority=True,
                                        allowed_uses=anchor.admission.allowed_uses,
                                    ),
                                ),
                            )
                            if not state.refinement_outcomes[-1]['accepted']:
                                coarse = checked_cap('coarse')
                            elif 'global-after' in state.checkpoints:
                                coarse = checked_cap('global-after')
                            else:
                                coarse = inspect_views(
                                    backend, Path(state.workspace), run / 'stage3/views', ir, cfg
                                )
                                keep_cap('global-after', coarse)
                                save()
                    refresh(coarse, 'initial')
                    if flags.use_quality_map_loop:
                        _, report = rebalance_heroes(ir, qm, promote_threshold=cfg.promote_threshold)
                        state.promoted_heroes = report['promoted_ids']
                        write(run / 'optimization/hero-rebalance.json', report)
                    finish('stage4_hero')

                def hero(key, pid, seed):
                    edit(
                        key,
                        refine_hero_prototype,
                        prototype_id=pid,
                        source_ref=state.prototype_refs[pid]['source_ref'],
                        author_fn=drivers.author_hero_fn,
                        daemon=daemon,
                        seed=seed,
                    )

                def region(key, rid, seed):
                    edit(
                        key,
                        refine_region,
                        region_id=rid,
                        prototype_refs=state.prototype_refs,
                        author_fn=drivers.author_region_fn,
                        daemon=daemon,
                        seed=seed,
                    )

                if state.current_stage == 'stage4_hero':
                    if flags.use_hero_r2e and drivers.author_hero_fn:
                        ids = receipt(
                            'heroes',
                            lambda: sorted(
                                [
                                    p.id
                                    for p in ir.prototypes
                                    if p.id in qm.entries
                                    and (
                                        p.authoring_mode != 'parametric' or p.id in state.promoted_heroes
                                    )
                                ],
                                key=lambda pid: (-qm.entries[pid].priority_score(), pid),
                            ),
                        )
                        for idx, pid in enumerate(ids):
                            hero('hero-' + pid, pid, idx + 1)
                    finish('stage5_region')

                if state.current_stage == 'stage5_region':
                    if flags.use_region_r2e and drivers.author_region_fn:
                        for idx, reg in enumerate(plan.regions):
                            if 'region/' + reg.id in qm.entries:
                                region('region-' + reg.id, reg.id, 200 + idx)
                    if flags.use_quality_map_loop:
                        for rnd in range(cfg.max_adaptive_rounds):
                            key = f'adaptive-{rnd}'
                            if key in state.checkpoints:
                                continue
                            if qm.evaluate_stop().should_stop:
                                break
                            action = qm.next_action()
                            tid = action.target_id
                            if action.kind == 'capture_more_views':
                                cap = inspect_views(
                                    backend, Path(state.workspace), run / 'stage5' / key, ir, cfg,
                                    view_offset=(rnd + 1) * cfg.max_capture_attempts,
                                )
                                refresh(cap, key)
                                entry = qm.entries[tid]
                                qm.record_capture_attempt(
                                    tid,
                                    new_coverage=entry.evidence_coverage,
                                    view_count=entry.view_count,
                                )
                            elif action.target_kind == 'prototype' and drivers.author_hero_fn:
                                hero(key, tid, 100 + rnd)
                            elif action.target_kind == 'region' and drivers.author_region_fn:
                                region(key, tid.split('/', 1)[1], 100 + rnd)
                            else:
                                qm.record_repair_outcome(
                                    tid, accepted=False, gain=0.0, remaining_issues=['no_author_driver']
                                )
                            if key not in state.checkpoints:
                                state.checkpoints[key] = _store(run, action.model_dump())
                                save()
                        state.stop_decision = qm.evaluate_stop().model_dump()
                        if not state.stop_decision['should_stop']:
                            state.stop_decision.update(
                                should_stop=True, reason='round_limit', accepted=False
                            )
                        write(run / 'optimization/stop-decision.json', state.stop_decision)
                    finish('stage5_5_boundary')

            if state.current_stage == 'stage5_5_boundary':
                if flags.use_boundary_coordination and drivers.author_boundary_fn:
                    for idx, pair in enumerate(boundary_region_pairs(ir)):
                        a, b = pair['regions']
                        edit(
                            f'boundary-{idx}-{a}-{b}',
                            coordinate_boundary,
                            region_a=a,
                            region_b=b,
                            prototype_refs=state.prototype_refs,
                            author_fn=drivers.author_boundary_fn,
                        )
                finish('stage6_deliver')

            if state.current_stage == 'stage6_deliver':
                ws = Path(state.workspace)
                gate = backend.validate_gates(ws, run / 'stage6/final-gates', ir=ir)
                if not gate.passed:
                    raise Failure('final_gate_failed', str(gate.errors))
                dest = run / 'deliverable'
                if not dest.exists():
                    backend.export_deliverable(ws, dest)
                if workspace_hash(dest) != state.workspace_hash:
                    raise Failure('stale_revision', 'delivery differs from selected version')
                state.deliverable = read(dest / 'manifest.json')
                final = inspect_views(backend, dest, run / 'atlas', ir, cfg)
                state.deliverable['unverified'] = unverified_targets(final)
                write(dest / 'manifest.json', state.deliverable)
                samples = gate.checks['blender_reopen_and_bvh']['samples']
                write(run / 'atlas/temporal.json', samples)
                keep_cap('atlas', final)
                state.checkpoints['samples'] = _store(run, samples)
                write(run / 'completion/delivery.json', state.deliverable)
                # Rebind visibility to the selected version, even when the last edit changed occlusion.
                measurements = quality_map(ir, cfg, final, {})
                for tid, entry in qm.entries.items():
                    current = measurements.entries[tid]
                    qm.record_evidence(
                        tid,
                        evidence_coverage=current.evidence_coverage,
                        view_count=current.view_count,
                        multiview_visibility=current.multiview_visibility,
                    )
                if state.stop_decision and state.stop_decision['accepted'] and qm.collect_unresolved():
                    state.stop_decision.update(
                        accepted=False,
                        reason='evidence_exhausted',
                        unresolved_issues=qm.collect_unresolved(),
                    )
                    write(run / 'optimization/stop-decision.json', state.stop_decision)
                write(
                    run / 'inspection/final.json',
                    dict(gate=gate.model_dump(), measurements=final.coverage),
                )
                write(
                    run / 'quality.json', dict(measurements=final.coverage, optimization=qm.model_dump())
                )
                finish('stage7_independent')

            if state.current_stage == 'stage7_independent':
                if not cfg.external_final:
                    state.independent_score = receipt(
                        'verdict',
                        lambda: judge_final(
                            drivers.independent_judge_fn,
                            brief,
                            checked_cap('atlas'),
                            _load(run, state.checkpoints['samples']),
                        ),
                    )
                    write(run / 'independent/verdict.json', state.independent_score)
                usage = read(ledger.export_usage(run)[1])
                state.metrics = _compute_metrics(
                    ir, plan, state, qm, usage, state.telemetry, previous + time.monotonic() - started
                )
                write(
                    run / 'experiment-report.json',
                    dict(
                        schema_version=2,
                        ablation_arm=cfg.arm,
                        backend='blender',
                        guidance='disabled'
                        if not flags.use_global_anchor
                        else 'offline_mock'
                        if cfg.qwen_mock
                        else 'local_weights',
                        comparison='independent_blender',
                        billing='not_obtained',
                        stop_decision=state.stop_decision,
                        deliverable=state.deliverable,
                        independent_score=state.independent_score,
                        metrics=state.metrics,
                    ),
                )
                state.status = 'submitted' if cfg.external_final else 'scored'
                finish('done')
            return state.model_dump()
        except (Exception, KeyboardInterrupt) as exc:
            # Never publish a partially modified in-memory snapshot on failure.
            last = V5State.model_validate(read(state_path))
            last.status = 'blocked'
            last.elapsed_s = previous + time.monotonic() - started
            if daemon:
                last.telemetry = dict(daemon.telemetry)
                for key in ('requests', 'total_inference_s', 'load_s', 'restarts'):
                    last.telemetry[key] += accumulated.get(key, 0)
            last.error = f'{getattr(exc, "code", type(exc).__name__)}: {exc}'
            write(state_path, last.model_dump())
            ledger.export_usage(run)
            raise
