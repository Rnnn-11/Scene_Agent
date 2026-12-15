"""CoWorld V5 Stage 0-7 adaptive pipeline with checkpointed resume, A/C/E/G ablations, and token-only telemetry."""
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Callable

from ..backends import make_backend
from ..guidance import NullWorldModelGuide, QwenDaemonClient, run_visual_guidance
from ..ledger import Ledger
from ..optimization import (
    BlindABVerdict,
    QualityEntry,
    QualityMap,
    coordinate_boundary,
    rebalance_heroes,
    refine_hero_prototype,
    refine_region,
)
from ..scene_records import ScenePlan
from ..workspace import Failure, canonical, digest, lock, read, write
from ..world.ir import WorldIR, boundary_region_pairs, choose_backend, diagnose_repetition
from ..world.massing import ir_conflicts
from ..world.recursive_plan import plan_recursively
from ..world.style import StyleBible
from .state import V5Config, V5State


@dataclass
class V5Drivers:
    """Pluggable stage callables (cleanly injectable for offline deterministic tests or live Codex runs)."""
    plan_fn: Callable[[str, dict, Path, Ledger], tuple[ScenePlan, WorldIR, StyleBible]]
    subdivide_call: Callable[..., Any] | None = None
    coarse_hero_fn: Callable[[WorldIR, ScenePlan, str, Path, Ledger], dict[str, str]] | None = None
    inspect_fn: Callable[[WorldIR, dict, Path, Ledger], dict[str, dict]] | None = None
    author_hero_fn: Callable[[dict, Path], None] | None = None
    author_region_fn: Callable[[dict, Path], None] | None = None
    author_boundary_fn: Callable[[dict, Path], None] | None = None
    ab_judge_fn: Callable[[dict[str, str], dict[str, str], dict], BlindABVerdict] | None = None
    independent_judge_fn: Callable[[Path, WorldIR, Path, Ledger], dict] | None = None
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
    return nullcontext(None)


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
    ir_errs = ir_conflicts(ir, plan)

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
        round(abs((sum(core_scores) / len(core_scores)) - (sum(secondary_scores) / len(secondary_scores))), 4)
        if core_scores and secondary_scores
        else None
    )
    accessible_completeness = (
        round(accessible_verified / accessible_total, 4) if accessible_total > 0 else None
    )

    qwen_calls = 0
    qwen_admitted = 0
    if state.anchor_result is not None:
        qwen_calls += 1
        if state.anchor_result.get('admitted'):
            qwen_admitted += 1
    ref_edit_attempts = 0
    ref_edit_success = 0
    total_edits = len(state.refinement_outcomes)
    retained_edits = sum(1 for o in state.refinement_outcomes if o.get('accepted'))
    for o in state.refinement_outcomes:
        tier = o.get('guidance_tier', 'code_only')
        if tier != 'code_only':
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
        'reference_edit_success_rate': round(ref_edit_success / ref_edit_attempts, 4) if ref_edit_attempts > 0 else None,
        'candidate_retention_rate': round(retained_edits / total_edits, 4) if total_edits > 0 else None,
        'tokens_overall': usage_summary.get('overall', {}),
        'tokens_by_role': usage_summary.get('by_role', {}),
        'gpu_telemetry': gpu_telemetry,
        'wall_elapsed_s': round(wall_elapsed_s, 3),
    }


def _build_initial_quality_map(ir: WorldIR, cfg: V5Config, capture_bundle, inspect_updates: dict[str, dict]) -> QualityMap:
    qm = QualityMap(
        target_score=cfg.target_score,
        min_coverage=cfg.min_coverage,
        min_gain_delta=cfg.min_gain_delta,
        max_capture_attempts=cfg.max_capture_attempts,
        max_failed_repairs=cfg.max_failed_repairs,
    )
    leaves = [n for n in ir.nodes if n.authoring_mode != 'group']
    total_leaves = max(1, len(leaves))
    proto_nodes: dict[str, list] = {}
    for n in leaves:
        if n.prototype_id:
            proto_nodes.setdefault(n.prototype_id, []).append(n)

    cov_map = capture_bundle.coverage or {}
    num_cams = max(1, len(capture_bundle.cameras))
    for proto in ir.prototypes:
        nodes = proto_nodes.get(proto.id, [])
        inst_cov = min(1.0, len(nodes) / total_leaves)
        req_imp = round(min(1.0, max(0.1, proto.priority / 100.0)), 4)
        # Aggregate real pixel visibility across all instances of this prototype.
        max_views = max((cov_map.get(n.id, {}).get('views', 0) for n in nodes), default=0)
        tot_pixels = sum((cov_map.get(n.id, {}).get('pixels', 0) for n in nodes), 0)
        measured_cov = min(1.0, max_views / num_cams) if tot_pixels > 0 else 0.0

        qm.upsert(QualityEntry(
            target_id=proto.id,
            target_kind='prototype',
            requirement_importance=req_imp,
            instance_coverage=round(inst_cov, 4),
            multiview_visibility=round(measured_cov, 4),
            is_motion=(proto.authoring_mode == 'motion_code'),
        ))
        upd = inspect_updates.get(proto.id, {})
        ev_cov = float(upd.get('evidence_coverage', measured_cov))
        qm.record_evidence(
            proto.id,
            evidence_coverage=ev_cov,
            view_count=int(upd.get('view_count', max_views)),
            multiview_visibility=float(upd.get('multiview_visibility', measured_cov)),
            geometry=upd.get('geometry'),
            material=upd.get('material'),
            spatial=upd.get('spatial'),
            motion=upd.get('motion'),
            issues=upd.get('issues'),
        )
    return qm


def _capture_with_cfg(backend, ws: Path, out: Path, ir: WorldIR, cfg: V5Config, *, interior: bool = False, hero_target: str | None = None):
    if backend.backend == 'blender':
        return backend.capture_views_and_masks(
            ws, out, ir=ir, interior=interior, hero_target=hero_target,
            width=cfg.blender_capture_size[0], height=cfg.blender_capture_size[1],
            samples=cfg.blender_capture_samples,
        )
    return backend.capture_views_and_masks(ws, out, ir=ir, interior=interior, hero_target=hero_target)


def run_v5(
    run_dir: Path | str,
    prompt: str | None,
    cfg: V5Config,
    drivers: V5Drivers,
    *,
    resume: bool = False,
    prepare_only: bool = False,
) -> dict:
    """Execute or resume the complete CoWorld V5 Stage 0-7 pipeline with atomic stage checkpoints."""
    run = Path(run_dir).resolve()
    run.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    with lock(run.parent / ('.' + run.name + '.v5.lock')):
        state_path = run / 'v5-state.json'
        prompt_path = run / 'prompt.txt'
        if state_path.is_file():
            if not resume and not prepare_only:
                raise Failure('run_exists', f'V5 run already exists; pass resume=True: {run}')
            state = V5State.model_validate(read(state_path))
            stored_prompt = prompt_path.read_text(encoding='utf-8') if prompt_path.is_file() else (prompt or '')
            effective_prompt = stored_prompt if prompt is None else prompt
            expected_fp = digest(canonical({'prompt': effective_prompt, 'cfg': cfg.model_dump()}))
            if state.fingerprint != expected_fp:
                raise Failure('stale_revision', 'V5 configuration or prompt changed across resume')
        else:
            if not prompt:
                raise Failure('missing_prompt', 'A non-empty prompt is required to start a V5 run')
            effective_prompt = prompt
            prompt_path.write_text(effective_prompt, encoding='utf-8')
            fp = digest(canonical({'prompt': effective_prompt, 'cfg': cfg.model_dump()}))
            state = V5State(fingerprint=fp, ablation_arm=cfg.arm)
            write(run / 'v5-config.json', cfg.model_dump())
            write(state_path, state.model_dump())

        if prepare_only:
            return state.model_dump()
        if state.status in ('scored', 'submitted') and state.current_stage == 'done':
            return state.model_dump()

        ledger = Ledger(run / 'ledger.sqlite')
        flags = cfg.flags()
        wm_guide = drivers.world_model_guide or NullWorldModelGuide()
        ab_judge = drivers.ab_judge_fn or _default_ab_judge

        def save_checkpoint(stage_name=None, mark_done=None, status='running', error=None):
            if mark_done and mark_done not in state.completed_stages:
                state.completed_stages.append(mark_done)
            if stage_name is not None:
                state.current_stage = stage_name
            state.status = status
            state.error = error
            write(state_path, state.model_dump())

        gpu_telemetry: dict = {}
        try:
            state.status = 'running'
            state.error = None
            write(state_path, state.model_dump())

            # ---------------- Stage 0: Intent & BackendChoice ----------------
            if 'stage0_intent' not in state.completed_stages:
                save_checkpoint('stage0_intent')
                explicit = None if cfg.backend == 'auto' else cfg.backend
                choice = choose_backend(
                    effective_prompt,
                    explicit=explicit,
                    protocol_language=cfg.protocol_language,
                )
                state.backend = choice.backend
                state.backend_choice = choice.model_dump()
                write(run / 'stage0/backend-choice.json', state.backend_choice)
                save_checkpoint('stage1_plan', mark_done='stage0_intent')

            backend = make_backend(state.backend, drivers.backend_cfg)

            # ---------------- Stage 1: ScenePlan + StyleBible V0 + Recursive Whitebox ----------------
            ir_path = run / 'world/ir.json'
            plan_path = run / 'world/scene-plan.json'
            if 'stage1_plan' not in state.completed_stages:
                save_checkpoint('stage1_plan')
                plan, initial_ir, style_v0 = drivers.plan_fn(effective_prompt, state.backend_choice, run, ledger)
                if initial_ir.style_bible is None:
                    initial_ir = initial_ir.model_copy(update={'style_bible': style_v0})
                if drivers.subdivide_call is not None:
                    ir, _audit, _files = plan_recursively(
                        run, plan, {'prompt': effective_prompt, 'must_have': []}, initial_ir,
                        drivers.subdivide_call,
                        max_depth=cfg.max_depth,
                        max_subdivisions=cfg.max_subdivisions,
                        track_only=True,
                        cameras=[],
                    )
                else:
                    ir = initial_ir
                    ir.validate_tree(plan, allow_pending_groups=False)
                    errs = ir_conflicts(ir, plan)
                    if errs:
                        raise Failure('invalid_ir', str(errs[:12]))
                    backend.render_proxy(ir, plan, run)
                    write(ir_path, ir.model_dump())
                write(plan_path, plan.model_dump())
                write(run / 'world/repetition.json', diagnose_repetition(ir))
                save_checkpoint('stage2_coarse', mark_done='stage1_plan')
            else:
                plan = ScenePlan.model_validate(read(plan_path))
                ir = WorldIR.model_validate(read(ir_path))

            # ---------------- Stage 2: Coarse Build + Assembly + Gates + Capture ----------------
            ws = run / 'workspace'
            coarse_cap_path = run / 'stage2/coarse-capture/capture-bundle.json'
            if 'stage2_coarse' not in state.completed_stages:
                save_checkpoint('stage2_coarse')
                custom_sources = {}
                if drivers.coarse_hero_fn is not None:
                    custom_sources = drivers.coarse_hero_fn(ir, plan, state.backend, run, ledger) or {}
                asm = backend.assemble(ir, plan, ws, custom_sources=custom_sources)
                # Persist native source refs & sha256 into IR (IR holds semantics/refs, workspace holds code).
                updated_protos = []
                for proto in ir.prototypes:
                    ref = asm.prototype_refs.get(proto.id)
                    if ref:
                        updated_protos.append(proto.model_copy(update={
                            'source_ref': ref['source_ref'],
                            'source_sha256': ref['source_sha256'],
                        }))
                    else:
                        updated_protos.append(proto)
                ir = ir.model_copy(update={'prototypes': updated_protos})
                write(ir_path, ir.model_dump())
                state.workspace = str(ws)
                state.prototype_refs = asm.prototype_refs
                gate = backend.validate_gates(ws, run / 'stage2/coarse-gates', ir=ir)
                if not gate.passed:
                    raise Failure('coarse_gate_failed', '; '.join(gate.errors))
                coarse_cap = _capture_with_cfg(backend, ws, run / 'stage2/coarse-capture', ir, cfg, interior=ir.interior)
                save_checkpoint('stage3_anchor', mark_done='stage2_coarse')
            else:
                from ..backends.base import CaptureBundle
                coarse_cap = CaptureBundle.model_validate(read(coarse_cap_path))

            # Run Stages 3, 4, 5 inside a single persistent Qwen daemon context (loads weights ONCE!).
            qm_path = run / 'optimization/quality-map.json'
            with _make_daemon_ctx(cfg, run) as daemon:
                # ---------------- Stage 3: Global Anchor + StyleBible V1 + Initial QualityMap ----------------
                if 'stage3_anchor' not in state.completed_stages:
                    save_checkpoint('stage3_anchor')
                    if flags.use_global_anchor and daemon is not None:
                        main_img = next(iter(coarse_cap.rgb_paths.values()), None)
                        main_mask = next(iter(coarse_cap.mask_paths.values()), None)
                        if main_img and Path(main_img).is_file():
                            anchor = run_visual_guidance(
                                daemon,
                                dest_dir=run / 'reference/global-anchor',
                                scope='global_anchor',
                                target_id='scene_global',
                                source_image=main_img,
                                source_mask=main_mask,
                                style_bible=ir.style_bible,
                                style_fallback=ir.style,
                                visible_context=f'Full coarse 3D scene ({len(ir.nodes)} elements) with global lighting.',
                                refinement_focus=f'Establish coherent visual style and surface richness for: {effective_prompt}',
                                steps=cfg.qwen_steps,
                                seed=0,
                            )
                            state.anchor_result = anchor.model_dump()
                            if anchor.admitted and ir.style_bible is not None:
                                locked_v1 = ir.style_bible.promote_to_v1(str(Path(anchor.bundle_dir) / 'target.png'))
                                ir = ir.model_copy(update={'style_bible': locked_v1})
                                write(ir_path, ir.model_dump())
                            # Reserved WorldModel hook (honestly returns disabled in image-only mode).
                            wm_res = wm_guide.explore_views(
                                Path(anchor.bundle_dir) / 'target.png', [], ir.style_bible, run / 'guidance/world-model'
                            )
                            write(run / 'guidance/world-model-status.json', wm_res.model_dump())

                    inspect_updates = (
                        drivers.inspect_fn(ir, coarse_cap.model_dump(), run, ledger)
                        if drivers.inspect_fn is not None
                        else {}
                    )
                    qm = _build_initial_quality_map(ir, cfg, coarse_cap, inspect_updates)

                    # Stage 2 dynamic Hero priority promotion (arm G): allows rear-row parametric prototypes to upgrade!
                    if flags.use_quality_map_loop:
                        ir, promo_report = rebalance_heroes(ir, qm, promote_threshold=cfg.promote_threshold)
                        state.promoted_heroes = list(promo_report['promoted_ids'])
                        write(run / 'optimization/hero-rebalance.json', promo_report)
                        write(ir_path, ir.model_dump())

                    write(qm_path, qm.model_dump())
                    save_checkpoint('stage4_hero', mark_done='stage3_anchor')
                else:
                    qm = QualityMap.model_validate(read(qm_path))

                # ---------------- Stage 4: Multi-View Hero / Motion Prototype Refinement ----------------
                if 'stage4_hero' not in state.completed_stages:
                    save_checkpoint('stage4_hero')
                    if flags.use_hero_r2e and drivers.author_hero_fn is not None:
                        hero_protos = [p for p in ir.prototypes if p.authoring_mode in ('hero_code', 'motion_code')]
                        hero_protos.sort(
                            key=lambda p: (
                                -(qm.entries[p.id].priority_score(qm.min_coverage) if p.id in qm.entries else p.priority / 100.0),
                                p.id,
                            )
                        )
                        for idx, proto in enumerate(hero_protos):
                            ref = state.prototype_refs.get(proto.id, {}).get('source_ref')
                            if not ref:
                                continue
                            outcome = refine_hero_prototype(
                                ir=ir, plan=plan, backend=backend, workspace=ws,
                                work_dir=run / f'stage4/hero-{proto.id}',
                                prototype_id=proto.id, source_ref=ref,
                                author_fn=drivers.author_hero_fn,
                                ab_judge_fn=ab_judge,
                                daemon=daemon,
                                quality_map=qm,
                                seed=idx + 1,
                            )
                            state.refinement_outcomes.append(outcome.model_dump())
                        write(qm_path, qm.model_dump())
                    save_checkpoint('stage5_region', mark_done='stage4_hero')

                # ---------------- Stage 5: Adaptive QualityMap / Region Optimization ----------------
                if 'stage5_region' not in state.completed_stages:
                    save_checkpoint('stage5_region')
                    if flags.use_region_r2e:
                        if flags.use_quality_map_loop:
                            for rnd in range(cfg.max_adaptive_rounds):
                                decision = qm.evaluate_stop()
                                if decision.should_stop:
                                    state.stop_decision = decision.model_dump()
                                    break
                                action = qm.next_action()
                                if action is None:
                                    state.stop_decision = qm.evaluate_stop().model_dump()
                                    break
                                if action.kind == 'capture_more_views':
                                    cap = _capture_with_cfg(
                                        backend, ws, run / f'stage5/round-{rnd:02d}-capture-{action.target_id}',
                                        ir, cfg, interior=ir.interior,
                                        hero_target=action.target_id if action.target_kind == 'prototype' else None,
                                    )
                                    extra = (
                                        drivers.inspect_fn(ir, cap.model_dump(), run, ledger).get(action.target_id, {})
                                        if drivers.inspect_fn is not None
                                        else {}
                                    )
                                    cur = qm.entries[action.target_id]
                                    new_cov = float(extra.get('evidence_coverage', cur.evidence_coverage))
                                    new_views = int(extra.get('view_count', cur.view_count + len(cap.cameras)))
                                    qm.record_capture_attempt(action.target_id, new_coverage=new_cov, view_count=new_views)
                                    if new_cov >= qm.min_coverage:
                                        qm.record_evidence(
                                            action.target_id,
                                            evidence_coverage=new_cov,
                                            view_count=new_views,
                                            geometry=extra.get('geometry'),
                                            material=extra.get('material'),
                                            spatial=extra.get('spatial'),
                                            motion=extra.get('motion'),
                                            issues=extra.get('issues'),
                                        )
                                else:
                                    ref = state.prototype_refs.get(action.target_id, {}).get('source_ref')
                                    if action.target_kind == 'prototype' and ref and drivers.author_hero_fn is not None:
                                        outcome = refine_hero_prototype(
                                            ir=ir, plan=plan, backend=backend, workspace=ws,
                                            work_dir=run / f'stage5/round-{rnd:02d}-hero-{action.target_id}',
                                            prototype_id=action.target_id, source_ref=ref,
                                            author_fn=drivers.author_hero_fn,
                                            ab_judge_fn=ab_judge,
                                            daemon=daemon,
                                            quality_map=qm,
                                            seed=100 + rnd,
                                        )
                                        state.refinement_outcomes.append(outcome.model_dump())
                                    elif drivers.author_region_fn is not None:
                                        reg_id = action.target_id
                                        if action.target_kind == 'prototype':
                                            reg_id = next(
                                                (n.region for n in ir.nodes if n.prototype_id == action.target_id),
                                                plan.regions[0].id,
                                            )
                                        outcome = refine_region(
                                            ir=ir, plan=plan, backend=backend, workspace=ws,
                                            work_dir=run / f'stage5/round-{rnd:02d}-region-{reg_id}',
                                            region_id=reg_id, prototype_refs=state.prototype_refs,
                                            author_fn=drivers.author_region_fn,
                                            ab_judge_fn=ab_judge,
                                            daemon=daemon,
                                            quality_map=qm,
                                            seed=100 + rnd,
                                        )
                                        state.refinement_outcomes.append(outcome.model_dump())
                                    else:
                                        # No author callable registered -> stop cleanly.
                                        qm.record_repair_outcome(action.target_id, accepted=False, gain=0.0, remaining_issues=['no_author_driver'])
                            if state.stop_decision is None:
                                state.stop_decision = qm.evaluate_stop().model_dump()
                            write(run / 'optimization/stop-decision.json', state.stop_decision)
                            write(qm_path, qm.model_dump())
                        elif drivers.author_region_fn is not None:
                            for idx, reg in enumerate(plan.regions):
                                outcome = refine_region(
                                    ir=ir, plan=plan, backend=backend, workspace=ws,
                                    work_dir=run / f'stage5/region-{reg.id}',
                                    region_id=reg.id, prototype_refs=state.prototype_refs,
                                    author_fn=drivers.author_region_fn,
                                    ab_judge_fn=ab_judge,
                                    daemon=daemon,
                                    quality_map=qm,
                                    seed=200 + idx,
                                )
                                state.refinement_outcomes.append(outcome.model_dump())
                    save_checkpoint('stage5_5_boundary', mark_done='stage5_region')

                if daemon is not None:
                    gpu_telemetry = dict(daemon.telemetry)

            # ---------------- Stage 5.5: Cross-Region Coordination (Boundary Contracts) ----------------
            if 'stage5_5_boundary' not in state.completed_stages:
                save_checkpoint('stage5_5_boundary')
                if flags.use_boundary_coordination and drivers.author_boundary_fn is not None:
                    for pair in boundary_region_pairs(ir):
                        reg_a, reg_b = pair['regions']
                        outcome = coordinate_boundary(
                            ir=ir, plan=plan, backend=backend, workspace=ws,
                            work_dir=run / f'stage5_5/boundary-{reg_a}-{reg_b}',
                            region_a=reg_a, region_b=reg_b,
                            prototype_refs=state.prototype_refs,
                            author_fn=drivers.author_boundary_fn,
                            ab_judge_fn=ab_judge,
                            quality_map=qm,
                        )
                        state.refinement_outcomes.append(outcome.model_dump())
                    write(qm_path, qm.model_dump())
                save_checkpoint('stage6_deliver', mark_done='stage5_5_boundary')

            # ---------------- Stage 6: Final Validation & Native Deliverable Export ----------------
            if 'stage6_deliver' not in state.completed_stages:
                save_checkpoint('stage6_deliver')
                final_gate = backend.validate_gates(ws, run / 'stage6/final-gates', ir=ir)
                if not final_gate.passed:
                    raise Failure('final_gate_failed', '; '.join(final_gate.errors))
                deliv = backend.export_deliverable(ws, run / 'deliverable')
                if deliv.status != 'reopened':
                    raise Failure('deliverable_reopen_failed', deliv.deliverable_dir)
                state.deliverable = deliv.model_dump()
                save_checkpoint('stage7_independent', mark_done='stage6_deliver')

            # ---------------- Stage 7: Mandatory Isolated Independent Blind Judgment ----------------
            if 'stage7_independent' not in state.completed_stages:
                save_checkpoint('stage7_independent')
                if cfg.external_final:
                    final_status = 'submitted'
                else:
                    if drivers.independent_judge_fn is None:
                        raise Failure('missing_independent_judge', 'Stage 7 independent judge driver is required unless external_final=True')
                    verdict = drivers.independent_judge_fn(Path(state.deliverable['deliverable_dir']), ir, run, ledger)
                    state.independent_score = verdict
                    write(run / 'independent/verdict.json', verdict)
                    final_status = 'scored'

                _, summary_path = ledger.export_usage(run)
                usage_summary = read(summary_path)
                state.metrics = _compute_metrics(
                    ir, plan, state, qm, usage_summary, gpu_telemetry, time.monotonic() - started
                )
                write(run / 'experiment-report.json', {
                    'schema_version': 1,
                    'ablation_arm': cfg.arm,
                    'backend': state.backend,
                    'stop_decision': state.stop_decision,
                    'deliverable': state.deliverable,
                    'independent_score': state.independent_score,
                    'metrics': state.metrics,
                })
                save_checkpoint('done', mark_done='stage7_independent', status=final_status)

            return state.model_dump()
        except (Exception, KeyboardInterrupt) as exc:
            save_checkpoint(status='blocked', error=f'{getattr(exc, "code", type(exc).__name__)}: {exc}')
            raise
