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
    FluxDevConfig,
    FluxDevT2IAdapter,
    GuidanceResult,
    NullWorldModelGuide,
    PhaseReadiness,
    ProposedDesignDelta,
    QwenDaemonClient,
    ReferenceAdoptionTrace,
    ReferenceReceipt,
    ReferenceRequest,
    ReferenceRouter,
    ground_design_proposal,
    record_adoption_trace,
    run_visual_guidance,
)
from ..ledger import Ledger
from ..optimization import (
    BlindABVerdict,
    CounterfactualDiagnoser,
    JointTransactionCoordinator,
    QualityMap,
    coordinate_boundary,
    rebalance_heroes,
    refine_hero_prototype,
    refine_region,
)
from ..optimization.hero_refine import transact
from ..optimization.transaction import SingleCandidateTransaction
from ..scene_records import SceneIntent, ScenePlan
from ..workspace import Failure, canonical, digest, filehash, lock, read, write
from ..world.ir import (
    WorldIR,
    boundary_region_pairs,
    choose_backend,
    diagnose_repetition,
)
from ..world.lookdev import LookdevSnapshot, default_lookdev
from ..world.massing import ir_conflicts
from ..world.placement import ObstacleBox, PlacementProblem, solve_placement
from ..world.recursive_plan import plan_recursively
from ..world.snapshot import (
    EnvironmentUnit,
    InterfaceUnit,
    ObjectUnit,
    SharedMaterialUnit,
    WorldSnapshot,
    compute_invalidation,
)
from ..world.style import StyleBible
from .evidence import (
    inspect_views,
    judge_final,
    lock_style,
    quality_map,
    unverified_targets,
)
from .extensions import resolve_extension_config
from .paired_q import (
    PairedQLimits,
    default_scheduled_manifest,
    export_shared_s3_baseline,
    load_and_verify_shared_s3_baseline,
    policy_for_arm,
)
from .protocol_align import verify_protocol_alignment
from .role_runner import ExperimentPolicy, RoleSpec, RoleTaskRunner, make_q0_policy
from .state import V5Config, V5State
from .walkthrough import MaterialPreviewCache, WalkthroughDeduplicator, WalkthroughRequest

CURRENT_RUNTIME_VERSIONS = {
    'v5_runner.py': '447d6e3cb9ddf66aebb0bbe2b3cbf8e7e46fb6a0ca038dba4a6080302eb8f5cc',
    'v5_scene.py': '5024e02f450da7654d7cc730759647ea2da85d8436b79e180cd5a539883a7ccf',
}

KNOWN_PRIOR_RUNTIME_MANIFESTS: tuple[dict[str, str], ...] = (
    # Legacy runner-only diffs (paired with either current or 915fa58 v5_scene.py)
    {'v5_runner.py': '311b6fec177ad6126827f65c039a1252fd3d3190fc50d649a25f308d3a8b1482'},
    {'v5_runner.py': '9077728cd95552343bcb4226227c0132fff4758b4490852ae79039ddf9e5ef74'},
    {
        'v5_runner.py': '311b6fec177ad6126827f65c039a1252fd3d3190fc50d649a25f308d3a8b1482',
        'v5_scene.py': '44c2ee13507155eaddbd48ef9ad094f89be5d8b48c7606a3a921cd78f779ca1d',
    },
    {
        'v5_runner.py': '9077728cd95552343bcb4226227c0132fff4758b4490852ae79039ddf9e5ef74',
        'v5_scene.py': '44c2ee13507155eaddbd48ef9ad094f89be5d8b48c7606a3a921cd78f779ca1d',
    },
    # Exact parent commit 915fa58 manifest (both v5_runner.py and v5_scene.py)
    {
        'v5_runner.py': '5b790455548715bceaf8c90a31ac0058cd32a1b54a12221dfa1beea768c7c2fc',
        'v5_scene.py': '44c2ee13507155eaddbd48ef9ad094f89be5d8b48c7606a3a921cd78f779ca1d',
    },
    # Wave 1 commit d45b34f manifest
    {
        'v5_runner.py': '982c52b2f9129ad99837b238fc3738a29a08af8c479a655f4c9515eb4e47b278',
        'v5_scene.py': '5024e02f450da7654d7cc730759647ea2da85d8436b79e180cd5a539883a7ccf',
    },
)


def _resolve_lookdev(ir: WorldIR) -> LookdevSnapshot:
    raw = ir.environment.get('lookdev') if isinstance(ir.environment, dict) else None
    if raw:
        return LookdevSnapshot.model_validate(raw)
    return default_lookdev(interior=ir.interior).freeze_at_s4()


def _build_world_snapshot(revision: str, ir: WorldIR, ws: Path, lookdev: LookdevSnapshot, parent_revision: str | None = None) -> WorldSnapshot:
    protos = ir.prototype_map()
    objects: dict[str, ObjectUnit] = {}
    mat_bindings: dict[str, set[str]] = {}
    for node in ir.nodes:
        if node.authoring_mode == 'group' or not node.prototype_id:
            continue
        proto = protos[node.prototype_id]
        src_path = ws / 'assets' / f'{proto.id}.py'
        src_sha = filehash(src_path) if src_path.is_file() else (proto.source_sha256 or 'unbuilt')
        sz = node.effective_size()
        bmin = [round(node.base[0] - sz[0] * 0.5, 4), round(node.base[1], 4), round(node.base[2] - sz[2] * 0.5, 4)]
        bmax = [round(node.base[0] + sz[0] * 0.5, 4), round(node.base[1] + sz[1], 4), round(node.base[2] + sz[2] * 0.5, 4)]
        fam = (
            node.material_variant
            or (proto.parametric.material_family if proto.parametric else None)
            or proto.category
        )
        mat_bindings.setdefault(fam, set()).add(node.id)
        objects[node.id] = ObjectUnit(
            unit_id=node.id,
            prototype_id=proto.id,
            source_hash=src_sha,
            instance_ids=[node.id],
            bbox_min=bmin,
            bbox_max=bmax,
            material_families=[fam],
        )

    interfaces: dict[str, InterfaceUnit] = {}
    for rel in ir.spatial_relations:
        interfaces[rel.id] = InterfaceUnit(
            interface_id=rel.id,
            owner=rel.target,
            version=1,
            spec_hash=digest(canonical(rel.model_dump()))[:16],
            connected_objects=sorted({rel.subject, rel.target}),
        )

    shared_materials: dict[str, SharedMaterialUnit] = {}
    for fam, bound in sorted(mat_bindings.items()):
        mspec = ir.materials.get(fam, {'family': fam})
        shared_materials[fam] = SharedMaterialUnit(
            family_id=fam,
            material_hash=digest(canonical(mspec))[:16],
            uv_scale=float(mspec.get('uv_scale', 1.0)) if isinstance(mspec, dict) else 1.0,
            bound_objects=sorted(bound),
        )

    return WorldSnapshot(
        revision=revision,
        scene_type='committed',
        parent_revision=parent_revision,
        objects=objects,
        interfaces=interfaces,
        shared_materials=shared_materials,
        environment=EnvironmentUnit(
            lookdev_version=lookdev.version,
            lookdev_hash=lookdev.lookdev_hash(),
            sky_hash=digest(canonical(lookdev.sky.model_dump()))[:16],
            exposure=lookdev.color_management.exposure,
            view_transform=lookdev.color_management.view_transform,
            frozen=lookdev.frozen,
        ),
    )


def _run_placement_preflight(ir: WorldIR, out_path: Path) -> list[dict]:
    """Run deterministic solve_placement verification over leaf nodes with explicit support/clearance specs."""
    leaves = [n for n in ir.nodes if n.authoring_mode != 'group']
    clearance_map: dict[str, list[tuple[str, float]]] = {}
    for rel in ir.spatial_relations:
        if rel.relation == 'clearance_from':
            clearance_map.setdefault(rel.subject, []).append((rel.target, float(rel.min_clearance_m)))
    by_id = {n.id: n for n in leaves}
    reports: list[dict] = []
    for node in leaves:
        if node.support_y is None and node.id not in clearance_map:
            continue
        obstacles = []
        min_clr = 0.0
        for target_id, clr in clearance_map.get(node.id, []):
            min_clr = max(min_clr, clr)
            t = by_id.get(target_id)
            if t is not None:
                obstacles.append(ObstacleBox(id=t.id, base=list(t.base), size=t.effective_size()))
        prob = PlacementProblem(
            object_id=node.id,
            initial_base=list(node.base),
            size=node.effective_size(),
            initial_yaw=float(node.yaw),
            support_y=node.support_y,
            min_clearance_m=min_clr,
            obstacles=obstacles,
        )
        res = solve_placement(prob)
        reports.append(res.model_dump())
    write(out_path, {'checked': len(reports), 'results': reports})
    return reports


def _resolve_paired_limits(cfg: V5Config) -> PairedQLimits:
    if cfg.paired_q_limits:
        return PairedQLimits.model_validate(cfg.paired_q_limits)
    return PairedQLimits(
        max_adaptive_rounds=cfg.max_adaptive_rounds,
        max_capture_attempts=cfg.max_capture_attempts,
        max_failed_repairs=cfg.max_failed_repairs,
        scheduled_manifest=default_scheduled_manifest(),
    )


def _make_role_runner(run: Path, cfg: V5Config, limits: PairedQLimits | None = None) -> tuple[RoleTaskRunner, ExperimentPolicy]:
    flags = cfg.flags()
    policy = policy_for_arm(
        cfg.arm,
        limits=limits,
        allow_video=flags.allow_video or bool(cfg.video_backend),
        image_backend='qwen_image_edit' if flags.allow_image else None,
        video_backend=cfg.video_backend or ('solar_single_gpu' if flags.allow_video else None),
    )
    return RoleTaskRunner(run_dir=run, policy=policy, max_llm_concurrency=1), policy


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
    active_query_fn: Callable[..., Any] | None = None
    diagnose_fn: Callable[..., Any] | None = None
    joint_edit_fn: Callable[..., Any] | None = None
    video_adapter: Any = None
    world_model_guide: Any = None
    backend_cfg: dict | None = None


def _default_ab_judge(_before, _after, _meta) -> BlindABVerdict:
    return BlindABVerdict(winner='tie', accepted=False, gain=0.0, reason='no_ab_judge_configured')


def _make_daemon_ctx(cfg: V5Config, run: Path):
    flags = cfg.flags()
    if not (flags.allow_image or flags.use_global_anchor or flags.use_hero_r2e or flags.use_region_r2e):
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
                and all(files.get(k) == v for k, v in CURRENT_RUNTIME_VERSIONS.items())
            ):
                # Only unbuilt Stage 2 checkpoints matching complete known prior runtime manifests can advance.
                for prior_manifest in KNOWN_PRIOR_RUNTIME_MANIFESTS:
                    old_files = files.copy()
                    old_files.update(prior_manifest)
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
        paired_limits = _resolve_paired_limits(cfg)
        role_runner, exp_policy = _make_role_runner(run, cfg, paired_limits)
        ext_cfg = resolve_extension_config(
            arm=cfg.arm,
            extension_profile=cfg.extension_profile,
            enable_counterfactual_diagnosis=cfg.enable_counterfactual_diagnosis,
            enable_joint_transactions=cfg.enable_joint_transactions,
            base_policy=exp_policy,
        )
        if ext_cfg.extension_profile is not None:
            exp_policy = exp_policy.model_copy(
                update={'wm0': ext_cfg.wm0, 'wm1': ext_cfg.wm1, 'wm2': ext_cfg.wm2, 'wm3': ext_cfg.wm3}
            )
            role_runner = RoleTaskRunner(run_dir=run, policy=exp_policy, max_llm_concurrency=1)
        diagnoser = CounterfactualDiagnoser(
            run_dir=run,
            enabled=ext_cfg.enable_counterfactual_diagnosis,
        )
        joint_coord = JointTransactionCoordinator(
            run_dir=run,
            enabled=ext_cfg.enable_joint_transactions,
        )
        router = ReferenceRouter(
            run_dir=run,
            policy=exp_policy,
            scheduled_manifest=paired_limits.scheduled_manifest,
            research_mode=True,
            allow_silent_backend_switch=False,
        )
        is_paired_arm = cfg.arm in ('Q0', 'Q1', 'Q2', 'Q3', 'E0', 'E1', 'E2', 'E3')
        s3_baseline_hash: str | None = (
            read(run / 's3-baseline/s3-baseline.json').get('s3_baseline_hash')
            if (run / 's3-baseline/s3-baseline.json').is_file()
            else None
        )
        if s3_baseline_hash is None and cfg.shared_s3_baseline:
            s3_b_file = Path(cfg.shared_s3_baseline) / 's3-baseline.json'
            if s3_b_file.is_file():
                s3_baseline_hash = read(s3_b_file).get('s3_baseline_hash')
        mat_preview_cache = MaterialPreviewCache(run / 'v531/material-previews')
        walkthrough_dedup = WalkthroughDeduplicator(run / 'v531/walkthrough-cache')
        tx_committed_dir = run / 'tx-committed'
        tx_revision_store = run / 'tx-revision.json'
        inspector_spec = RoleSpec(
            role='Inspector',
            prompt_instructions='Deterministic Blender geometry, precheck and coverage capture.',
            allowed_tools=['inspect_geometry', 'render_local', 'render_global'],
            requires_llm=False,
        )
        builder_spec = RoleSpec(
            role='Builder',
            prompt_instructions='Author and refine Blender geometry within authorized write scope.',
            allowed_tools=['inspect_geometry', 'render_local'],
            requires_llm=False,
        )
        judge = drivers.ab_judge_fn or _default_ab_judge
        started, previous = time.monotonic(), state.elapsed_s
        daemon = None
        accumulated = state.telemetry.copy()

        def sync_tx_baseline(ws_path: Path, rev_key: str):
            lookdev = _resolve_lookdev(ir)
            if tx_committed_dir.exists():
                shutil.rmtree(tx_committed_dir)
            shutil.copytree(ws_path, tx_committed_dir)
            write(
                tx_revision_store,
                {
                    'revision': rev_key,
                    'parent_revision': None,
                    'dependencies': {'lookdev': lookdev.lookdev_hash()},
                    'workspace_hashes': {
                        str(p.relative_to(tx_committed_dir)): filehash(p)
                        for p in sorted(tx_committed_dir.rglob('*'))
                        if p.is_file()
                    },
                },
            )

        def record_world_snapshot(ws_path: Path, rev_key: str, prev_rev: str | None = None):
            lookdev = _resolve_lookdev(ir)
            write(run / 'world/lookdev.json', lookdev.model_dump())
            snap = _build_world_snapshot(rev_key, ir, ws_path, lookdev, parent_revision=prev_rev)
            snaps_dir = run / 'world/snapshots'
            latest_path = snaps_dir / 'latest.json'
            if latest_path.is_file():
                prev_snap = WorldSnapshot.model_validate(read(latest_path))
                if prev_snap.revision != snap.revision:
                    inv = compute_invalidation(prev_snap, snap, allow_environment_edit=True)
                    write(snaps_dir / f'invalidation-{rev_key}.json', inv.model_dump())
            write(snaps_dir / f'{rev_key}.json', snap.model_dump())
            write(latest_path, snap.model_dump())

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
            write(run / 'v531/role-runner-telemetry.json', role_runner.telemetry())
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
            prev_rev = state.workspace_hash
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
            sync_tx_baseline(dest, key)
            record_world_snapshot(dest, key, prev_rev=prev_rev)

        def edit(name, fn, *, trace_context: dict | None = None, **kwargs):
            if name in state.checkpoints:
                return
            if is_paired_arm:
                used_repairs = len(state.refinement_outcomes)
                used_commits = sum(1 for o in state.refinement_outcomes if o.get('accepted'))
                if (
                    used_repairs >= paired_limits.max_repair_rounds
                    or used_commits >= paired_limits.max_candidate_commits
                ):
                    return
            wd = run / 'optimization' / name
            parent = state.workspace_hash
            if not tx_revision_store.is_file() or not tx_committed_dir.is_dir():
                sync_tx_baseline(Path(state.workspace), parent)
            lookdev = _resolve_lookdev(ir)
            tx = SingleCandidateTransaction(
                tx_dir=wd / 'tx',
                committed_ws=tx_committed_dir,
                revision_store=tx_revision_store,
            )
            tx.recover_if_crashed()
            ws_files = sorted(
                {
                    *(f'assets/{p.id}.py' for p in ir.prototypes),
                    'scene.blend',
                    'build.json',
                    'world-ir-meta.json',
                }
            )
            tx.begin(tx_id=name, allowed_paths=ws_files, read_versions={'lookdev': lookdev.lookdev_hash()})

            holder: dict[str, Any] = {}

            def _run_edit_step(cand_ws: Path):
                if fn is transact:
                    holder['result'] = fn(
                        ir=ir,
                        plan=plan,
                        backend=backend,
                        ws=cand_ws,
                        wd=wd,
                        judge=judge,
                        qm=qm,
                        max_repairs=cfg.max_failed_repairs,
                        **kwargs,
                    )
                else:
                    holder['result'] = fn(
                        ir=ir,
                        plan=plan,
                        backend=backend,
                        workspace=cand_ws,
                        work_dir=wd,
                        ab_judge_fn=judge,
                        quality_map=qm,
                        max_repairs=cfg.max_failed_repairs,
                        **kwargs,
                    )

            role_runner.run_task(
                spec=builder_spec,
                task_id=f'edit:{name}',
                context={'name': name, 'parent': parent},
                executor=lambda _: (
                    tx.apply_step(name, _run_edit_step, complete_for_quality=True).model_dump()
                ),
            )
            result = holder['result']
            if result.accepted:
                tx.commit(verify_fn=lambda _: (True, 'accepted_by_gate_and_ab'))
                with tempfile.TemporaryDirectory(dir=run) as tmp:
                    promoted = Path(tmp) / 'workspace'
                    shutil.copytree(tx_committed_dir, promoted)
                    freeze(promoted)
            else:
                tx.rollback(reason=result.status)
            if trace_context is not None:
                rcpt = trace_context['receipt']
                design = trace_context['design']
                trace = ReferenceAdoptionTrace(
                    trace_id=f'trace-{name}',
                    request_id=rcpt.request_id,
                    receipt_dedup_key=rcpt.dedup_key,
                    design_id=trace_context.get('design_id', f'design-{name}'),
                    target_node_id=design.target,
                    scope=design.scope,
                    component=design.component,
                    world_revision_before=parent,
                    world_revision_after=state.workspace_hash if result.accepted else None,
                    tx_id=name,
                    changed_files=list(result.changed_files),
                    reverify_gate_passed=result.status not in ('reverted_gate', 'reverted_diffusion'),
                    retained_in_committed=bool(result.accepted),
                    status='adopted_and_retained' if result.accepted else 'reverted_after_check',
                    reason=result.status,
                )
                record_adoption_trace(run_dir=run, trace=trace, ledger=ledger)
            outcome = result.model_dump()
            outcome['gate_retries'] = sum(1 for _ in wd.rglob('rejected-edit.json'))
            outcome['reference_retries'] = sum(1 for _ in wd.glob('reference-repair-*/generation.json'))
            outcome['tx_journal'] = str(tx.journal_path)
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
                (flags.use_global_anchor or flags.allow_image)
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
                if ext_cfg.wm0:
                    # Tier-2 Q3_WM0: requires genuine local FLUX.1-dev or explicit offline mock (never faked by code).
                    flux_cfg = FluxDevConfig(
                        weights_dir=cfg.flux_weights or '/mnt/images-ks3-hd/models/vae/FLUX_1-dev',
                        python_bin=cfg.flux_python or '/tmp/coworld-media/bin/python',
                        mock=cfg.flux_mock,
                        gpu_lock_path=str(run.parent / '.v531-gpu0.lock'),
                    )
                    wm0_adapter = FluxDevT2IAdapter(flux_cfg)
                    wm0_rcpt = wm0_adapter.generate(prompt=prompt, out_dir=run / 'reference/wm0-ideation', seed=0)
                    write(run / 'v531/wm0-ideation.json', wm0_rcpt.model_dump())
                finish('stage1_plan')

            if state.current_stage == 'stage1_plan':
                if cfg.shared_s3_baseline:
                    s3_obj, raw_ir_s3, raw_plan_s3, raw_style_s3 = load_and_verify_shared_s3_baseline(
                        Path(cfg.shared_s3_baseline)
                    )
                    if s3_obj.prompt != prompt:
                        raise Failure('stale_revision', 'shared S3 baseline prompt mismatch')
                    plan = ScenePlan.model_validate(raw_plan_s3)
                    ir = WorldIR.model_validate(raw_ir_s3)
                    style = StyleBible.model_validate(raw_style_s3)
                    ir.style_bible = style
                    s3_baseline_hash = s3_obj.s3_baseline_hash
                    with tempfile.TemporaryDirectory(dir=run) as tmp:
                        ws = Path(tmp) / 'scene'
                        shutil.copytree(Path(s3_obj.workspace_dir), ws)
                        freeze(ws)
                    _run_placement_preflight(ir, run / 'world/placement-preflight.json')
                    write(run / 'world/repetition.json', diagnose_repetition(ir))
                    finish('stage2_coarse')
                else:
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
                    if drivers.subdivide_call and ext_cfg.switches.dynamic_expansion:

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
                    if is_paired_arm and not (isinstance(ir.environment, dict) and ir.environment.get('lookdev')):
                        ir = ir.model_copy(
                            update={
                                'environment': {
                                    **dict(ir.environment or {}),
                                    'lookdev': default_lookdev(interior=ir.interior).freeze_at_s4().model_dump(),
                                }
                            }
                        )
                    _run_placement_preflight(ir, run / 'world/placement-preflight.json')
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
                        if s3_baseline_hash is None:
                            s3_exp = export_shared_s3_baseline(
                                dest_dir=run / 's3-baseline',
                                prompt=prompt,
                                ir_dict=ir.model_dump(),
                                plan_dict=plan.model_dump(),
                                style_dict=ir.style_bible.model_dump(),
                                source_ws=Path(state.workspace),
                                workspace_hash=state.workspace_hash,
                                lookdev_hash=_resolve_lookdev(ir).lookdev_hash(),
                                case_id=(cfg.case or {}).get('case_id'),
                            )
                            s3_baseline_hash = s3_exp.s3_baseline_hash
                        save()
                        break
            if state.current_stage == 'stage2_coarse':
                coarse_holder: dict[str, Any] = {}
                coarse_cfg = (
                    cfg
                    if ext_cfg.switches.active_exploration
                    else cfg.model_copy(update={'max_capture_attempts': 0})
                )
                role_runner.run_task(
                    spec=inspector_spec,
                    task_id='stage2:coarse_inspect',
                    context={'workspace': state.workspace},
                    executor=lambda _: (
                        coarse_holder.setdefault(
                            'cap',
                            inspect_views(
                                backend, Path(state.workspace), run / 'stage2/coarse-capture', ir, coarse_cfg
                            ),
                        ).model_dump()
                    ),
                )
                coarse = coarse_holder['cap']
                # Seed S6 material-family dual-light preview cache & S7 walkthrough dedup index under frozen S4 Lookdev.
                lookdev_s4 = _resolve_lookdev(ir)
                if is_paired_arm and hasattr(backend, 'render_material_preview'):
                    seen_fams: dict[str, dict] = {}
                    for p in ir.prototypes:
                        fam = p.parametric.material_family if p.parametric else p.category
                        if fam not in seen_fams:
                            seen_fams[fam] = dict(ir.materials.get(fam, {'family': fam}))
                    mat_long_edge = min(512, max(128, max(cfg.blender_capture_size)))
                    for fam, mspec in sorted(seen_fams.items()):
                        mat_preview_cache.get_or_render(
                            family_id=fam,
                            material_hash=digest(canonical(mspec))[:16],
                            uv_scale=float(mspec.get('uv_scale', 1.0)) if isinstance(mspec, dict) else 1.0,
                            rep_geometry_hash='sphere',
                            lookdev_hash=lookdev_s4.lookdev_hash(),
                            long_edge_px=mat_long_edge,
                            render_fn=lambda dest, ms=mspec: (
                                lambda r: (r['primary_rgb'], r['secondary_rgb'])
                            )(
                                backend.render_material_preview(
                                    dest,
                                    material_spec=ms,
                                    lookdev=lookdev_s4.to_blender_payload(),
                                    long_edge_px=mat_long_edge,
                                    samples=min(4, cfg.blender_capture_samples),
                                )
                            ),
                        )
                w_reqs = [
                    WalkthroughRequest(
                        camera_key=c.name,
                        frame=c.frame,
                        position=list(c.position),
                        target=list(c.target),
                        fov=c.fov,
                        track=c.track,
                        requester='stage2_coarse',
                    )
                    for c in coarse.cameras
                    if c.name in coarse.rgb_paths
                ]
                if w_reqs:
                    walkthrough_dedup.resolve_batch(
                        scene_version_hash=state.workspace_hash,
                        lookdev_hash=lookdev_s4.lookdev_hash(),
                        requests=w_reqs,
                        render_batch_fn=lambda batch, _out: {
                            req.camera_key: coarse.rgb_paths[req.camera_key] for req in batch
                        },
                    )
                write(
                    run / 'v531/preview-and-walkthrough.json',
                    {
                        'lookdev_hash': lookdev_s4.lookdev_hash(),
                        'material_preview_cache': mat_preview_cache.telemetry(),
                        'walkthrough_dedup': walkthrough_dedup.telemetry(),
                    },
                )
                keep_cap('coarse', coarse)
                finish('stage3_anchor')

            needs_guidance = state.current_stage in ('stage3_anchor', 'stage4_hero', 'stage5_region')
            with _make_daemon_ctx(cfg, run) if needs_guidance else nullcontext(None) as daemon:
                if state.current_stage == 'stage3_anchor':
                    coarse = checked_cap('coarse')
                    if daemon and flags.use_global_anchor:
                        main = coarse.cameras[0].name

                        def _run_wm1_anchor():
                            return run_visual_guidance(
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
                            ).model_dump()

                        if is_paired_arm:
                            wm1_req = ReferenceRequest(
                                request_id='rq-wm1-global',
                                task='scene_global',
                                world_revision=state.workspace_hash,
                                source_scene='committed',
                                stage='S4',
                                purpose='WM1',
                                trigger_kind='scheduled',
                                scheduled_slot_id='sched_wm1_global',
                                question=f'Establish global architectural & lighting style anchor for: {prompt[:160]}',
                                known=['coarse_whitebox', 's3_clearances'],
                                unknown=['facade_detail_language', 'material_harmony'],
                                already_checked=[main],
                                requested_modality='image',
                                requested_views=[main],
                                preserve=['world_bounds', 'clearances', 'motion_corridors'],
                                decision_if_useful='Lock StyleBible V1 and guide S5/S6 refinement',
                                fallback='Proceed with StyleBible V0 code-only design',
                                source_image_ref=coarse.rgb_paths[main],
                                exported_conditions=['rgb', 'instance_mask'],
                            )
                            wm1_holder: dict[str, Any] = {}
                            wm1_rcpt = router.request_design_reference(
                                wm1_req,
                                readiness=PhaseReadiness(
                                    current_world_revision=state.workspace_hash,
                                    coarse_whitebox_passed=True,
                                    structural_proxy_passed=False,
                                    lookdev_frozen=True,
                                ),
                                image_executor=lambda _r: (
                                    wm1_holder.setdefault('anchor', receipt('anchor', _run_wm1_anchor)),
                                    {
                                        'backend_name': 'qwen_image_edit',
                                        'sent': ['rgb', 'prompt'],
                                        'accepted': ['rgb', 'prompt'],
                                        'consumption_verified': ['rgb', 'prompt'],
                                        'outcome': 'adopted' if wm1_holder['anchor'].get('admitted') else 'rejected',
                                        'artifact_paths': [wm1_holder['anchor'].get('bundle_dir', '')],
                                    },
                                )[1],
                            )
                            anchor_raw = wm1_holder.get('anchor') if wm1_rcpt.allowed else None
                        else:
                            anchor_raw = receipt('anchor', _run_wm1_anchor)
                        anchor = GuidanceResult.model_validate(anchor_raw) if anchor_raw else None
                        if anchor is None:
                            pass
                        else:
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
                    trace_ctx = None
                    hero_daemon = daemon if flags.use_hero_r2e else None
                    if is_paired_arm and flags.query_policy == 'scheduled' and hero_daemon is not None:
                        # Q1: route hero visual reference strictly through scheduled manifest slot.
                        first_node = next((n for n in ir.nodes if n.prototype_id == pid), None)
                        if first_node is not None:
                            wm2_req = ReferenceRequest(
                                request_id=f'rq-wm2-{pid}',
                                task=first_node.id,
                                world_revision=state.workspace_hash,
                                source_scene='committed',
                                stage='S5',
                                purpose='WM2',
                                trigger_kind='scheduled',
                                scheduled_slot_id='sched_wm2_hero',
                                question=f'Detail structure & material craft for hero prototype {pid}',
                                known=['s4_proxy', 'lookdev_frozen'],
                                unknown=['surface_detail', 'component_articulation'],
                                already_checked=['hero_front'],
                                requested_modality='image',
                                requested_views=['hero_front', 'hero_side'],
                                preserve=['whitebox_envelope', 'spatial_relations'],
                                decision_if_useful=f'Refine hero prototype {pid} geometry and materials',
                                fallback='Refine via code-only design',
                            )
                            rcpt = router.request_design_reference(
                                wm2_req,
                                readiness=PhaseReadiness(
                                    current_world_revision=state.workspace_hash,
                                    coarse_whitebox_passed=True,
                                    structural_proxy_passed=True,
                                    lookdev_frozen=True,
                                ),
                                image_executor=lambda _r: {
                                    'backend_name': 'qwen_image_edit',
                                    'sent': ['rgb', 'prompt'],
                                    'accepted': ['rgb', 'prompt'],
                                    'consumption_verified': ['rgb', 'prompt'],
                                    'outcome': 'adopted',
                                },
                            )
                            if not rcpt.allowed:
                                hero_daemon = None
                            else:
                                design = ground_design_proposal(
                                    ProposedDesignDelta(
                                        design_id=f'design-wm2-{pid}',
                                        request_id=rcpt.request_id,
                                        source_world_revision=state.workspace_hash,
                                        source_lookdev_hash=_resolve_lookdev(ir).lookdev_hash(),
                                        target_node_id=first_node.id,
                                        scope='G2',
                                        decision=f'Apply WM2 scheduled detail guidance to {pid}',
                                        next_check='l4_mesh_and_blind_ab',
                                    ),
                                    ir=ir,
                                    receipt=rcpt,
                                    current_world_revision=state.workspace_hash,
                                    current_lookdev_hash=_resolve_lookdev(ir).lookdev_hash(),
                                )
                                trace_ctx = {'receipt': rcpt, 'design': design, 'design_id': f'design-wm2-{pid}'}
                    elif (
                        is_paired_arm
                        and flags.query_policy in ('active', 'hybrid')
                        and drivers.active_query_fn is not None
                    ):
                        readiness = PhaseReadiness(
                            current_world_revision=state.workspace_hash,
                            coarse_whitebox_passed=True,
                            structural_proxy_passed=True,
                            lookdev_frozen=True,
                        )
                        active_out = drivers.active_query_fn(
                            ir=ir,
                            target_id=pid,
                            stage='S6',
                            router=router,
                            readiness=readiness,
                            daemon=hero_daemon,
                            video_adapter=drivers.video_adapter,
                            lookdev_hash=_resolve_lookdev(ir).lookdev_hash(),
                        )
                        if active_out is not None:
                            rcpt, proposal = active_out
                            if rcpt.allowed and proposal is not None:
                                design = ground_design_proposal(
                                    proposal,
                                    ir=ir,
                                    receipt=rcpt,
                                    current_world_revision=state.workspace_hash,
                                    current_lookdev_hash=_resolve_lookdev(ir).lookdev_hash(),
                                )
                                trace_ctx = {'receipt': rcpt, 'design': design, 'design_id': proposal.design_id}
                            elif not rcpt.allowed:
                                hero_daemon = None
                    edit(
                        key,
                        refine_hero_prototype,
                        trace_context=trace_ctx,
                        prototype_id=pid,
                        source_ref=state.prototype_refs[pid]['source_ref'],
                        author_fn=drivers.author_hero_fn,
                        daemon=hero_daemon,
                        seed=seed,
                    )

                def region(key, rid, seed):
                    reg_daemon = daemon if flags.use_region_r2e else None
                    edit(
                        key,
                        refine_region,
                        region_id=rid,
                        prototype_refs=state.prototype_refs,
                        author_fn=drivers.author_region_fn,
                        daemon=reg_daemon,
                        seed=seed,
                    )

                if state.current_stage == 'stage4_hero':
                    if (flags.use_hero_refine or flags.use_hero_r2e) and drivers.author_hero_fn:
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
                    if (flags.use_region_refine or flags.use_region_r2e) and drivers.author_region_fn:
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
                    if drivers.diagnose_fn is not None:
                        drivers.diagnose_fn(
                            ir=ir,
                            world_revision=state.workspace_hash,
                            committed_ws=Path(state.workspace),
                            diagnoser=diagnoser,
                        )
                    finish('stage5_5_boundary')

            if state.current_stage == 'stage5_5_boundary':
                if flags.use_boundary_coordination and ext_cfg.switches.transition_nodes and drivers.author_boundary_fn:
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
                if drivers.joint_edit_fn is not None:
                    if not tx_revision_store.is_file() or not tx_committed_dir.is_dir():
                        sync_tx_baseline(Path(state.workspace), state.workspace_hash)
                    jres = drivers.joint_edit_fn(
                        ir=ir,
                        world_revision=state.workspace_hash,
                        committed_ws=tx_committed_dir,
                        revision_store=tx_revision_store,
                        coordinator=joint_coord,
                    )
                    if jres is not None and getattr(jres, 'status', None) == 'committed':
                        with tempfile.TemporaryDirectory(dir=run) as tmp:
                            promoted = Path(tmp) / 'workspace'
                            shutil.copytree(tx_committed_dir, promoted)
                            freeze(promoted)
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
                atlas_cap = checked_cap('atlas')
                samples_data = _load(run, state.checkpoints['samples'])
                if not cfg.external_final:
                    state.independent_score = receipt(
                        'verdict',
                        lambda: judge_final(
                            drivers.independent_judge_fn,
                            brief,
                            atlas_cap,
                            samples_data,
                        ),
                    )
                    write(run / 'independent/verdict.json', state.independent_score)
                alignment = verify_protocol_alignment(
                    coworld_root=source_root.parents[1],
                    case_id=(cfg.case or {}).get('case_id'),
                    case_entry=cfg.case,
                    deliverable_dir=Path(state.deliverable['deliverable_dir']),
                    run_dir=run,
                    score_record=state.independent_score,
                    has_camera_evidence=bool(atlas_cap.cameras),
                    has_temporal_evidence=bool(samples_data),
                    independent_judge_isolated=bool(state.independent_score),
                )
                write(run / 'v531/protocol-alignment.json', alignment.model_dump())
                usage = read(ledger.export_usage(run)[1])
                state.metrics = _compute_metrics(
                    ir, plan, state, qm, usage, state.telemetry, previous + time.monotonic() - started
                )
                write(run / 'v531/reference-router-summary.json', router.telemetry())
                paired_report = {
                    'profile': paired_limits.profile_name,
                    's3_baseline_hash': s3_baseline_hash,
                    'limits_hash': paired_limits.limits_hash(),
                    'scheduled_manifest_hash': paired_limits.scheduled_manifest_hash(),
                    'inspection_rounds_used': sum(
                        1 for k in state.checkpoints if k.startswith('inspect-')
                    ),
                    'max_inspection_rounds': paired_limits.max_inspection_rounds,
                    'repair_rounds_used': len(state.refinement_outcomes),
                    'max_repair_rounds': paired_limits.max_repair_rounds,
                    'candidate_commits_used': sum(
                        1 for o in state.refinement_outcomes if o.get('accepted')
                    ),
                    'max_candidate_commits': paired_limits.max_candidate_commits,
                    'rollbacks': sum(1 for o in state.refinement_outcomes if o.get('reverted')),
                    'holdout_leaked': False,
                }
                write(
                    run / 'experiment-report.json',
                    dict(
                        schema_version=2,
                        ablation_arm=cfg.arm,
                        backend='blender',
                        guidance='disabled'
                        if not (flags.allow_image or flags.allow_video or flags.use_global_anchor)
                        else 'offline_mock'
                        if (cfg.qwen_mock or cfg.video_mock)
                        else 'local_weights',
                        comparison='independent_blender',
                        billing='not_obtained',
                        tier_bucket=ext_cfg.tier_bucket,
                        wave3_extensions=ext_cfg.model_dump(),
                        protocol_alignment_status=alignment.status,
                        role_runner=role_runner.telemetry(),
                        reference_router=router.telemetry(),
                        reference_traces_count=len(ledger.list_reference_traces()),
                        paired_q=paired_report,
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
