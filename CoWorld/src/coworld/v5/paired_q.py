"""Paired Q0-Q3 experiment protocol: shared neutral S3 baseline, paired_q limits, and cross-arm auditor.

Implements CoWorld V5.3.1 Sections 10.1-10.2 and 11.2:
- One neutral S3 coarse whitebox + base lighting is built once (0 generative calls), frozen with
  `s3_baseline_hash`, and shared read-only across Q0, Q1, Q2, and Q3.
- All four Q arms share one frozen `paired_q` limits profile (inspection rounds, repair rounds,
  candidate commits, adaptive rounds) expanded to concrete integers with `limits_hash()`.
  Querying NEVER grants extra code-repair or candidate-commit rounds.
- Q1 and Q3 share the EXACT SAME frozen `scheduled_manifest` (`scheduled_manifest_hash()`).
- Q0 disables all WM0-WM3 & generative backends; Q2 forbids pre-scheduled queries (active only);
  Q3 == Full (hybrid: scheduled manifest + active requests, WM0 off).
"""

import shutil
from pathlib import Path
from typing import Any

from pydantic import Field

from ..contracts import Strict
from ..guidance.reference_router import ReferenceReceipt, ScheduledQuerySpec
from ..workspace import Failure, canonical, digest, filehash, read, write
from .role_runner import ExperimentPolicy, make_q0_policy


class PairedQLimits(Strict):
    """Frozen concrete limits shared identically across Q0, Q1, Q2, and Q3."""

    profile_name: str = 'paired_q'
    max_inspection_rounds: int = Field(default=6, ge=1, le=64)
    max_repair_rounds: int = Field(default=12, ge=1, le=64)
    max_candidate_commits: int = Field(default=12, ge=1, le=128)
    max_adaptive_rounds: int = Field(default=6, ge=1, le=64)
    max_capture_attempts: int = Field(default=2, ge=1, le=10)
    max_failed_repairs: int = Field(default=2, ge=1, le=10)
    max_video_requests: int | None = Field(default=5, ge=1, le=32)
    scheduled_manifest: list[ScheduledQuerySpec] = Field(default_factory=list)

    def reserved_repair_rounds_after(self, stage: str, *, is_adaptive: bool = False) -> int:
        """Reserve downstream region/adaptive repair rounds so early heroes cannot starve later stages."""
        if self.max_repair_rounds < 10:
            return 0
        region_res = max(2, self.max_repair_rounds // 4)
        adaptive_res = max(2, self.max_repair_rounds // 6)
        if stage in ('stage3_anchor', 'stage4_hero'):
            return region_res + adaptive_res
        if stage == 'stage5_region' and not is_adaptive:
            return adaptive_res
        return 0

    def limits_hash(self) -> str:
        payload = self.model_dump(exclude={'scheduled_manifest'})
        return digest(canonical(payload))

    def scheduled_manifest_hash(self) -> str:
        return digest(canonical([s.model_dump() for s in self.scheduled_manifest]))


def default_scheduled_manifest(
    views: list[str] | None = None,
    *,
    modality: str = 'image',
    include_joint_video: bool = False,
) -> list[ScheduledQuerySpec]:
    """Frozen default scheduled query manifest shared identically by Q1 and Q3 (or E2 video / E3 joint)."""
    v = list(views or ['overview_main'])
    slots = [
        ScheduledQuerySpec(
            slot_id='sched_wm1_global',
            purpose='WM1',
            stage='S4',
            task='scene_global',
            requested_modality=modality,
            requested_views=v,
            requires_real_defect=False,
        ),
        ScheduledQuerySpec(
            slot_id='sched_wm2_hero',
            purpose='WM2',
            stage='S5',
            task='hero_primary',
            requested_modality=modality,
            requested_views=['hero_front', 'hero_side'],
            requires_real_defect=False,
        ),
        ScheduledQuerySpec(
            slot_id='sched_wm3_polish',
            purpose='WM3',
            stage='S10',
            task='scene_global',
            requested_modality=modality,
            requested_views=v,
            requires_real_defect=True,
        ),
    ]
    if include_joint_video:
        slots.extend(
            [
                ScheduledQuerySpec(
                    slot_id='sched_wm1_global_video',
                    purpose='WM1',
                    stage='S4',
                    task='scene_global',
                    requested_modality='video',
                    requested_views=v,
                    requires_real_defect=False,
                ),
                ScheduledQuerySpec(
                    slot_id='sched_wm2_hero_video',
                    purpose='WM2',
                    stage='S5',
                    task='hero_primary',
                    requested_modality='video',
                    requested_views=['hero_front', 'hero_side'],
                    requires_real_defect=False,
                ),
            ]
        )
    return slots


class SharedS3Baseline(Strict):
    """Read-only frozen neutral S3 coarse whitebox + base lighting + StyleBible V0 shared across Q0-Q3."""

    schema_version: int = 2
    case_id: str | None = None
    prompt: str = Field(min_length=1)
    s3_baseline_hash: str = Field(min_length=1)
    ir_sha256: str = Field(min_length=1)
    plan_sha256: str = Field(min_length=1)
    style_sha256: str = Field(min_length=1)
    workspace_dir: str = Field(min_length=1)
    workspace_hash: str = Field(min_length=1)
    lookdev_hash: str = Field(min_length=1)
    zero_wm_verified: bool = False
    file_hashes: dict[str, str] = Field(default_factory=dict)


def export_shared_s3_baseline(
    *,
    dest_dir: Path,
    prompt: str,
    ir_dict: dict,
    plan_dict: dict,
    style_dict: dict,
    source_ws: Path,
    workspace_hash: str,
    lookdev_hash: str,
    case_id: str | None = None,
    zero_wm_verified: bool = True,
) -> SharedS3Baseline:
    """Freeze a neutral S3 coarse whitebox directory and emit a hash-verified SharedS3Baseline manifest."""
    dest = Path(dest_dir).resolve()
    ws_dest = dest / 's3-workspace'
    if ws_dest.exists():
        shutil.rmtree(ws_dest)
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source_ws, ws_dest)

    write(dest / 'ir.json', ir_dict)
    write(dest / 'plan.json', plan_dict)
    write(dest / 'style.json', style_dict)

    file_hashes = {
        str(p.relative_to(ws_dest)): filehash(p)
        for p in sorted(ws_dest.rglob('*'))
        if p.is_file()
    }
    ir_sha = digest(canonical(ir_dict))
    plan_sha = digest(canonical(plan_dict))
    style_sha = digest(canonical(style_dict))
    baseline_hash = digest(
        canonical(
            {
                'case_id': case_id,
                'prompt': prompt,
                'ir_sha256': ir_sha,
                'plan_sha256': plan_sha,
                'style_sha256': style_sha,
                'workspace_hash': workspace_hash,
                'lookdev_hash': lookdev_hash,
                'file_hashes': file_hashes,
            }
        )
    )
    baseline = SharedS3Baseline(
        case_id=case_id,
        prompt=prompt,
        s3_baseline_hash=baseline_hash,
        ir_sha256=ir_sha,
        plan_sha256=plan_sha,
        style_sha256=style_sha,
        workspace_dir=str(ws_dest),
        workspace_hash=workspace_hash,
        lookdev_hash=lookdev_hash,
        zero_wm_verified=bool(zero_wm_verified),
        file_hashes=file_hashes,
    )
    write(dest / 's3-baseline.json', baseline.model_dump())
    return baseline


def load_and_verify_shared_s3_baseline(baseline_dir: Path) -> tuple[SharedS3Baseline, dict, dict, dict]:
    """Load a SharedS3Baseline directory and verify every stored file hash, style.json hash & baseline digest."""
    base_dir = Path(baseline_dir).resolve()
    manifest_path = base_dir / 's3-baseline.json'
    if not manifest_path.is_file():
        raise Failure('missing_s3_baseline', str(manifest_path))
    raw_manifest = read(manifest_path)
    if 'style_sha256' not in raw_manifest:
        raise Failure('corrupt_s3_baseline', 'legacy S3 baseline missing style_sha256')
    baseline = SharedS3Baseline.model_validate(raw_manifest)
    if not baseline.zero_wm_verified:
        raise Failure('invalid_s3_baseline', 'shared S3 baseline must be neutral (zero WM calls)')

    ir_dict = read(base_dir / 'ir.json')
    plan_dict = read(base_dir / 'plan.json')
    style_dict = read(base_dir / 'style.json')
    ws_dir = Path(baseline.workspace_dir)
    if not ws_dir.is_dir():
        raise Failure('missing_s3_baseline', str(ws_dir))

    actual_files = {
        str(p.relative_to(ws_dir)): filehash(p)
        for p in sorted(ws_dir.rglob('*'))
        if p.is_file()
    }
    if actual_files != baseline.file_hashes:
        raise Failure('corrupt_s3_baseline', 'S3 baseline workspace files changed')

    actual_style_sha = digest(canonical(style_dict))
    if actual_style_sha != baseline.style_sha256:
        raise Failure('corrupt_s3_baseline', 'S3 baseline style.json changed')

    expected = digest(
        canonical(
            {
                'case_id': baseline.case_id,
                'prompt': baseline.prompt,
                'ir_sha256': digest(canonical(ir_dict)),
                'plan_sha256': digest(canonical(plan_dict)),
                'style_sha256': actual_style_sha,
                'workspace_hash': baseline.workspace_hash,
                'lookdev_hash': baseline.lookdev_hash,
                'file_hashes': actual_files,
            }
        )
    )
    if expected != baseline.s3_baseline_hash:
        raise Failure('corrupt_s3_baseline', 'S3 baseline hash mismatch')
    return baseline, ir_dict, plan_dict, style_dict


def policy_for_arm(
    arm: str,
    *,
    limits: PairedQLimits | None = None,
    allow_video: bool = False,
    image_backend: str | None = 'qwen_image_edit',
    video_backend: str | None = 'solar_single_gpu',
) -> ExperimentPolicy:
    """Build the canonical ExperimentPolicy for Q0-Q3, E0-E3, or legacy C-G arms."""
    lim = limits or PairedQLimits()
    shared = dict(
        max_inspection_rounds=lim.max_inspection_rounds,
        max_repair_rounds=lim.max_repair_rounds,
        max_candidate_commits=lim.max_candidate_commits,
    )
    if arm in ('Q0', 'C'):
        return make_q0_policy(**shared)
    if arm == 'E0':
        return ExperimentPolicy(
            group='E0',
            query_policy='off',
            wm0=False,
            wm1=False,
            wm2=False,
            wm3=False,
            allow_image=False,
            allow_video=False,
            image_backend=None,
            video_backend=None,
            **shared,
        )
    if arm == 'Q1':
        return ExperimentPolicy(
            group='Q1',
            query_policy='scheduled',
            wm0=False,
            wm1=True,
            wm2=True,
            wm3=True,
            allow_image=True,
            allow_video=allow_video,
            image_backend=image_backend,
            video_backend=video_backend if allow_video else None,
            **shared,
        )
    if arm == 'Q2':
        return ExperimentPolicy(
            group='Q2',
            query_policy='active',
            wm0=False,
            wm1=True,
            wm2=True,
            wm3=True,
            allow_image=True,
            allow_video=allow_video,
            image_backend=image_backend,
            video_backend=video_backend if allow_video else None,
            **shared,
        )
    if arm in ('Q3', 'G'):
        return ExperimentPolicy(
            group='Q3',
            query_policy='hybrid',
            wm0=False,
            wm1=True,
            wm2=True,
            wm3=True,
            allow_image=True,
            allow_video=allow_video,
            image_backend=image_backend,
            video_backend=video_backend if allow_video else None,
            **shared,
        )
    if arm == 'E1':
        return ExperimentPolicy(
            group='E1',
            query_policy='hybrid',
            wm0=False,
            wm1=True,
            wm2=True,
            wm3=True,
            allow_image=True,
            allow_video=False,
            image_backend=image_backend,
            video_backend=None,
            **shared,
        )
    if arm == 'E2':
        return ExperimentPolicy(
            group='E2',
            query_policy='hybrid',
            wm0=False,
            wm1=True,
            wm2=True,
            wm3=True,
            allow_image=False,
            allow_video=True,
            image_backend=None,
            video_backend=video_backend,
            **shared,
        )
    if arm == 'E3':
        return ExperimentPolicy(
            group='E3',
            query_policy='hybrid',
            wm0=False,
            wm1=True,
            wm2=True,
            wm3=True,
            allow_image=True,
            allow_video=True,
            image_backend=image_backend,
            video_backend=video_backend,
            **shared,
        )
    # Legacy D/E/F
    return ExperimentPolicy(
        group='Q3',
        query_policy='hybrid',
        wm0=False,
        wm1=True,
        wm2=arm in ('E', 'F'),
        wm3=arm == 'F',
        allow_image=True,
        allow_video=False,
        image_backend=image_backend,
        video_backend=None,
        **shared,
    )


def audit_holdout_isolation(run_dir: Path) -> dict[str, Any]:
    """Inspect authoring packets, calls, inspection records, and reference receipts to verify zero holdout leakage."""
    rpath = Path(run_dir).resolve()
    forbidden_tokens = ('independent/verdict', 'holdout', '/atlas/')
    leaks: list[str] = []
    scanned = 0
    for pattern in (
        'optimization/**/hero-packet.json',
        'optimization/**/region-packet.json',
        'v531/reference-receipts/*.json',
        'v531/visual-consumption.jsonl',
        'inspection/*.json',
        'calls/**/*.json',
    ):
        for fp in sorted(rpath.glob(pattern)):
            if not fp.is_file():
                continue
            rel = str(fp.relative_to(rpath))
            if 'v5_final' in rel or 'independent' in rel or rel == 'inspection/final.json':
                continue
            scanned += 1
            text = fp.read_text(encoding='utf-8', errors='replace').lower()
            for tok in forbidden_tokens:
                if tok in text:
                    leaks.append(f'{rel}:{tok}')
    # Fail closed: if ZERO real authoring/inspection/receipt artifacts exist on disk, holdout audit is NOT verified!
    return {
        'audit_verified': scanned > 0,
        'files_scanned': scanned,
        'holdout_leaked': bool(leaks),
        'leaks': leaks,
    }


def _recompute_receipts_telemetry(run_dir: Path) -> tuple[dict[str, int], int, list[dict[str, Any]]]:
    """Recompute router telemetry directly from persisted immutable receipt JSON files on disk."""
    rdir = Path(run_dir).resolve() / 'v531/reference-receipts'
    if not rdir.is_dir():
        return (
            {
                'total_requests': 0,
                'scheduled_requests': 0,
                'active_requests': 0,
                'reused_requests': 0,
                'backend_calls': 0,
                'backend_succeeded': 0,
                'backend_retries': 0,
            },
            0,
            [],
        )
    recs: list[dict[str, Any]] = []
    for fp in sorted(rdir.glob('*.json')):
        if fp.is_file():
            try:
                recs.append(ReferenceReceipt.model_validate(read(fp)).model_dump())
            except (OSError, TypeError, ValueError):
                recs.append({'invalid': fp.name})
    return (
        {
            'total_requests': len(recs),
            'scheduled_requests': sum(1 for r in recs if r.get('trigger_kind') == 'scheduled'),
            'active_requests': sum(1 for r in recs if r.get('trigger_kind') == 'active'),
            'reused_requests': sum(1 for r in recs if r.get('outcome') == 'reused'),
            'backend_calls': sum(1 for r in recs if r.get('backend_called')),
            'backend_succeeded': sum(1 for r in recs if r.get('backend_succeeded')),
            'backend_retries': sum(int(r.get('backend_retries', 0)) for r in recs),
        },
        len(recs),
        recs,
    )


class PairedQAuditReport(Strict):
    """Cross-arm fairness & isolation audit for a paired Q0-Q3 replicate."""

    valid_for_formal_comparison: bool
    arms_present: list[str]
    shared_s3_hash: str | None = None
    shared_limits_hash: str | None = None
    q1_q3_manifest_match: bool = False
    hidden_views_isolated: bool = False
    per_arm: dict[str, dict[str, Any]] = Field(default_factory=dict)
    violations: list[str] = Field(default_factory=list)


def audit_paired_q_runs(
    arm_run_dirs: dict[str, Path],
    *,
    required_arms: tuple[str, ...] = ('Q0', 'Q1', 'Q2', 'Q3'),
    allow_offline_mock: bool = False,
    require_aligned: bool = True,
) -> PairedQAuditReport:
    """Fail-closed audit of Q0-Q3 paired runs: recomputes state, deliverables, scores, receipts & holdout isolation from disk."""
    from .evidence import verify_final_evidence
    from .protocol_align import verify_protocol_alignment

    coworld_root = Path(__file__).resolve().parents[3]
    violations: list[str] = []
    per_arm: dict[str, dict[str, Any]] = {}
    s3_hashes: set[str] = set()
    limit_hashes: set[str] = set()
    manifest_hashes: dict[str, str] = {}
    scheduled_counts: dict[str, int] = {}
    resolved_dirs: dict[Path, list[str]] = {}
    case_identities = set()
    state_fingerprints: dict[str, list[str]] = {}
    hidden_ok = True

    if not arm_run_dirs:
        violations.append('empty_arm_run_dirs')
    missing_arms = sorted(set(required_arms) - set(arm_run_dirs.keys()))
    if missing_arms:
        violations.append(f'missing_required_arms:{missing_arms}')

    for arm, rdir in sorted(arm_run_dirs.items()):
        rpath = Path(rdir).resolve()
        resolved_dirs.setdefault(rpath, []).append(arm)
        report_file = rpath / 'experiment-report.json'
        if not report_file.is_file():
            violations.append(f'missing_experiment_report:{arm}')
            hidden_ok = False
            continue
        rep = read(report_file)
        actual_arm = rep.get('ablation_arm')
        if actual_arm != arm:
            violations.append(f'arm_identity_mismatch:{arm}!={actual_arm}')
        if rep.get('tier_bucket') == 'tier2_extension':
            violations.append(f'tier2_extension_mixed_into_main_table:{arm}')

        guidance_label = rep.get('guidance')
        if guidance_label == 'offline_mock' and not allow_offline_mock:
            violations.append(f'offline_mock_forbidden_in_formal_comparison:{arm}')

        proto_status = rep.get('protocol_alignment_status')
        if require_aligned and proto_status != 'aligned':
            violations.append(f'protocol_not_aligned:{arm}:{proto_status}')

        # Ground-truth artifact checks (never approve report-only or cloned directories!).
        cfg_path = rpath / 'v5-config.json'
        v5_cfg: dict[str, Any] = {}
        if not cfg_path.is_file():
            violations.append(f'missing_v5_config:{arm}')
        else:
            v5_cfg = read(cfg_path)
            if v5_cfg.get('arm') != arm:
                violations.append(f'config_arm_mismatch:{arm}!={v5_cfg.get("arm")}')

        state_path = rpath / 'v5-state.json'
        if not state_path.is_file():
            violations.append(f'missing_v5_state:{arm}')
            state_data = {}
        else:
            state_data = read(state_path)
            if state_data.get('status') != 'scored' or state_data.get('current_stage') != 'done':
                violations.append(f'run_not_completed_scored:{arm}:{state_data.get("status")}')
            if state_data.get('ablation_arm') != arm:
                violations.append(f'state_arm_mismatch:{arm}!={state_data.get("ablation_arm")}')
            fp_val = state_data.get('fingerprint')
            if isinstance(fp_val, str) and fp_val:
                state_fingerprints.setdefault(fp_val, []).append(arm)

        blend_path = rpath / 'deliverable/scene.blend'
        deliv_manifest_path = rpath / 'deliverable/manifest.json'
        actual_blend_sha: str | None = None
        if not (blend_path.is_file() and blend_path.stat().st_size > 0 and deliv_manifest_path.is_file()):
            violations.append(f'missing_deliverable_blend:{arm}')
        else:
            deliv_manifest = read(deliv_manifest_path)
            actual_blend_sha = filehash(blend_path)
            if (deliv_manifest.get('hashes') or {}).get('scene.blend') != actual_blend_sha:
                violations.append(f'deliverable_blend_hash_mismatch:{arm}')

        case_path = rpath / 'case.json'
        case_data = read(case_path) if case_path.is_file() else {}
        if require_aligned:
            identity = (case_data.get('case_id'), case_data.get('content_sha256'))
            case_identities.add(identity)
            if not all(identity) or v5_cfg.get('case') != case_data:
                violations.append(f'config_case_mismatch:{arm}')
            if not state_data.get('fingerprint'):
                violations.append(f'missing_state_fingerprint:{arm}')
            manifest = read(deliv_manifest_path) if deliv_manifest_path.is_file() else {}
            if state_data.get('deliverable') != manifest or rep.get('deliverable') != manifest:
                violations.append(f'deliverable_state_mismatch:{arm}')
        verdict_path = rpath / 'independent/verdict.json'
        if not verdict_path.is_file():
            violations.append(f'missing_independent_verdict:{arm}')
            verdict_data = {}
        else:
            verdict_data = read(verdict_path)
            if require_aligned:
                if verdict_data != state_data.get('independent_score') or verdict_data != rep.get('independent_score'):
                    violations.append(f'verdict_state_mismatch:{arm}')
                brief = {key: case_data.get(key, default) for key, default in (
                    ('prompt', ''), ('must_have', []), ('dimensions_m', {}), ('constraints', {})
                )}
                view_ids, temporal_ok, isolated = verify_final_evidence(
                    rpath, state_data.get('checkpoints') or {}, brief, verdict_data
                )
                align = verify_protocol_alignment(
                    coworld_root=coworld_root,
                    case_id=case_data.get('case_id') if isinstance(case_data, dict) else None,
                    case_entry=case_data if isinstance(case_data, dict) else None,
                    deliverable_dir=rpath / 'deliverable',
                    run_dir=rpath,
                    score_record=verdict_data,
                    verified_view_ids=view_ids,
                    has_camera_evidence=bool(view_ids),
                    has_temporal_evidence=temporal_ok,
                    independent_judge_isolated=isolated,
                )
                if align.status != 'aligned':
                    violations.append(f'protocol_alignment_failed:{arm}:{align.gaps}')

        # Recompute router telemetry directly from persisted receipt files on disk!
        disk_wm, receipt_file_count, receipt_rows = _recompute_receipts_telemetry(rpath)
        rep_wm = rep.get('reference_router') or {}
        for k in disk_wm:
            if int(rep_wm.get(k, 0)) != int(disk_wm[k]):
                violations.append(f'router_receipt_mismatch:{arm}:{k}:{rep_wm.get(k, 0)}!={disk_wm[k]}')
        if not allow_offline_mock and any(v5_cfg.get(k) for k in ('qwen_mock', 'video_mock', 'flux_mock')):
            violations.append(f'offline_mock_config:{arm}')
        for rrow in receipt_rows:
            if 'invalid' in rrow:
                violations.append(f'invalid_receipt:{arm}:{rrow["invalid"]}')
                continue
            if not allow_offline_mock and 'mock' in (rrow.get('backend_name') or '').lower():
                violations.append(f'offline_mock_receipt:{arm}')
            if require_aligned and rrow['backend_succeeded']:
                hashes = rrow['artifact_hashes']
                if (not rrow['backend_called'] or not hashes or not rrow['backend_name']
                        or any(not Path(path).resolve().is_relative_to(rpath) or not Path(path).is_file()
                               or filehash(path) != sha for path, sha in hashes.items())):
                    violations.append(f'unverified_reference_artifacts:{arm}:{rrow["request_id"]}')
            if rrow.get('group') != arm:
                violations.append(f'receipt_group_mismatch:{arm}:{rrow.get("group")}')
        if arm in ('Q1', 'Q3') and not any(
            row.get('trigger_kind') == 'scheduled' and row.get('allowed')
            and row.get('backend_called') and row.get('backend_succeeded')
            and row.get('outcome') in ('adopted', 'partially_adopted', 'rejected')
            for row in receipt_rows
        ):
            violations.append(f'no_completed_scheduled_query:{arm}')
        wm = disk_wm

        pq = rep.get('paired_q') or {}
        usage = (rep.get('metrics') or {}).get('tokens_overall') or {}
        outcomes = state_data.get('refinement_outcomes') or []
        rollbacks = sum(1 for o in outcomes if o.get('reverted'))
        checkpoints = state_data.get('checkpoints') or {}

        s3_h = pq.get('s3_baseline_hash')
        lim_h = pq.get('limits_hash')
        man_h = pq.get('scheduled_manifest_hash')
        if s3_h:
            s3_hashes.add(s3_h)
        else:
            violations.append(f'missing_s3_baseline_hash:{arm}')

        # Verify actual on-disk shared S3 baseline integrity & hash match.
        bdir_str = v5_cfg.get('shared_s3_baseline') if isinstance(v5_cfg, dict) else None
        bdir = Path(bdir_str) if bdir_str else (rpath / 's3-baseline')
        if not (bdir / 's3-baseline.json').is_file():
            violations.append(f'missing_or_invalid_s3_baseline:{arm}')
        else:
            try:
                loaded_s3, _, _, _ = load_and_verify_shared_s3_baseline(bdir)
                if require_aligned and (loaded_s3.case_id != case_data.get('case_id')
                                        or loaded_s3.prompt != case_data.get('prompt')):
                    violations.append(f's3_case_mismatch:{arm}')
                if s3_h and loaded_s3.s3_baseline_hash != s3_h:
                    violations.append(f's3_baseline_hash_tampered:{arm}')
            except Failure as exc:
                violations.append(f'missing_or_invalid_s3_baseline:{arm}:{exc.code}')

        # Recompute limits_hash & scheduled_manifest_hash from actual v5-config.json on disk.
        if v5_cfg:
            try:
                if v5_cfg.get('paired_q_limits'):
                    cfg_lim = PairedQLimits.model_validate(v5_cfg['paired_q_limits'])
                else:
                    cfg_lim = PairedQLimits(
                        **(dict(profile_name='p8', max_inspection_rounds=3) if v5_cfg.get('p8') else {}),
                        max_adaptive_rounds=12 if v5_cfg.get('p8') else int(v5_cfg.get('max_adaptive_rounds', 12)),
                        max_capture_attempts=int(v5_cfg.get('max_capture_attempts', 2)),
                        max_failed_repairs=int(v5_cfg.get('max_failed_repairs', 2)),
                        scheduled_manifest=default_scheduled_manifest(
                            modality='video' if v5_cfg.get('arm') == 'E2' else 'image',
                            include_joint_video=(v5_cfg.get('arm') == 'E3'),
                        ),
                    )
                if require_aligned and any(pq.get(k) != getattr(cfg_lim, k) for k in (
                    'max_inspection_rounds', 'max_repair_rounds', 'max_candidate_commits'
                )):
                    violations.append(f'reported_limits_mismatch:{arm}')
                if lim_h and cfg_lim.limits_hash() != lim_h:
                    violations.append(f'paired_q_limits_config_mismatch:{arm}')
                if man_h and cfg_lim.scheduled_manifest_hash() != man_h:
                    violations.append(f'scheduled_manifest_config_mismatch:{arm}')
            except Exception as exc:
                violations.append(f'invalid_v5_config_limits:{arm}:{exc}')

        if lim_h:
            limit_hashes.add(lim_h)
        else:
            violations.append(f'missing_paired_q_limits_hash:{arm}')
        if man_h:
            manifest_hashes[arm] = man_h
        scheduled_counts[arm] = int(wm['scheduled_requests'])

        # Check arm-specific isolation & presence invariants using ground-truth disk receipts.
        if arm == 'Q0':
            if wm['backend_calls'] > 0 or wm['total_requests'] > 0 or receipt_file_count > 0:
                violations.append('q0_has_generative_wm_activity')
            if (rep.get('metrics') or {}).get('qwen_admission_rate') is not None:
                violations.append('q0_has_qwen_admission_activity')
        if arm == 'Q1':
            if wm['active_requests'] > 0:
                violations.append('q1_has_unauthorized_active_requests')
            if wm['scheduled_requests'] < 1 or receipt_file_count < 1:
                violations.append('q1_missing_scheduled_receipts')
        if arm == 'Q2':
            if wm['scheduled_requests'] > 0:
                violations.append('q2_has_unauthorized_scheduled_requests')
            if guidance_label not in ('disabled', 'not_triggered') and receipt_file_count < 1:
                violations.append('q2_missing_active_receipts')
        if arm == 'Q3':
            if wm['scheduled_requests'] < 1 or receipt_file_count < 1:
                violations.append('q3_missing_scheduled_receipts')

        # Recompute inspection, repair, and commit counts from v5-state.json (falling back to report only if larger!).
        used_insp = max(
            sum(1 for k in checkpoints if k.startswith('inspect-')),
            int(pq.get('inspection_rounds_used', 0)),
        )
        max_insp = pq.get('max_inspection_rounds')
        if max_insp is None:
            violations.append(f'missing_max_inspection_rounds:{arm}')
        elif used_insp > max_insp:
            violations.append(f'inspection_limit_exceeded:{arm}:{used_insp}>{max_insp}')
        used_repairs = max(len(outcomes), int(pq.get('repair_rounds_used', 0)))
        max_repairs = pq.get('max_repair_rounds')
        if max_repairs is None:
            violations.append(f'missing_max_repair_rounds:{arm}')
        elif used_repairs > max_repairs:
            violations.append(f'repair_limit_exceeded:{arm}:{used_repairs}>{max_repairs}')
        used_commits = max(
            sum(1 for o in outcomes if o.get('accepted')),
            int(pq.get('candidate_commits_used', 0)),
        )
        max_commits = pq.get('max_candidate_commits')
        if max_commits is None:
            violations.append(f'missing_max_candidate_commits:{arm}')
        elif used_commits > max_commits:
            violations.append(f'commit_limit_exceeded:{arm}:{used_commits}>{max_commits}')

        # Real holdout isolation audit (fail closed if zero artifacts scanned or leaked).
        holdout_audit = audit_holdout_isolation(rpath)
        if not pq.get('holdout_audit_verified', False) or not holdout_audit['audit_verified']:
            hidden_ok = False
            violations.append(f'holdout_audit_missing:{arm}')
        if pq.get('holdout_leaked', False) or holdout_audit['holdout_leaked']:
            hidden_ok = False
            violations.append(f'holdout_view_leaked:{arm}')

        per_arm[arm] = {
            'ablation_arm': actual_arm,
            'guidance': guidance_label,
            'protocol_alignment_status': proto_status,
            's3_baseline_hash': s3_h,
            'limits_hash': lim_h,
            'scheduled_manifest_hash': man_h,
            'wm_scheduled': wm['scheduled_requests'],
            'wm_active': wm['active_requests'],
            'wm_reused': wm['reused_requests'],
            'wm_backend_calls': wm['backend_calls'],
            'wm_backend_succeeded': wm['backend_succeeded'],
            'wm_backend_retries': wm['backend_retries'],
            'rollbacks': rollbacks,
            'total_tokens': usage.get('total_tokens', 'unknown'),
            'unknown_usage_calls': usage.get('unknown_usage_calls', 0),
            'usage_complete': usage.get('usage_complete', False),
        }

    for dup_path, dup_arms in sorted(resolved_dirs.items()):
        if len(dup_arms) > 1:
            violations.append(f'duplicate_run_dir_for_arms:{sorted(dup_arms)}')
    for fp_val, fp_arms in sorted(state_fingerprints.items()):
        if len(fp_arms) > 1:
            violations.append(f'duplicate_state_fingerprint:{sorted(fp_arms)}')

    if len(case_identities) > 1:
        violations.append('paired_case_mismatch')
    if len(s3_hashes) != 1:
        violations.append(f's3_baseline_hash_mismatch:{sorted(s3_hashes)}')
    if len(limit_hashes) != 1:
        violations.append(f'paired_q_limits_hash_mismatch:{sorted(limit_hashes)}')

    q1_q3_match = False
    if 'Q1' in manifest_hashes and 'Q3' in manifest_hashes:
        q1_q3_match = (
            manifest_hashes['Q1'] == manifest_hashes['Q3']
            and scheduled_counts.get('Q1') == scheduled_counts.get('Q3')
        )
        if manifest_hashes['Q1'] != manifest_hashes['Q3']:
            violations.append('q1_q3_scheduled_manifest_mismatch')
        if scheduled_counts.get('Q1') != scheduled_counts.get('Q3'):
            violations.append(
                f'q1_q3_scheduled_execution_mismatch:Q1={scheduled_counts.get("Q1")},Q3={scheduled_counts.get("Q3")}'
            )
    elif 'Q1' in required_arms or 'Q3' in required_arms:
        violations.append('missing_q1_or_q3_manifest')

    if not arm_run_dirs:
        hidden_ok = False

    return PairedQAuditReport(
        valid_for_formal_comparison=not violations,
        arms_present=sorted(arm_run_dirs.keys()),
        shared_s3_hash=next(iter(s3_hashes)) if len(s3_hashes) == 1 else None,
        shared_limits_hash=next(iter(limit_hashes)) if len(limit_hashes) == 1 else None,
        q1_q3_manifest_match=q1_q3_match,
        hidden_views_isolated=hidden_ok,
        per_arm=per_arm,
        violations=violations,
    )
