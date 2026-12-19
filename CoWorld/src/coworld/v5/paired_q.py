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
from ..guidance.reference_router import ScheduledQuerySpec
from ..workspace import Failure, canonical, digest, filehash, read, write
from .role_runner import ExperimentPolicy, make_q0_policy


class PairedQLimits(Strict):
    """Frozen concrete limits shared identically across Q0, Q1, Q2, and Q3."""

    profile_name: str = 'paired_q'
    max_inspection_rounds: int = Field(default=6, ge=1, le=64)
    max_repair_rounds: int = Field(default=6, ge=1, le=64)
    max_candidate_commits: int = Field(default=12, ge=1, le=128)
    max_adaptive_rounds: int = Field(default=6, ge=1, le=64)
    max_capture_attempts: int = Field(default=2, ge=1, le=10)
    max_failed_repairs: int = Field(default=2, ge=1, le=10)
    scheduled_manifest: list[ScheduledQuerySpec] = Field(default_factory=list)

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


def _recompute_receipts_telemetry(run_dir: Path) -> tuple[dict[str, int], int]:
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
        )
    recs = []
    for fp in sorted(rdir.glob('*.json')):
        if fp.is_file():
            try:
                recs.append(read(fp))
            except Exception:
                continue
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
    from .protocol_align import score_with_native_scene_v2, verify_scene_v2_scores

    coworld_root = Path(__file__).resolve().parents[3]
    violations: list[str] = []
    per_arm: dict[str, dict[str, Any]] = {}
    s3_hashes: set[str] = set()
    limit_hashes: set[str] = set()
    manifest_hashes: dict[str, str] = {}
    scheduled_counts: dict[str, int] = {}
    resolved_dirs: dict[Path, list[str]] = {}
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

        # Ground-truth artifact checks (never approve report-only directories!).
        state_path = rpath / 'v5-state.json'
        if not state_path.is_file():
            violations.append(f'missing_v5_state:{arm}')
            state_data = {}
        else:
            state_data = read(state_path)
            if state_data.get('status') != 'scored' or state_data.get('current_stage') != 'done':
                violations.append(f'run_not_completed_scored:{arm}:{state_data.get("status")}')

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

        verdict_path = rpath / 'independent/verdict.json'
        if not verdict_path.is_file():
            violations.append(f'missing_independent_verdict:{arm}')
            verdict_data = {}
        else:
            verdict_data = read(verdict_path)
            if require_aligned:
                scores_dict = verdict_data.get('scores')
                findings = verdict_data.get('findings')
                if not isinstance(scores_dict, dict):
                    violations.append(f'missing_verified_scene_v2_score:{arm}')
                elif not isinstance(findings, list) or not findings:
                    violations.append(f'missing_mandatory_acceptance_findings:{arm}')
                else:
                    ok_s, _, _ = verify_scene_v2_scores(scores_dict)
                    if not ok_s:
                        violations.append(f'invalid_scene_v2_scores:{arm}')
                    else:
                        recomp = score_with_native_scene_v2(
                            coworld_root=coworld_root,
                            scores=scores_dict,
                            defects_present=verdict_data.get('defects_present'),
                            acceptance_results={
                                f'item_{r["index"]}': bool(r.get('passed'))
                                for r in findings
                                if isinstance(r, dict) and 'index' in r
                            },
                        )
                        if (
                            abs(float(verdict_data.get('overall', -1.0)) - recomp.overall) > 1e-4
                            or bool(verdict_data.get('passed')) != bool(recomp.passed)
                        ):
                            violations.append(f'verdict_recompute_mismatch:{arm}')
                        if actual_blend_sha and verdict_data.get('deliverable_blend_sha256') != actual_blend_sha:
                            violations.append(f'verdict_deliverable_unbound:{arm}')

        # Recompute router telemetry directly from persisted receipt files on disk!
        disk_wm, receipt_file_count = _recompute_receipts_telemetry(rpath)
        rep_wm = rep.get('reference_router') or {}
        for k in ('total_requests', 'scheduled_requests', 'active_requests', 'backend_calls'):
            if int(rep_wm.get(k, 0)) != int(disk_wm[k]):
                violations.append(f'router_receipt_mismatch:{arm}:{k}:{rep_wm.get(k, 0)}!={disk_wm[k]}')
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
        if lim_h:
            limit_hashes.add(lim_h)
        else:
            violations.append(f'missing_paired_q_limits_hash:{arm}')
        if man_h:
            manifest_hashes[arm] = man_h
        scheduled_counts[arm] = int(wm['scheduled_requests'])

        # Check arm-specific isolation invariants using ground-truth disk receipts.
        if arm == 'Q0':
            if wm['backend_calls'] > 0 or wm['total_requests'] > 0 or receipt_file_count > 0:
                violations.append('q0_has_generative_wm_activity')
            if (rep.get('metrics') or {}).get('qwen_admission_rate') is not None:
                violations.append('q0_has_qwen_admission_activity')
        if arm == 'Q1' and wm['active_requests'] > 0:
            violations.append('q1_has_unauthorized_active_requests')
        if arm == 'Q2' and wm['scheduled_requests'] > 0:
            violations.append('q2_has_unauthorized_scheduled_requests')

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
