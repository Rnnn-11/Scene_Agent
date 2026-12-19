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


def default_scheduled_manifest(views: list[str] | None = None) -> list[ScheduledQuerySpec]:
    """Frozen default scheduled query manifest shared identically by Q1 and Q3."""
    v = list(views or ['overview_main'])
    return [
        ScheduledQuerySpec(
            slot_id='sched_wm1_global',
            purpose='WM1',
            stage='S4',
            task='scene_global',
            requested_modality='image',
            requested_views=v,
            requires_real_defect=False,
        ),
        ScheduledQuerySpec(
            slot_id='sched_wm2_hero',
            purpose='WM2',
            stage='S5',
            task='hero_primary',
            requested_modality='image',
            requested_views=['hero_front', 'hero_side'],
            requires_real_defect=False,
        ),
        ScheduledQuerySpec(
            slot_id='sched_wm3_polish',
            purpose='WM3',
            stage='S10',
            task='scene_global',
            requested_modality='image',
            requested_views=v,
            requires_real_defect=True,
        ),
    ]


class SharedS3Baseline(Strict):
    """Read-only frozen neutral S3 coarse whitebox + base lighting shared across Q0-Q3."""

    schema_version: int = 1
    case_id: str | None = None
    prompt: str = Field(min_length=1)
    s3_baseline_hash: str = Field(min_length=1)
    ir_sha256: str = Field(min_length=1)
    plan_sha256: str = Field(min_length=1)
    workspace_dir: str = Field(min_length=1)
    workspace_hash: str = Field(min_length=1)
    lookdev_hash: str = Field(min_length=1)
    zero_wm_verified: bool = True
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
    baseline_hash = digest(
        canonical(
            {
                'case_id': case_id,
                'prompt': prompt,
                'ir_sha256': ir_sha,
                'plan_sha256': plan_sha,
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
        workspace_dir=str(ws_dest),
        workspace_hash=workspace_hash,
        lookdev_hash=lookdev_hash,
        zero_wm_verified=True,
        file_hashes=file_hashes,
    )
    write(dest / 's3-baseline.json', baseline.model_dump())
    return baseline


def load_and_verify_shared_s3_baseline(baseline_dir: Path) -> tuple[SharedS3Baseline, dict, dict, dict]:
    """Load a SharedS3Baseline directory and verify every stored file hash & baseline digest."""
    base_dir = Path(baseline_dir).resolve()
    manifest_path = base_dir / 's3-baseline.json'
    if not manifest_path.is_file():
        raise Failure('missing_s3_baseline', str(manifest_path))
    baseline = SharedS3Baseline.model_validate(read(manifest_path))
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

    expected = digest(
        canonical(
            {
                'case_id': baseline.case_id,
                'prompt': baseline.prompt,
                'ir_sha256': digest(canonical(ir_dict)),
                'plan_sha256': digest(canonical(plan_dict)),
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


class PairedQAuditReport(Strict):
    """Cross-arm fairness & isolation audit for a paired Q0-Q3 replicate."""

    valid_for_formal_comparison: bool
    arms_present: list[str]
    shared_s3_hash: str | None = None
    shared_limits_hash: str | None = None
    q1_q3_manifest_match: bool = False
    hidden_views_isolated: bool = True
    per_arm: dict[str, dict[str, Any]] = Field(default_factory=dict)
    violations: list[str] = Field(default_factory=list)


def audit_paired_q_runs(arm_run_dirs: dict[str, Path]) -> PairedQAuditReport:
    """Verify Q0-Q3 paired run fairness: shared S3 hash, identical paired_q limits, Q1/Q3 manifest, Q0/Q2 isolation."""
    violations: list[str] = []
    per_arm: dict[str, dict[str, Any]] = {}
    s3_hashes: set[str] = set()
    limit_hashes: set[str] = set()
    manifest_hashes: dict[str, str] = {}
    hidden_ok = True

    for arm, rdir in sorted(arm_run_dirs.items()):
        rpath = Path(rdir).resolve()
        report_file = rpath / 'experiment-report.json'
        if not report_file.is_file():
            violations.append(f'missing_experiment_report:{arm}')
            continue
        rep = read(report_file)
        if rep.get('tier_bucket') == 'tier2_extension':
            violations.append(f'tier2_extension_mixed_into_main_table:{arm}')
        pq = rep.get('paired_q') or {}
        wm = rep.get('reference_router') or {}
        usage = (rep.get('metrics') or {}).get('tokens_overall') or {}
        rollbacks = sum(1 for o in (read(rpath / 'v5-state.json').get('refinement_outcomes') or []) if o.get('reverted'))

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

        # Check arm-specific isolation invariants
        if arm == 'Q0' and (wm.get('backend_calls', 0) > 0 or wm.get('total_requests', 0) > 0):
            violations.append('q0_has_generative_wm_activity')
        if arm == 'Q1' and wm.get('active_requests', 0) > 0:
            violations.append('q1_has_unauthorized_active_requests')
        if arm == 'Q2' and wm.get('scheduled_requests', 0) > 0:
            violations.append('q2_has_unauthorized_scheduled_requests')

        # Check paired_q shared limits were never exceeded
        used_repairs = pq.get('repair_rounds_used', 0)
        max_repairs = pq.get('max_repair_rounds')
        if max_repairs is not None and used_repairs > max_repairs:
            violations.append(f'repair_limit_exceeded:{arm}:{used_repairs}>{max_repairs}')
        used_commits = pq.get('candidate_commits_used', 0)
        max_commits = pq.get('max_candidate_commits')
        if max_commits is not None and used_commits > max_commits:
            violations.append(f'commit_limit_exceeded:{arm}:{used_commits}>{max_commits}')

        # Hidden holdout view isolation: authoring calls must never contain holdout/independent paths.
        if pq.get('holdout_leaked', False):
            hidden_ok = False
            violations.append(f'holdout_view_leaked:{arm}')

        per_arm[arm] = {
            's3_baseline_hash': s3_h,
            'limits_hash': lim_h,
            'scheduled_manifest_hash': man_h,
            'wm_scheduled': wm.get('scheduled_requests', 0),
            'wm_active': wm.get('active_requests', 0),
            'wm_reused': wm.get('reused_requests', 0),
            'wm_backend_calls': wm.get('backend_calls', 0),
            'wm_backend_succeeded': wm.get('backend_succeeded', 0),
            'wm_backend_retries': wm.get('backend_retries', 0),
            'rollbacks': rollbacks,
            'total_tokens': usage.get('total_tokens', 'unknown'),
            'unknown_usage_calls': usage.get('unknown_usage_calls', 0),
            'usage_complete': usage.get('usage_complete', False),
        }

    if len(s3_hashes) > 1:
        violations.append(f's3_baseline_hash_mismatch:{sorted(s3_hashes)}')
    if len(limit_hashes) > 1:
        violations.append(f'paired_q_limits_hash_mismatch:{sorted(limit_hashes)}')

    q1_q3_match = True
    if 'Q1' in manifest_hashes and 'Q3' in manifest_hashes:
        q1_q3_match = manifest_hashes['Q1'] == manifest_hashes['Q3']
        if not q1_q3_match:
            violations.append('q1_q3_scheduled_manifest_mismatch')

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
