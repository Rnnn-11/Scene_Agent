"""Active request_design_reference router with phase gating, group/modality isolation, and within-run dedup.

Implements CoWorld V5.3.1 Sections 3.1-3.4, 10.1, 11.2, and 11.5:
- Separates WM purpose (WM0-WM3) from execution stage (S1-S10) and enforces strict stage gates:
  * WM0 disabled in main Q0-Q3 table (only explicit extension).
  * WM1 requires coarse whitebox passed (S3 gate).
  * WM2 requires structural proxy passed (S4 gate).
  * WM3 requires real 3D render and a concrete defect / decision-changing question.
- Enforces query_policy (off / scheduled / active / hybrid) & modality rules (E0-E3):
  * Q0/E0: blocks all generative visual requests.
  * Q1: allows ONLY pre-registered scheduled manifest requests.
  * Q2: allows ONLY active task requests (forbids pre-scheduled anchor dumps).
  * Q3: allows both scheduled manifest and active task requests (hybrid).
  * E1: image-only; E2: video-only with first_frame_ref forbidden; E3: image+video.
- Deduplicates identical requests within a single run ONLY (cross-run reuse strictly forbidden).
- Separates exported / requested / sent / accepted / consumption_verified in every receipt.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal

from pydantic import Field, model_validator

from ..contracts import Strict
from ..workspace import Failure, canonical, digest, filehash, read, write

if TYPE_CHECKING:
    from ..v5.role_runner import ExperimentPolicy

WMPurpose = Literal['WM0', 'WM1', 'WM2', 'WM3']
LogicalStage = Literal['S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8', 'S9', 'S10', 'S11']
TriggerKind = Literal['scheduled', 'active']
Modality = Literal['image', 'video']
ReceiptOutcome = Literal[
    'adopted',
    'partially_adopted',
    'rejected',
    'unverified',
    'reused',
    'not_triggered',
    'capability_missing',
    'backend_failed',
    'denied',
]

VAGUE_QUESTIONS = frozenset({
    'make it prettier',
    'make it look better',
    'improve quality',
    'better',
    '再漂亮一些',
    '更好看一点',
    '优化一下',
})


class ScheduledQuerySpec(Strict):
    """One frozen pre-registered query slot shared identically by Q1 and Q3."""

    slot_id: str = Field(min_length=1)
    purpose: Literal['WM1', 'WM2', 'WM3']
    stage: LogicalStage
    task: str = Field(min_length=1)
    requested_modality: Modality = 'image'
    requested_views: list[str] = Field(min_length=1)
    requires_real_defect: bool = False


class ReferenceRequest(Strict):
    """Structured design-reference request matching CoWorld V5.3.1 Section 3.2."""

    request_id: str = Field(min_length=1)
    task: str = Field(min_length=1)
    world_revision: str = Field(min_length=1)
    source_scene: Literal['committed', 'candidate'] = 'committed'
    candidate_revision: str | None = None
    stage: LogicalStage
    purpose: WMPurpose
    trigger_kind: TriggerKind = 'active'
    scheduled_slot_id: str | None = None
    question: str = Field(min_length=1)
    known: list[str] = Field(default_factory=list)
    unknown: list[str] = Field(min_length=1)
    already_checked: list[str] = Field(default_factory=list)
    requested_modality: Modality = 'image'
    requested_views: list[str] = Field(min_length=1)
    preserve: list[str] = Field(default_factory=list)
    decision_if_useful: str = Field(min_length=1)
    fallback: str = Field(min_length=1)
    source_image_ref: str | None = None
    structure_video_ref: str | None = None
    first_frame_ref: str | None = None
    exported_conditions: list[str] = Field(default_factory=list)
    concrete_defect: str | None = None

    @model_validator(mode='after')
    def check_specific_question(self):
        norm = self.question.strip().lower().rstrip('.!?。！？')
        if not norm or norm in VAGUE_QUESTIONS:
            raise ValueError('reference request requires a specific decision-changing question')
        if self.source_scene == 'candidate' and not self.candidate_revision:
            raise ValueError('candidate-scoped request requires candidate_revision')
        return self


class ReferenceReceipt(Strict):
    """Auditable decision & consumption receipt separating exported/requested/sent/accepted/verified."""

    request_id: str
    dedup_key: str
    group: str
    query_policy: str
    trigger_kind: TriggerKind
    purpose: WMPurpose
    stage: LogicalStage
    requested_modality: Modality
    world_revision: str
    outcome: ReceiptOutcome
    allowed: bool
    reused_from_request_id: str | None = None
    backend_name: str | None = None
    backend_called: bool = False
    backend_succeeded: bool = False
    backend_retries: int = 0
    backend_executions: int = 0
    exported: list[str] = Field(default_factory=list)
    requested: list[str] = Field(default_factory=list)
    sent: list[str] = Field(default_factory=list)
    accepted: list[str] = Field(default_factory=list)
    consumption_verified: list[str] = Field(default_factory=list)
    input_hashes: dict[str, str] = Field(default_factory=dict)
    admission_attempts: list[dict] = Field(default_factory=list)
    artifact_paths: list[str] = Field(default_factory=list)
    artifact_hashes: dict[str, str] = Field(default_factory=dict)
    reason: str = ''
    legal_alternative: str = ''
    used_first_frame: bool = False
    external_api_used: bool = False


class PhaseReadiness(Strict):
    """Current pipeline gate status checked before authorizing any WM purpose."""

    current_world_revision: str
    coarse_whitebox_passed: bool = False
    structural_proxy_passed: bool = False
    lookdev_frozen: bool = False
    in_independent_final_judge: bool = False


class ReferenceRouter:
    """Central gatekeeper for all generative visual design reference requests within a single run."""

    def __init__(
        self,
        *,
        run_dir: Path,
        policy: ExperimentPolicy,
        scheduled_manifest: list[ScheduledQuerySpec] | None = None,
        research_mode: bool = True,
        allow_silent_backend_switch: bool = False,
        max_image_requests: int | None = None,
        allow_degraded: bool = False,
        max_video_requests: int | None = None,
    ):
        self.run_dir = Path(run_dir).resolve()
        self.policy = policy
        self.scheduled_slots: dict[str, ScheduledQuerySpec] = {
            s.slot_id: s for s in (scheduled_manifest or [])
        }
        self.research_mode = research_mode
        self.allow_silent_backend_switch = allow_silent_backend_switch
        self.max_image_requests = max_image_requests
        self.allow_degraded = allow_degraded
        self.max_video_requests = max_video_requests
        self.receipts: list[ReferenceReceipt] = []
        self._within_run_cache: dict[str, ReferenceReceipt] = {}
        self._receipt_dir = self.run_dir / 'v531/reference-receipts'
        self._order_path = self.run_dir / 'v531/reference-receipts-order.json'
        self._load_persisted()

    def _load_persisted(self) -> None:
        """Reload persisted immutable receipts & within-run dedup cache across restarts."""
        if not self._receipt_dir.is_dir():
            return
        if self._order_path.is_file():
            order = read(self._order_path)
            files: list[Path] = []
            seen: set[str] = set()
            for entry in order:
                # Support both new immutable filenames ('0001_rq.json') and legacy bare ids ('rq').
                cand = (
                    self._receipt_dir / entry
                    if str(entry).endswith('.json')
                    else self._receipt_dir / f'{entry}.json'
                )
                if cand.is_file() and cand.name not in seen:
                    files.append(cand)
                    seen.add(cand.name)
            files.extend(sorted(p for p in self._receipt_dir.glob('*.json') if p.name not in seen))
        else:
            files = sorted(self._receipt_dir.glob('*.json'))
        self._persisted_files: list[str] = []
        for fp in files:
            try:
                rec = ReferenceReceipt.model_validate(read(fp))
            except Exception:
                continue
            self.receipts.append(rec)
            self._persisted_files.append(fp.name)
            if rec.outcome in ('adopted', 'partially_adopted'):
                self._within_run_cache[rec.dedup_key] = rec

    def _input_hashes(self, req: ReferenceRequest) -> dict[str, str]:
        from PIL import Image

        hashes: dict[str, str] = {}
        for key, ref in (
            ('source_image', req.source_image_ref),
            ('structure_video', req.structure_video_ref),
            ('first_frame', req.first_frame_ref),
        ):
            if ref:
                p = Path(ref)
                if p.is_file():
                    if p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.webp', '.bmp'):
                        # Hash decoded RGB pixel content + size (immune to Blender PNG header/timestamp jitter on resume).
                        with Image.open(p) as im:
                            rgb = im.convert('RGB')
                            hashes[key] = digest(canonical([list(rgb.size), digest(rgb.tobytes())]))
                    else:
                        hashes[key] = filehash(p)
                else:
                    hashes[key] = f'ref:{ref}'
        return hashes

    def _dedup_key(self, req: ReferenceRequest, input_hashes: dict[str, str]) -> str:
        return digest(
            canonical(
                {
                    'world_revision': req.world_revision,
                    'source_scene': req.source_scene,
                    'candidate_revision': req.candidate_revision,
                    'task': req.task,
                    'purpose': req.purpose,
                    'modality': req.requested_modality,
                    'views': sorted(req.requested_views),
                    'question': ' '.join(req.question.strip().lower().split()),
                    'unknown': sorted(u.strip().lower() for u in req.unknown),
                    'concrete_defect': (req.concrete_defect or '').strip().lower(),
                    'input_hashes': input_hashes,
                }
            )
        )[:20]

    def _record(self, receipt: ReferenceReceipt) -> ReferenceReceipt:
        self.receipts.append(receipt)
        self._receipt_dir.mkdir(parents=True, exist_ok=True)
        persisted = getattr(self, '_persisted_files', [])
        seq = len(persisted) + 1
        fname = f'{seq:04d}_{receipt.request_id}.json'
        while (self._receipt_dir / fname).exists():
            seq += 1
            fname = f'{seq:04d}_{receipt.request_id}.json'
        write(self._receipt_dir / fname, receipt.model_dump())
        persisted.append(fname)
        self._persisted_files = persisted
        write(self._order_path, list(persisted))
        write(self.run_dir / 'v531/reference-router-summary.json', self.telemetry())
        return receipt

    def _deny(
        self,
        req: ReferenceRequest,
        dkey: str,
        input_hashes: dict[str, str],
        *,
        outcome: ReceiptOutcome = 'denied',
        reason: str,
        alternative: str,
    ) -> ReferenceReceipt:
        return self._record(
            ReferenceReceipt(
                request_id=req.request_id,
                dedup_key=dkey,
                group=self.policy.group,
                query_policy=self.policy.query_policy,
                trigger_kind=req.trigger_kind,
                purpose=req.purpose,
                stage=req.stage,
                requested_modality=req.requested_modality,
                world_revision=req.world_revision,
                outcome=outcome,
                allowed=False,
                exported=list(req.exported_conditions),
                requested=[req.requested_modality],
                input_hashes=input_hashes,
                reason=reason,
                legal_alternative=alternative,
                used_first_frame=bool(req.first_frame_ref),
            )
        )

    def request_design_reference(
        self,
        req: ReferenceRequest,
        *,
        readiness: PhaseReadiness,
        image_executor: Callable[[ReferenceRequest], dict[str, Any]] | None = None,
        video_executor: Callable[[ReferenceRequest], dict[str, Any]] | None = None,
        max_retries: int = 1,
    ) -> ReferenceReceipt:
        """Authorize, deduplicate, execute, and record a design-reference request."""
        input_hashes = self._input_hashes(req)
        dkey = self._dedup_key(req, input_hashes)

        # 1. Hard ban during independent final judge.
        if readiness.in_independent_final_judge or req.stage == 'S11':
            return self._deny(
                req,
                dkey,
                input_hashes,
                reason='forbidden_during_independent_final_judge',
                alternative='complete_independent_scoring_without_author_queries',
            )

        # 2. World revision freshness check (reject stale requests).
        if req.world_revision != readiness.current_world_revision:
            return self._deny(
                req,
                dkey,
                input_hashes,
                reason=f'stale_world_revision:{req.world_revision}!={readiness.current_world_revision}',
                alternative='rebind_request_to_current_world_revision',
            )

        # 3. Group policy & trigger_kind enforcement (Q0/Q1/Q2/Q3, E0-E3).
        if not self.policy.allows_wm_stage(req.purpose):
            return self._deny(
                req,
                dkey,
                input_hashes,
                reason=f'wm_purpose_disabled:{req.purpose}_under_{self.policy.group}/{self.policy.query_policy}',
                alternative='proceed_with_code_only_design_and_blender_evidence',
            )

        if self.policy.query_policy == 'scheduled':
            if req.trigger_kind != 'scheduled':
                return self._deny(
                    req,
                    dkey,
                    input_hashes,
                    reason='active_query_forbidden_under_scheduled_policy_Q1',
                    alternative='use_existing_scheduled_references_or_code_design',
                )
            if not req.scheduled_slot_id or req.scheduled_slot_id not in self.scheduled_slots:
                return self._deny(
                    req,
                    dkey,
                    input_hashes,
                    reason=f'unregistered_scheduled_slot:{req.scheduled_slot_id}',
                    alternative='request_only_frozen_manifest_slots',
                )
            slot = self.scheduled_slots[req.scheduled_slot_id]
            if slot.purpose != req.purpose or slot.requested_modality != req.requested_modality:
                return self._deny(
                    req,
                    dkey,
                    input_hashes,
                    reason='scheduled_slot_spec_mismatch',
                    alternative='match_frozen_scheduled_manifest',
                )
        elif self.policy.query_policy == 'active':
            if req.trigger_kind == 'scheduled':
                return self._deny(
                    req,
                    dkey,
                    input_hashes,
                    reason='scheduled_pre_query_forbidden_under_active_policy_Q2',
                    alternative='issue_targeted_active_request_when_uncertainty_arises',
                )
        elif self.policy.query_policy == 'hybrid' and req.trigger_kind == 'scheduled':
            if not req.scheduled_slot_id or req.scheduled_slot_id not in self.scheduled_slots:
                return self._deny(
                    req,
                    dkey,
                    input_hashes,
                    reason=f'unregistered_scheduled_slot:{req.scheduled_slot_id}',
                    alternative='use_registered_slot_or_issue_active_request',
                )
            slot = self.scheduled_slots[req.scheduled_slot_id]
            if slot.purpose != req.purpose or slot.requested_modality != req.requested_modality:
                return self._deny(
                    req,
                    dkey,
                    input_hashes,
                    reason='scheduled_slot_spec_mismatch',
                    alternative='match_frozen_scheduled_manifest',
                )

        # 4. Stage prerequisite gates (Section 3.1).
        if req.purpose == 'WM1' and not readiness.coarse_whitebox_passed:
            return self._deny(
                req,
                dkey,
                input_hashes,
                reason='wm1_requires_passed_s3_coarse_whitebox',
                alternative='fix_s3_whitebox_and_clearances_before_wm1',
            )
        if req.purpose == 'WM2' and not readiness.structural_proxy_passed:
            return self._deny(
                req,
                dkey,
                input_hashes,
                reason='wm2_requires_passed_s4_structural_proxy',
                alternative='complete_s4_structure_and_lookdev_freeze_first',
            )
        if req.purpose == 'WM3':
            if not req.concrete_defect or not req.concrete_defect.strip():
                return self._deny(
                    req,
                    dkey,
                    input_hashes,
                    outcome='not_triggered',
                    reason='wm3_requires_concrete_visual_defect_on_real_render',
                    alternative='inspect_real_blender_renders_before_requesting_wm3',
                )
            if not (req.source_image_ref or req.structure_video_ref):
                return self._deny(
                    req,
                    dkey,
                    input_hashes,
                    reason='wm3_requires_real_blender_render_input',
                    alternative='render_current_blender_view_first',
                )

        # 5. Modality & E2/E3 first-frame isolation.
        if req.requested_modality == 'image' and not self.policy.allow_image:
            return self._deny(
                req,
                dkey,
                input_hashes,
                reason=f'image_modality_disabled_in_{self.policy.group}',
                alternative='use_authorized_video_modality_or_code_design',
            )
        if req.requested_modality == 'video':
            if not self.policy.allow_video:
                return self._deny(
                    req,
                    dkey,
                    input_hashes,
                    reason=f'video_modality_disabled_in_{self.policy.group}',
                    alternative='use_authorized_image_modality_or_code_design',
                )
            if self.allow_degraded and self.policy.group == 'E3' and not req.first_frame_ref:
                return self._deny(req, dkey, input_hashes, reason='missing_admitted_first_frame',
                                  alternative='continue_without_video_mark_diagnostic')
            if self.policy.group == 'E2' and req.first_frame_ref is not None:
                return self._deny(
                    req,
                    dkey,
                    input_hashes,
                    reason='e2_video_only_forbids_generated_first_frame',
                    alternative='omit_first_frame_for_e2_structure_only_video',
                )

        # 6. Crash-resume idempotent reload & within-run dedup reuse (same world_revision + inputs + views + question).
        cached = self._within_run_cache.get(dkey)
        if cached is not None and cached.world_revision == readiness.current_world_revision:
            # Exact same request_id replayed after interruption: return existing immutable receipt without duplicating!
            if cached.request_id == req.request_id:
                return cached
            return self._record(
                cached.model_copy(
                    update={
                        'request_id': req.request_id,
                        'outcome': 'reused',
                        'reused_from_request_id': cached.request_id,
                        'backend_called': False,
                        'backend_succeeded': False,
                        'backend_retries': 0,
                        'backend_executions': 0,
                        'reason': f'within_run_reuse:{cached.request_id}',
                    }
                )
            )

        # 7. Optional equal-visual-opportunity caps (Tier-2 paired visual budget).
        if req.requested_modality == 'image' and self.max_image_requests is not None:
            used_img = sum(1 for r in self.receipts if r.backend_called and r.requested_modality == 'image')
            if used_img >= self.max_image_requests:
                return self._deny(
                    req,
                    dkey,
                    input_hashes,
                    reason=f'image_query_cap_reached:{used_img}/{self.max_image_requests}',
                    alternative=req.fallback,
                )
        if req.requested_modality == 'video' and self.max_video_requests is not None:
            used_vid = sum(1 for r in self.receipts if r.backend_called and r.requested_modality == 'video')
            if used_vid >= self.max_video_requests:
                return self._deny(
                    req,
                    dkey,
                    input_hashes,
                    reason=f'video_query_cap_reached:{used_vid}/{self.max_video_requests}',
                    alternative=req.fallback,
                )

        # 8. Dispatch to authorized backend ONLY (no silent modality/backend switch in research mode).
        executor = image_executor if req.requested_modality == 'image' else video_executor
        backend_name = (
            self.policy.image_backend if req.requested_modality == 'image' else self.policy.video_backend
        )
        if executor is None or not backend_name:
            return self._deny(
                req,
                dkey,
                input_hashes,
                outcome='capability_missing',
                reason=f'missing_backend_for_{req.requested_modality}',
                alternative=req.fallback,
            )

        retries = 0
        last_err = ''
        if self.allow_degraded and req.requested_modality == 'image':
            # Qwen owns its own single retry. Do not repeat a complete failed sequence.
            max_retries = 0
        for attempt in range(max_retries + 1):
            try:
                res = executor(req)
                sent = list(res.get('sent', [req.requested_modality]))
                accepted = list(res.get('accepted', []))
                # Never fabricate consumption_verified for local depth/mask exports not confirmed by backend!
                verified = list(res.get('consumption_verified', []))
                artifacts = list(res.get('artifact_paths', []))
                outcome: ReceiptOutcome = res.get('outcome', 'adopted')
                real_backend_called = bool(res.get('backend_called', outcome != 'reused'))
                real_backend_succeeded = bool(
                    res.get('backend_succeeded', real_backend_called and outcome != 'backend_failed')
                )
                reported_retries = max(0, int(res.get('backend_retries', 0)))
                total_retries = retries + reported_retries
                reported_execs = res.get('backend_executions')
                if reported_execs is not None:
                    total_execs = max(0, int(reported_execs))
                else:
                    total_execs = (1 + total_retries) if real_backend_called else 0
                receipt = ReferenceReceipt(
                    request_id=req.request_id,
                    dedup_key=dkey,
                    group=self.policy.group,
                    query_policy=self.policy.query_policy,
                    trigger_kind=req.trigger_kind,
                    purpose=req.purpose,
                    stage=req.stage,
                    requested_modality=req.requested_modality,
                    world_revision=req.world_revision,
                    outcome=outcome,
                    allowed=True,
                    backend_name=str(res.get('backend_name', backend_name)),
                    backend_called=real_backend_called,
                    backend_succeeded=real_backend_succeeded,
                    backend_retries=total_retries,
                    backend_executions=total_execs,
                    exported=list(req.exported_conditions),
                    requested=[req.requested_modality],
                    sent=sent,
                    accepted=accepted,
                    consumption_verified=verified,
                    input_hashes=input_hashes,
                    artifact_paths=artifacts,
                    admission_attempts=res.get('admission_attempts', []),
                    artifact_hashes=res.get('artifact_hashes', {}),
                    reason=str(res.get('reason', 'ok')),
                    used_first_frame=bool(res.get('used_first_frame', req.first_frame_ref is not None)),
                    external_api_used=bool(res.get('external_api_used', False)),
                )
                if outcome in ('adopted', 'partially_adopted'):
                    self._within_run_cache[dkey] = receipt
                return self._record(receipt)
            except Exception as exc:
                if self.allow_degraded and isinstance(exc, Failure) and exc.code in (
                    'stale_revision', 'invalid_config', 'invalid_parent', 'unauthorized_edit'
                ):
                    raise
                last_err = f'{type(exc).__name__}: {exc}'
                if attempt < max_retries:
                    retries += 1
                    continue

        failed = self._record(
            ReferenceReceipt(
                request_id=req.request_id,
                dedup_key=dkey,
                group=self.policy.group,
                query_policy=self.policy.query_policy,
                trigger_kind=req.trigger_kind,
                purpose=req.purpose,
                stage=req.stage,
                requested_modality=req.requested_modality,
                world_revision=req.world_revision,
                outcome='backend_failed',
                allowed=True,
                backend_name=backend_name,
                backend_called=True,
                backend_succeeded=False,
                backend_retries=retries,
                exported=list(req.exported_conditions),
                requested=[req.requested_modality],
                input_hashes=input_hashes,
                reason=last_err,
                legal_alternative=req.fallback,
                used_first_frame=bool(req.first_frame_ref),
            )
        )

        if req.requested_modality == 'video' and not self.allow_degraded:
            raise Failure('video_backend_failed', f'{req.request_id}: {last_err}')
        return failed

    def telemetry(self) -> dict[str, Any]:
        """Exact Wave 2 process metrics (Section 10.1 & 10.4): scheduled vs active, reuse, retries, outcomes."""
        return {
            'group': self.policy.group,
            'query_policy': self.policy.query_policy,
            'total_requests': len(self.receipts),
            'rejected': sum(r.outcome == 'rejected' for r in self.receipts),
            'image_attempt_tiers': dict(Counter(
                a['tier'] for r in self.receipts for a in r.admission_attempts
            )),
            'image_attempt_rejection_reasons': dict(Counter(
                code for r in self.receipts for a in r.admission_attempts for code in a.get('rejection_codes', [])
            )),
            'scheduled_requests': sum(1 for r in self.receipts if r.trigger_kind == 'scheduled'),
            'active_requests': sum(1 for r in self.receipts if r.trigger_kind == 'active'),
            'reused_requests': sum(1 for r in self.receipts if r.outcome == 'reused'),
            'backend_calls': sum(1 for r in self.receipts if r.backend_called),
            'backend_succeeded': sum(1 for r in self.receipts if r.backend_succeeded),
            'backend_retries': sum(r.backend_retries for r in self.receipts),
            'total_backend_executions': sum(
                r.backend_executions if r.backend_executions > 0 else (1 if r.backend_called else 0)
                for r in self.receipts
            ),
            'denied_requests': sum(1 for r in self.receipts if r.outcome == 'denied'),
            'capability_missing': sum(1 for r in self.receipts if r.outcome == 'capability_missing'),
            'backend_failed': sum(1 for r in self.receipts if r.outcome == 'backend_failed'),
            'not_triggered': sum(1 for r in self.receipts if r.outcome == 'not_triggered'),
            'adopted': sum(1 for r in self.receipts if r.outcome in ('adopted', 'partially_adopted')),
            'external_api_calls': sum(1 for r in self.receipts if r.external_api_used),
        }
