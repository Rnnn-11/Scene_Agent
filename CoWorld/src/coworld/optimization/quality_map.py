"""Continuous scene-wide QualityMap with explicit unverified states and 4-reason convergence stopping."""
from typing import Literal

from pydantic import Field, model_validator

from ..contracts import Strict
from .priority import PostCoarseCandidate, score_post_coarse_priority


class DimensionState(Strict):
    """Explicit separation between verified quality score and unverified evidence."""
    status: Literal['verified', 'unverified'] = 'unverified'
    score: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode='after')
    def check_status_score(self):
        if self.status == 'unverified' and self.score is not None:
            raise ValueError('unverified dimension must have score=None (never 0.0)')
        if self.status == 'verified' and self.score is None:
            raise ValueError('verified dimension requires a numeric score in [0, 1]')
        return self

    @classmethod
    def verified(cls, score: float) -> 'DimensionState':
        return cls(status='verified', score=round(min(1.0, max(0.0, float(score))), 4))

    @classmethod
    def unverified(cls) -> 'DimensionState':
        return cls(status='unverified', score=None)


class QualityEntry(Strict):
    """Per-object/prototype/region/boundary quality and evidence coverage record."""
    target_id: str = Field(min_length=1)
    target_kind: Literal['prototype', 'instance', 'region', 'boundary'] = 'prototype'
    requirement_importance: float = Field(default=0.5, ge=0.0, le=1.0)
    instance_coverage: float = Field(default=0.1, ge=0.0, le=1.0)
    multiview_visibility: float = Field(default=0.0, ge=0.0, le=1.0)
    screen_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    editable: bool = True
    is_motion: bool = False
    geometry: DimensionState = Field(default_factory=DimensionState.unverified)
    material: DimensionState = Field(default_factory=DimensionState.unverified)
    spatial: DimensionState = Field(default_factory=DimensionState.unverified)
    motion: DimensionState | None = None
    evidence_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    view_count: int = Field(default=0, ge=0)
    capture_attempts: int = Field(default=0, ge=0)
    repair_attempts: int = Field(default=0, ge=0)
    failed_repairs: int = Field(default=0, ge=0)
    unresolved_issues: list[str] = Field(default_factory=list)

    instance_evidence: dict[str, dict] = Field(default_factory=dict, exclude_if=lambda v: not v)

    def _active_dimensions(self) -> list[DimensionState]:
        dims = [self.geometry, self.material, self.spatial]
        if self.is_motion or self.motion is not None:
            dims.append(self.motion or DimensionState.unverified())
        return dims

    def is_verified(self, min_coverage: float = 0.5) -> bool:
        if self.evidence_coverage < min_coverage:
            return False
        return all(d.status == 'verified' for d in self._active_dimensions())

    def overall_score(self, min_coverage: float = 0.5) -> float | None:
        if not self.is_verified(min_coverage=min_coverage):
            return None
        vals = [d.score for d in self._active_dimensions() if d.score is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    def visual_defect(self, min_coverage: float = 0.5) -> float:
        """Return verified defect (1 - score), or neutral 0.5 if unverified (never falsely 1.0)."""
        verified_vals = [d.score for d in self._active_dimensions() if d.status == 'verified' and d.score is not None]
        if not verified_vals:
            return 0.5
        return round(1.0 - (sum(verified_vals) / len(verified_vals)), 4)

    def spatial_undercoverage(self) -> float:
        return round(max(0.0, 1.0 - self.evidence_coverage), 4)

    def priority_score(self, min_coverage: float = 0.5) -> float:
        cand = PostCoarseCandidate(
            target_id=self.target_id,
            requirement_importance=self.requirement_importance,
            visual_defect=self.visual_defect(min_coverage=min_coverage),
            multiview_visibility=self.multiview_visibility,
            instance_coverage=self.instance_coverage,
            spatial_undercoverage=self.spatial_undercoverage(),
            motion_importance=1.0 if self.is_motion else 0.0,
        )
        base = score_post_coarse_priority(cand)
        # A prominent, visibly defective family deserves attention even when
        # it has few instances. Leave the measured coverage gate independent.
        impact = self.screen_coverage ** 0.5 * cand.visual_defect
        return round(base + (1.0 - base) * impact, 4)


class OptimizationAction(Strict):
    kind: Literal['capture_more_views', 'refine']
    target_id: str
    target_kind: Literal['prototype', 'instance', 'region', 'boundary']
    priority_score: float
    reason: str


class StopDecision(Strict):
    should_stop: bool
    reason: Literal[
        'continue',
        'target_reached',
        'converged',
        'evidence_exhausted',
        'repair_exhausted',
    ]
    accepted: bool
    unresolved_issues: list[dict] = Field(default_factory=list)
    detail: str = ''

    @model_validator(mode='after')
    def enforce_honest_acceptance(self):
        if self.reason != 'target_reached' and self.accepted:
            raise ValueError('non-target stop must never automatically mark accepted=True')
        if self.accepted and self.unresolved_issues:
            raise ValueError('cannot mark accepted=True while unresolved_issues remain')
        return self


class QualityMap(Strict):
    """Scene-wide adaptive quality state machine driving capture, refinement and convergence."""
    entries: dict[str, QualityEntry] = Field(default_factory=dict)
    recent_gains: list[float] = Field(default_factory=list)
    history: list[dict] = Field(default_factory=list)
    target_score: float = Field(default=0.85, ge=0.0, le=1.0)
    min_coverage: float = Field(default=0.5, ge=0.0, le=1.0)
    min_gain_delta: float = Field(default=0.01, ge=0.0, le=1.0)
    max_capture_attempts: int = Field(default=2, ge=1)
    max_failed_repairs: int = Field(default=2, ge=1)

    def upsert(self, entry: QualityEntry) -> None:
        self.entries[entry.target_id] = entry

    def record_evidence(
        self,
        target_id: str,
        *,
        evidence_coverage: float,
        view_count: int,
        multiview_visibility: float | None = None,
        geometry: float | None = None,
        material: float | None = None,
        spatial: float | None = None,
        motion: float | None = None,
        issues: list[str] | None = None,
    ) -> QualityEntry:
        entry = self.entries[target_id]
        entry.evidence_coverage = round(min(1.0, max(0.0, float(evidence_coverage))), 4)
        entry.view_count = int(view_count)
        if multiview_visibility is not None:
            entry.multiview_visibility = round(min(1.0, max(0.0, float(multiview_visibility))), 4)
        # Never fabricate a verified score when evidence coverage is below threshold.
        if entry.evidence_coverage < self.min_coverage:
            entry.geometry = DimensionState.unverified()
            entry.material = DimensionState.unverified()
            if spatial is not None:
                # Deterministic geometric/spatial checks do not rely purely on visual views.
                entry.spatial = DimensionState.verified(spatial)
            if entry.is_motion and entry.motion is None:
                entry.motion = DimensionState.unverified()
        else:
            if geometry is not None:
                entry.geometry = DimensionState.verified(geometry)
            if material is not None:
                entry.material = DimensionState.verified(material)
            if spatial is not None:
                entry.spatial = DimensionState.verified(spatial)
            if motion is not None:
                entry.motion = DimensionState.verified(motion)
        if issues is not None:
            entry.unresolved_issues = list(issues)
        self.entries[target_id] = entry
        return entry

    def record_capture_attempt(
        self,
        target_id: str,
        *,
        new_coverage: float,
        view_count: int,
        multiview_visibility: float | None = None,
    ) -> QualityEntry:
        entry = self.entries[target_id]
        entry.capture_attempts += 1
        old_cov = entry.evidence_coverage
        entry.evidence_coverage = round(min(1.0, max(0.0, float(new_coverage))), 4)
        entry.view_count = int(view_count)
        if multiview_visibility is not None:
            entry.multiview_visibility = round(min(1.0, max(0.0, float(multiview_visibility))), 4)
        self.history.append({
            'action': 'capture_more_views',
            'target_id': target_id,
            'old_coverage': old_cov,
            'new_coverage': entry.evidence_coverage,
            'attempt': entry.capture_attempts,
        })
        return entry

    def record_repair_outcome(
        self,
        target_id: str,
        *,
        accepted: bool,
        gain: float,
        geometry: float | None = None,
        material: float | None = None,
        spatial: float | None = None,
        motion: float | None = None,
        remaining_issues: list[str] | None = None,
    ) -> QualityEntry:
        entry = self.entries[target_id]
        entry.repair_attempts += 1
        effective_gain = round(float(gain), 4) if accepted else 0.0
        if accepted:
            entry.failed_repairs = 0
            self.recent_gains.append(effective_gain)
            if geometry is not None:
                entry.geometry = DimensionState.verified(geometry)
            if material is not None:
                entry.material = DimensionState.verified(material)
            if spatial is not None:
                entry.spatial = DimensionState.verified(spatial)
            if motion is not None:
                entry.motion = DimensionState.verified(motion)
            if remaining_issues is not None:
                entry.unresolved_issues = list(remaining_issues)
        else:
            entry.failed_repairs += 1
            if remaining_issues is not None:
                entry.unresolved_issues = list(remaining_issues)
        self.history.append({
            'action': 'refine',
            'target_id': target_id,
            'accepted': accepted,
            'effective_gain': effective_gain,
            'failed_repairs': entry.failed_repairs,
        })
        return entry

    def collect_unresolved(self) -> list[dict]:
        issues = []
        for tid in sorted(self.entries):
            e = self.entries[tid]
            if not e.is_verified(self.min_coverage):
                issues.append({
                    'target_id': tid,
                    'target_kind': e.target_kind,
                    'status': 'unverified',
                    'evidence_coverage': e.evidence_coverage,
                    'issues': list(e.unresolved_issues) or ['insufficient_evidence_coverage'],
                })
            else:
                overall = e.overall_score(self.min_coverage)
                if overall is not None and (overall < self.target_score or e.unresolved_issues):
                    issues.append({
                        'target_id': tid,
                        'target_kind': e.target_kind,
                        'status': 'below_target',
                        'overall_score': overall,
                        'issues': list(e.unresolved_issues) or [f'score {overall} < {self.target_score}'],
                    })
        return issues

    def next_action(self) -> OptimizationAction | None:
        # 1. Prioritize zero-token capture for unverified targets before spending refinement calls.
        unverified_candidates = [
            e for e in self.entries.values()
            if e.editable and not e.is_verified(self.min_coverage) and e.capture_attempts < self.max_capture_attempts
        ]
        if unverified_candidates:
            chosen = max(
                unverified_candidates,
                key=lambda e: (e.priority_score(self.min_coverage), e.requirement_importance, e.target_id),
            )
            return OptimizationAction(
                kind='capture_more_views',
                target_id=chosen.target_id,
                target_kind=chosen.target_kind,
                priority_score=chosen.priority_score(self.min_coverage),
                reason=f'evidence_coverage={chosen.evidence_coverage} < {self.min_coverage}',
            )

        # 2. Pick highest-priority verified target below target_score (or with open defects).
        refine_candidates = []
        for e in self.entries.values():
            if not e.editable or not e.is_verified(self.min_coverage):
                continue
            overall = e.overall_score(self.min_coverage)
            needs_fix = (overall is not None and overall < self.target_score) or bool(e.unresolved_issues)
            if needs_fix and e.failed_repairs < self.max_failed_repairs:
                refine_candidates.append(e)
        if refine_candidates:
            chosen = max(
                refine_candidates,
                key=lambda e: (e.priority_score(self.min_coverage), e.visual_defect(self.min_coverage), e.target_id),
            )
            return OptimizationAction(
                kind='refine',
                target_id=chosen.target_id,
                target_kind=chosen.target_kind,
                priority_score=chosen.priority_score(self.min_coverage),
                reason=f'overall={chosen.overall_score(self.min_coverage)} < {self.target_score}',
            )
        return None

    def evaluate_stop(self) -> StopDecision:
        unresolved = self.collect_unresolved()
        if not unresolved:
            return StopDecision(
                should_stop=True,
                reason='target_reached',
                accepted=True,
                unresolved_issues=[],
                detail='All tracked targets are verified and meet quality thresholds.',
            )

        action = self.next_action()
        if action is None:
            # No action remains; classify why we stopped without ever auto-marking accepted.
            has_exhausted_repair = any(
                e.is_verified(self.min_coverage) and e.failed_repairs >= self.max_failed_repairs
                and ((e.overall_score(self.min_coverage) or 0.0) < self.target_score or e.unresolved_issues)
                for e in self.entries.values()
            )
            has_exhausted_evidence = any(
                not e.is_verified(self.min_coverage) and e.capture_attempts >= self.max_capture_attempts
                for e in self.entries.values()
            )
            if has_exhausted_evidence and not has_exhausted_repair:
                return StopDecision(
                    should_stop=True,
                    reason='evidence_exhausted',
                    accepted=False,
                    unresolved_issues=unresolved,
                    detail='Unverified targets reached max capture attempts without sufficient evidence.',
                )
            return StopDecision(
                should_stop=True,
                reason='repair_exhausted',
                accepted=False,
                unresolved_issues=unresolved,
                detail='No eligible editable targets remain or repair limits were reached.',
            )

        if len(self.recent_gains) >= 2 and all(g < self.min_gain_delta for g in self.recent_gains[-2:]):
            return StopDecision(
                should_stop=True,
                reason='converged',
                accepted=False,
                unresolved_issues=unresolved,
                detail=f'Last two accepted gains {self.recent_gains[-2:]} are below {self.min_gain_delta}.',
            )

        return StopDecision(
            should_stop=False,
            reason='continue',
            accepted=False,
            unresolved_issues=unresolved,
            detail=f'Next action: {action.kind} on {action.target_id}.',
        )
