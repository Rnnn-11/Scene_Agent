"""Gated counterfactual diagnosis with strict non-promotion isolation (CoWorld V5.3.1 Section 7.3).

Wave 3 extension (disabled by default in Tier-1 Q0-Q3 main table):
- Entry gate requires EITHER cross-view/global bottleneck evidence OR >= 1 failed local repair.
  Never opens diagnostic copies for missing evidence (capture first) or un-reproduced errors.
- Runs sequential single-variable (or explicitly declared coupled-pair) interventions on
  disposable diagnostic copies branched from the SAME committed baseline.
- Stops immediately as soon as one intervention decisively supports a hypothesis.
- Diagnostic copies are strictly non-promotable: attempting to promote or commit a diagnostic
  copy raises Failure('diagnostic_promotion_forbidden', ...).
"""

import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import Field, model_validator

from ..contracts import Strict
from ..workspace import Failure, filehash, write
from ..world.snapshot import EvidenceRecord

DiagnosisConclusion = Literal['supported', 'ruled_out', 'ambiguous', 'not_run']


class DiagnosisTrigger(Strict):
    """Gate inputs evaluated before allowing any counterfactual diagnostic copy."""

    diagnosis_id: str = Field(min_length=1)
    observation_gap: str = Field(min_length=1)
    affected_views: list[str] = Field(min_length=1)
    is_global_or_cross_view: bool = False
    prior_local_repair_failures: int = Field(default=0, ge=0)
    evidence_missing: bool = False
    unreproduced_runtime_error: bool = False


class InterventionSpec(Strict):
    """One isolated hypothesis intervention (single variable or explicitly justified coupled pair)."""

    intervention_id: str = Field(min_length=1)
    hypothesis: str = Field(min_length=1)
    variables: list[str] = Field(min_length=1, max_length=2)
    coupled_pair_justification: str | None = None
    frozen_controls: list[str] = Field(min_length=1)
    expected_observation: str = Field(min_length=1)

    @model_validator(mode='after')
    def check_pair_justification(self):
        if len(self.variables) == 2 and not (self.coupled_pair_justification and self.coupled_pair_justification.strip()):
            raise ValueError('coupled-pair intervention requires explicit physical justification')
        return self


class InterventionTrial(Strict):
    intervention_id: str
    hypothesis: str
    variables: list[str]
    scene_type: Literal['diagnostic'] = 'diagnostic'
    promotable: Literal[False] = False
    before_metric: float | dict[str, Any]
    after_metric: float | dict[str, Any]
    expected_observation: str
    counter_evidence: str = ''
    conclusion: DiagnosisConclusion
    evidence_source: Literal['blender_measured', 'unverified_hypothesis'] = 'unverified_hypothesis'


def _is_verified_blender_measurement(before_m: Any, after_m: Any) -> bool:
    """Verify that before/after diagnostic metrics carry genuine trusted Blender worker render hashes."""
    if not (isinstance(before_m, dict) and isinstance(after_m, dict)):
        return False
    for m in (before_m, after_m):
        if m.get('measured_by_worker') is not True:
            return False
        sha = m.get('render_sha256')
        if not isinstance(sha, str) or len(sha) < 16:
            return False
        if not m.get('worker_id'):
            return False
        rpath = m.get('render_path')
        if rpath is not None:
            p = Path(str(rpath))
            if not p.is_file() or filehash(p) != sha:
                return False
    return True


def measure_blender_intervention(
    backend,
    diag_copy: Path,
    ir,
    out_dir: Path,
    *,
    apply_edit_fn: Callable[[Path], None],
    cameras=None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run a real before/after Blender capture on a disposable diagnostic copy and compute pixel-level visual diff."""
    import numpy as np
    from PIL import Image

    from ..workspace import digest

    out = Path(out_dir).resolve()
    before_cap = backend.capture_views_and_masks(diag_copy, out / 'before', ir=ir, cameras=cameras)
    apply_edit_fn(diag_copy)
    after_cap = backend.capture_views_and_masks(diag_copy, out / 'after', ir=ir, cameras=before_cap.cameras)
    view_name = next(iter(before_cap.rgb_paths))
    before_png = Path(before_cap.rgb_paths[view_name])
    after_png = Path(after_cap.rgb_paths[view_name])

    with Image.open(before_png) as bim:
        b_rgb = bim.convert('RGB')
        b_bytes = b_rgb.tobytes()
        b_arr = np.asarray(b_rgb, dtype=np.float32) / 255.0
    with Image.open(after_png) as aim:
        a_rgb = aim.convert('RGB')
        a_bytes = a_rgb.tobytes()
        a_arr = np.asarray(a_rgb, dtype=np.float32) / 255.0

    diff = np.abs(a_arr - b_arr)
    mean_abs_diff = round(float(diff.mean()), 6)
    max_diff = round(float(diff.max()), 6)
    changed_frac = round(float((diff.max(axis=-1) > 0.01).mean()), 6)
    # Immune to PNG timestamp/header jitter: visual change requires real pixel delta.
    visual_changed = bool(mean_abs_diff > 0.002 and changed_frac > 0.001)

    before_m = {
        'measured_by_worker': True,
        'worker_id': 'blender_v5_runner',
        'view': view_name,
        'render_path': str(before_png),
        'render_sha256': filehash(before_png),
        'pixel_sha256': digest(b_bytes),
        'coverage': before_cap.coverage,
    }
    after_m = {
        'measured_by_worker': True,
        'worker_id': 'blender_v5_runner',
        'view': view_name,
        'render_path': str(after_png),
        'render_sha256': filehash(after_png),
        'pixel_sha256': digest(a_bytes),
        'mean_abs_pixel_diff': mean_abs_diff,
        'max_pixel_diff': max_diff,
        'changed_pixel_fraction': changed_frac,
        'visual_changed': visual_changed,
        'coverage': after_cap.coverage,
    }
    return before_m, after_m


class DiagnosisRecord(Strict):
    diagnosis_id: str
    world_revision: str
    observation_gap: str
    gate_passed: bool
    gate_reason: str
    trials: list[InterventionTrial] = Field(default_factory=list)
    stopped_early: bool = False
    winning_hypothesis: str | None = None
    recommended_formal_variables: list[str] = Field(default_factory=list)
    ambiguous_reasons: list[str] = Field(default_factory=list)
    diagnostic_evidence: list[EvidenceRecord] = Field(default_factory=list)
    promotable: Literal[False] = False


def check_diagnosis_gate(trigger: DiagnosisTrigger, *, enabled: bool) -> tuple[bool, str]:
    """Enforce Section 7.3 counterfactual diagnosis entry thresholds."""
    if not enabled:
        return False, 'counterfactual_diagnosis_disabled_in_config'
    if trigger.evidence_missing:
        return False, 'evidence_missing_capture_before_diagnosing'
    if trigger.unreproduced_runtime_error:
        return False, 'reproduce_runtime_error_before_diagnosing'
    if not trigger.is_global_or_cross_view and trigger.prior_local_repair_failures < 1:
        return False, 'threshold_unmet_need_cross_view_bottleneck_or_prior_repair_failure'
    return True, 'gate_passed'


def guard_forbid_diagnostic_promotion(record_or_scene_type: Any) -> None:
    """Hard barrier preventing any diagnostic copy or diagnostic evidence from entering formal commit/A-B."""
    if isinstance(record_or_scene_type, str) and record_or_scene_type == 'diagnostic':
        raise Failure('diagnostic_promotion_forbidden', 'diagnostic scene cannot be promoted to formal baseline')
    if isinstance(record_or_scene_type, dict) and record_or_scene_type.get('scene_type') == 'diagnostic':
        raise Failure('diagnostic_promotion_forbidden', 'diagnostic artifact cannot enter formal candidate selection')
    if getattr(record_or_scene_type, 'scene_type', None) == 'diagnostic' or getattr(
        record_or_scene_type, 'promotable', True
    ) is False:
        raise Failure('diagnostic_promotion_forbidden', 'diagnostic copy is strictly non-promotable')


def _workspace_digest(ws: Path) -> dict[str, str]:
    return {
        str(p.relative_to(ws)): filehash(p)
        for p in sorted(ws.rglob('*'))
        if p.is_file() and not p.is_symlink()
    }


class CounterfactualDiagnoser:
    """Executes gated sequential single-variable interventions on disposable diagnostic copies."""

    def __init__(
        self,
        *,
        run_dir: Path,
        enabled: bool = False,
        max_diagnoses: int = 3,
        max_interventions_per_diagnosis: int = 4,
    ):
        self.run_dir = Path(run_dir).resolve()
        self.enabled = enabled
        self.max_diagnoses = max_diagnoses
        self.max_interventions_per_diagnosis = max_interventions_per_diagnosis
        self.records: list[DiagnosisRecord] = []

    def run_diagnosis(
        self,
        *,
        trigger: DiagnosisTrigger,
        world_revision: str,
        committed_ws: Path,
        interventions: list[InterventionSpec],
        evaluate_intervention_fn: Callable[[Path, InterventionSpec], tuple[Any, Any, DiagnosisConclusion, str]],
    ) -> DiagnosisRecord:
        """Run sequential isolated interventions on disposable copies; stop immediately on decisive support."""
        committed_ws = Path(committed_ws).resolve()
        ok, reason = check_diagnosis_gate(trigger, enabled=self.enabled)
        if ok and len(self.records) >= self.max_diagnoses:
            ok, reason = False, f'diagnosis_quota_reached:{len(self.records)}/{self.max_diagnoses}'

        if not ok:
            rec = DiagnosisRecord(
                diagnosis_id=trigger.diagnosis_id,
                world_revision=world_revision,
                observation_gap=trigger.observation_gap,
                gate_passed=False,
                gate_reason=reason,
            )
            self._save(rec)
            return rec

        before_baseline_hashes = _workspace_digest(committed_ws)
        trials: list[InterventionTrial] = []
        diag_evidence: list[EvidenceRecord] = []
        winning: str | None = None
        recommended_vars: list[str] = []
        ambiguous_reasons: list[str] = []
        stopped_early = False

        self.run_dir.mkdir(parents=True, exist_ok=True)
        for idx, spec in enumerate(interventions[: self.max_interventions_per_diagnosis]):
            # Always start from a fresh disposable copy of the committed baseline (deleted immediately after!).
            with tempfile.TemporaryDirectory(dir=self.run_dir) as tmp:
                diag_copy = Path(tmp) / 'diagnostic_copy'
                shutil.copytree(committed_ws, diag_copy)
                before_m, after_m, conclusion, counter_ev = evaluate_intervention_fn(diag_copy, spec)

            verified_worker = _is_verified_blender_measurement(before_m, after_m)
            ev_source: Literal['blender_measured', 'unverified_hypothesis'] = (
                'blender_measured' if verified_worker else 'unverified_hypothesis'
            )
            ev_signer: Literal['trusted_blender_worker', 'agent_proposal'] = (
                'trusted_blender_worker' if verified_worker else 'agent_proposal'
            )

            trial = InterventionTrial(
                intervention_id=spec.intervention_id,
                hypothesis=spec.hypothesis,
                variables=list(spec.variables),
                before_metric=before_m,
                after_metric=after_m,
                expected_observation=spec.expected_observation,
                counter_evidence=counter_ev,
                conclusion=conclusion,
                evidence_source=ev_source,
            )
            trials.append(trial)
            diag_evidence.append(
                EvidenceRecord(
                    ref=f'diag/{trigger.diagnosis_id}/{spec.intervention_id}',
                    source=ev_source,
                    scene_type='diagnostic',
                    world_revision=world_revision,
                    target_id=trigger.diagnosis_id,
                    metric=spec.intervention_id,
                    value={'before': before_m, 'after': after_m, 'conclusion': conclusion},
                    signer=ev_signer,
                )
            )
            if conclusion == 'supported':
                winning = spec.hypothesis
                recommended_vars = list(spec.variables)
                if idx + 1 < len(interventions):
                    stopped_early = True
                break
            if conclusion == 'ambiguous':
                ambiguous_reasons.append(f'{spec.intervention_id}:{counter_ev or "inconclusive"}')

        # Verify committed workspace was NEVER touched by any diagnostic intervention.
        if _workspace_digest(committed_ws) != before_baseline_hashes:
            raise Failure('diagnostic_baseline_corrupted', 'committed workspace mutated during diagnosis')

        rec = DiagnosisRecord(
            diagnosis_id=trigger.diagnosis_id,
            world_revision=world_revision,
            observation_gap=trigger.observation_gap,
            gate_passed=True,
            gate_reason='gate_passed',
            trials=trials,
            stopped_early=stopped_early,
            winning_hypothesis=winning,
            recommended_formal_variables=recommended_vars,
            ambiguous_reasons=ambiguous_reasons,
            diagnostic_evidence=diag_evidence,
        )
        self._save(rec)
        return rec

    def _save(self, rec: DiagnosisRecord) -> None:
        self.records.append(rec)
        write(
            self.run_dir / 'v531/diagnoses.json',
            {'enabled': self.enabled, 'count': len(self.records), 'records': [r.model_dump() for r in self.records]},
        )
