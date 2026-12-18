"""3DCodeVerse scene_blender r00 & Scene v2 rubric protocol alignment verifier (Wave 1).

Verifies pinned upstream commits, canonical case hashes, and whether a reopened
CoWorld Blender deliverable meets the exact evidence & rubric alignment requirements
for fair same-backend comparison with 3DCodeVerse Scene v2.
"""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field

from ..contracts import Strict
from ..workspace import canonical, digest, read

SCENE_V2_WEIGHTS: dict[str, float] = {
    'brief_fidelity': 0.18,
    'composition_and_camera': 0.14,
    'lighting_atmosphere': 0.14,
    'asset_quality_detail': 0.14,
    'spatial_coherence_scale': 0.12,
    'materials_shaders_effects': 0.12,
    'animation_life': 0.08,
    'technical_cleanliness': 0.08,
}

PINNED_VERSE_COMMIT = '55d00d059d6d57a71eae9b73eccb910e773d6166'
PINNED_HISTORY_COMMIT = '5f66671f562e351cdb17b04ecc332708873bdf86'


class ProtocolAlignmentReport(Strict):
    status: Literal['aligned', 'diagnostic_only', 'misaligned']
    verse_commit: str | None = None
    history_commit: str | None = None
    locks_match_v531: bool = False
    case_id: str | None = None
    case_hash_verified: bool = False
    reopened_scene_present: bool = False
    rubric_version: Literal['3dcodeverse_scene_v2'] = '3dcodeverse_scene_v2'
    weights_sum: float = 1.0
    checks: dict[str, bool] = Field(default_factory=dict)
    gaps: list[str] = Field(default_factory=list)


def verify_scene_v2_scores(scores: dict[str, float]) -> tuple[bool, float, list[str]]:
    """Validate 8-dimension Scene v2 score dictionary and compute weighted baseline."""
    missing = sorted(set(SCENE_V2_WEIGHTS) - set(scores))
    extra = sorted(set(scores) - set(SCENE_V2_WEIGHTS))
    errors: list[str] = []
    if missing:
        errors.append(f'missing_dimensions:{missing}')
    if extra:
        errors.append(f'unexpected_dimensions:{extra}')
    for dim, val in scores.items():
        if not isinstance(val, (int, float)) or not (0.0 <= float(val) <= 1.0):
            errors.append(f'out_of_range:{dim}={val}')
    if errors:
        return False, 0.0, errors
    weighted = round(sum(float(scores[d]) * w for d, w in SCENE_V2_WEIGHTS.items()), 6)
    return True, weighted, []


def verify_protocol_alignment(
    *,
    coworld_root: Path,
    case_id: str | None = None,
    case_entry: dict | None = None,
    deliverable_dir: Path | None = None,
    has_camera_evidence: bool = False,
    has_temporal_evidence: bool = False,
    independent_judge_isolated: bool = False,
) -> ProtocolAlignmentReport:
    """Audit lockfiles, canonical case hash, and reopened deliverable readiness for Scene v2."""
    root = Path(coworld_root).resolve()
    locks_path = root / 'configs/upstreams.lock.yaml'
    cases_path = root / 'configs/cases.yaml'
    gaps: list[str] = []
    checks: dict[str, bool] = {}

    verse_commit = None
    history_commit = None
    locks_match = False
    if locks_path.is_file():
        lock_data = yaml.safe_load(locks_path.read_text(encoding='utf-8')) or {}
        verse_commit = (lock_data.get('verse') or {}).get('commit')
        history_commit = (lock_data.get('history') or {}).get('commit')
        locks_match = (
            verse_commit == PINNED_VERSE_COMMIT and history_commit == PINNED_HISTORY_COMMIT
        )
        checks['locks_match_v531'] = locks_match
        if not locks_match:
            gaps.append(
                f'lock_commit_mismatch:verse={verse_commit},history={history_commit}'
            )
    else:
        checks['locks_match_v531'] = False
        gaps.append('missing_upstreams_lock')

    case_hash_verified = False
    if case_id and cases_path.is_file():
        cases = yaml.safe_load(cases_path.read_text(encoding='utf-8')) or {}
        entry = cases.get(case_id)
        if not entry:
            gaps.append(f'unknown_case_id:{case_id}')
        elif case_entry is not None:
            actual = digest(canonical(case_entry))
            expected = entry.get('content_sha256')
            case_hash_verified = actual == expected
            if not case_hash_verified:
                gaps.append(f'case_hash_mismatch:actual={actual[:12]},expected={str(expected)[:12]}')
        else:
            case_hash_verified = bool(entry.get('content_sha256'))
    checks['case_hash_verified'] = case_hash_verified

    reopened_ok = False
    if deliverable_dir is not None:
        d = Path(deliverable_dir)
        manifest_file = d / 'manifest.json'
        blend_file = d / 'scene.blend'
        if manifest_file.is_file() and blend_file.is_file() and blend_file.stat().st_size > 0:
            manifest = read(manifest_file)
            reopened_ok = manifest.get('status') == 'reopened' and manifest.get('backend') == 'blender'
        if not reopened_ok:
            gaps.append('deliverable_not_reopened_blender_scene')
    checks['reopened_scene_present'] = reopened_ok
    checks['has_camera_evidence'] = has_camera_evidence
    checks['has_temporal_evidence'] = has_temporal_evidence
    checks['independent_judge_isolated'] = independent_judge_isolated

    if not has_camera_evidence:
        gaps.append('missing_camera_evidence')
    if not has_temporal_evidence:
        gaps.append('missing_temporal_evidence')
    if not independent_judge_isolated:
        gaps.append('independent_judge_not_verified_isolated')

    if not locks_match:
        status: Literal['aligned', 'diagnostic_only', 'misaligned'] = 'misaligned'
    elif not gaps:
        status = 'aligned'
    else:
        status = 'diagnostic_only'

    return ProtocolAlignmentReport(
        status=status,
        verse_commit=verse_commit,
        history_commit=history_commit,
        locks_match_v531=locks_match,
        case_id=case_id,
        case_hash_verified=case_hash_verified,
        reopened_scene_present=reopened_ok,
        weights_sum=round(sum(SCENE_V2_WEIGHTS.values()), 6),
        checks=checks,
        gaps=gaps,
    )
