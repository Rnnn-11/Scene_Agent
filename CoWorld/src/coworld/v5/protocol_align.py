"""3DCodeVerse scene_blender r00 & Scene v2 rubric protocol alignment verifier (Wave 1).

Verifies pinned upstream commits, canonical case hashes (matching case_import.load_case),
deliverable-to-case binding, and invokes the pinned 3DCodeVerse Scene v2 rubric scorer
(including criterion weights, hard floors, binary defect penalties & caps, pass threshold,
and mandatory acceptance items).
"""

import sys
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field

from ..contracts import Strict
from ..workspace import canonical, digest, filehash, read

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

SCENE_V2_DEFECT_IDS: tuple[str, ...] = (
    'wrong_place',
    'camera_unusable',
    'unlit_or_blown',
    'floating_asset',
    'sunken_asset',
    'interpenetration',
    'wrong_scale',
    'hard_edged_particles',
    'missing_planned_element',
    'hero_misplaced',
    'empty_zone',
    'placeholder_material',
    'nothing_moves',
    'world_edge_visible',
    'flat_ground',
    'monotonous_vegetation',
    'empty_midground',
    'diorama_look',
    'undressed_scene',
    'thin_atmosphere',
)

PINNED_VERSE_COMMIT = '55d00d059d6d57a71eae9b73eccb910e773d6166'
PINNED_HISTORY_COMMIT = '5f66671f562e351cdb17b04ecc332708873bdf86'


def load_scene_v2_defect_ids(coworld_root: Path | None = None) -> tuple[str, ...]:
    """Load the official defect ID list directly from pinned vendor/3dcodeverse scene.yaml."""
    root = Path(coworld_root).resolve() if coworld_root is not None else Path(__file__).resolve().parents[3]
    rubric_yaml = root / 'vendor/3dcodeverse/harness/codeverse3d/judges/rubrics/scene.yaml'
    if rubric_yaml.is_file():
        data = yaml.safe_load(rubric_yaml.read_text(encoding='utf-8')) or {}
        ids = tuple(str(d['id']) for d in (data.get('defects') or []) if isinstance(d, dict) and 'id' in d)
        if ids:
            return ids
    return SCENE_V2_DEFECT_IDS


def verify_scene_v2_defects(
    defects_present: dict[str, bool] | None,
    *,
    coworld_root: Path | None = None,
    require_complete: bool = False,
) -> tuple[bool, list[str]]:
    """Validate defect keys strictly against official pinned scene.yaml defect IDs (forbids unknown keys)."""
    official = set(load_scene_v2_defect_ids(coworld_root))
    if defects_present is not None and not isinstance(defects_present, dict):
        return False, ['invalid_defect_map']
    raw = dict(defects_present or {})
    errors: list[str] = []
    unknown = sorted(set(raw) - official)
    if unknown:
        errors.append(f'unknown_defects:{unknown}')
    if require_complete:
        missing = sorted(official - set(raw))
        if missing:
            errors.append(f'missing_defects:{missing}')
    for k, v in raw.items():
        if not isinstance(v, bool):
            errors.append(f'non_bool_defect:{k}={v!r}')
    return not errors, errors


class SceneV2ScoreResult(Strict):
    rubric_name: str = 'scene'
    rubric_version: int = 2
    rubric_source: Literal['pinned_vendor_codeverse3d', 'pinned_scene_yaml']
    rubric_sha256: str = ''
    weighted_raw: float
    penalties_total: float = 0.0
    overall: float
    pass_threshold: float = 0.70
    floors_hit: list[dict[str, Any]] = Field(default_factory=list)
    caps_applied: list[dict[str, Any]] = Field(default_factory=list)
    failed_must_items: list[str] = Field(default_factory=list)
    passed: bool


class ProtocolAlignmentReport(Strict):
    status: Literal['aligned', 'diagnostic_only', 'misaligned']
    verse_commit: str | None = None
    history_commit: str | None = None
    locks_match_v531: bool = False
    case_id: str | None = None
    case_hash_verified: bool = False
    deliverable_case_bound: bool = False
    reopened_scene_present: bool = False
    native_rubric_verified: bool = False
    native_score_bound: bool = False
    rubric_version: Literal['3dcodeverse_scene_v2'] = '3dcodeverse_scene_v2'
    weights_sum: float = 1.0
    checks: dict[str, bool] = Field(default_factory=dict)
    gaps: list[str] = Field(default_factory=list)


def _load_native_rubric(coworld_root: Path):
    """Load the pinned upstream codeverse3d Scene v2 Rubric directly from vendor/3dcodeverse."""
    harness_dir = (Path(coworld_root).resolve() / 'vendor/3dcodeverse/harness')
    rubric_yaml = harness_dir / 'codeverse3d/judges/rubrics/scene.yaml'
    if not rubric_yaml.is_file():
        return None, None, ''
    yaml_sha = filehash(rubric_yaml)
    if str(harness_dir) not in sys.path:
        sys.path.insert(0, str(harness_dir))
    try:
        from codeverse3d.judges.rubrics import apply_caps, load_rubric  # type: ignore

        return load_rubric('scene'), apply_caps, yaml_sha
    except Exception:
        return yaml.safe_load(rubric_yaml.read_text(encoding='utf-8')), None, yaml_sha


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
        if type(val) not in (int, float) or not (0.0 <= float(val) <= 1.0):
            errors.append(f'out_of_range:{dim}={val}')
    if errors:
        return False, 0.0, errors
    weighted = round(sum(float(scores[d]) * w for d, w in SCENE_V2_WEIGHTS.items()), 6)
    return True, weighted, []


def score_with_native_scene_v2(
    *,
    coworld_root: Path,
    scores: dict[str, float],
    defects_present: dict[str, bool] | None = None,
    acceptance_results: dict[str, bool] | None = None,
    gates: list[Any] | None = None,
) -> SceneV2ScoreResult:
    """Compute official 3DCodeVerse Scene v2 score using pinned upstream weights, floors, penalties, and caps."""
    ok, weighted, errs = verify_scene_v2_scores(scores)
    if not ok:
        raise ValueError(f'invalid Scene v2 scores: {errs}')
    ok_d, d_errs = verify_scene_v2_defects(defects_present, coworld_root=coworld_root, require_complete=False)
    if not ok_d:
        raise ValueError(f'invalid Scene v2 defects: {d_errs}')

    rubric, apply_caps_fn, yaml_sha = _load_native_rubric(coworld_root)
    if rubric is None:
        raise FileNotFoundError('pinned vendor/3dcodeverse Scene v2 rubric not found')

    defects = dict(defects_present or {})
    acc = dict(acceptance_results or {})
    failed_must = sorted(k for k, v in acc.items() if not v)

    if apply_caps_fn is not None:
        # Execute exact pinned codeverse3d Rubric methods directly.
        raw_overall = float(rubric.weighted_overall(scores))
        penalties = 0.0
        for did, present in defects.items():
            if not present:
                continue
            try:
                item = rubric.defect(did)
                penalties += float(item.penalty)
            except KeyError:
                continue
        penalized = max(0.0, min(1.0, raw_overall - penalties))
        cap_res = apply_caps_fn(
            rubric,
            penalized,
            list(gates or []),
            acc,
            defects_present=defects,
        )
        floors = [
            {'criterion': cid, 'score': float(val), 'floor': float(fl)}
            for cid, val, fl in rubric.floors_hit(scores)
        ]
        caps = [
            {'rule': c.rule, 'cap': float(c.cap), 'evidence': c.evidence}
            for c in cap_res.caps_applied
        ]
        overall = round(float(cap_res.overall), 6)
        threshold = float(rubric.pass_threshold)
        passed = overall >= threshold and not floors and not failed_must
        return SceneV2ScoreResult(
            rubric_name=rubric.name,
            rubric_version=int(rubric.version),
            rubric_source='pinned_vendor_codeverse3d',
            rubric_sha256=yaml_sha,
            weighted_raw=round(raw_overall, 6),
            penalties_total=round(penalties, 6),
            overall=overall,
            pass_threshold=threshold,
            floors_hit=floors,
            caps_applied=caps,
            failed_must_items=failed_must,
            passed=passed,
        )

    # Pure-YAML pinned fallback using exact scene.yaml definitions.
    criteria = {c['id']: c for c in rubric.get('criteria', [])}
    defect_map = {d['id']: d for d in rubric.get('defects', [])}
    penalties = sum(
        float(defect_map[did].get('penalty', 0.0))
        for did, present in defects.items()
        if present and did in defect_map
    )
    overall = max(0.0, min(1.0, weighted - penalties))
    caps = []
    for did, present in defects.items():
        if present and did in defect_map and defect_map[did].get('cap') is not None:
            cap_v = float(defect_map[did]['cap'])
            overall = min(overall, cap_v)
            caps.append({'rule': f'defect:{did}', 'cap': cap_v, 'evidence': 'scene.yaml defect cap'})
    floors = [
        {'criterion': cid, 'score': float(scores[cid]), 'floor': float(c['floor'])}
        for cid, c in criteria.items()
        if c.get('floor') is not None and float(scores[cid]) < float(c['floor'])
    ]
    threshold = float(rubric.get('pass_threshold', 0.70))
    passed = overall >= threshold and not floors and not failed_must
    return SceneV2ScoreResult(
        rubric_name=str(rubric.get('name', 'scene')),
        rubric_version=int(rubric.get('version', 2)),
        rubric_source='pinned_scene_yaml',
        rubric_sha256=yaml_sha,
        weighted_raw=weighted,
        penalties_total=round(penalties, 6),
        overall=round(overall, 6),
        pass_threshold=threshold,
        floors_hit=floors,
        caps_applied=caps,
        failed_must_items=failed_must,
        passed=passed,
    )


def _canonical_case_hash(case_entry: dict) -> str:
    """Match case_import.load_case() exact hash (excluding content_sha256 itself)."""
    payload = {k: v for k, v in case_entry.items() if k != 'content_sha256'}
    return digest(canonical(payload))


def verify_protocol_alignment(
    *,
    coworld_root: Path,
    case_id: str | None = None,
    case_entry: dict | None = None,
    deliverable_dir: Path | None = None,
    run_dir: Path | None = None,
    score_record: dict | None = None,
    verified_view_ids: set[str] | None = None,
    has_camera_evidence: bool = False,
    has_temporal_evidence: bool = False,
    independent_judge_isolated: bool = False,
) -> ProtocolAlignmentReport:
    """Strictly audit lockfiles, load_case() hash, deliverable-to-case binding, and Scene v2 rubric."""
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
        if not locks_match:
            gaps.append(f'lock_commit_mismatch:verse={verse_commit},history={history_commit}')
    else:
        gaps.append('missing_upstreams_lock')
    checks['locks_match_v531'] = locks_match

    # 1. Verify pinned native Scene v2 rubric exists and loads cleanly.
    rubric_obj, _, yaml_sha = _load_native_rubric(root)
    native_rubric_verified = rubric_obj is not None and bool(yaml_sha)
    if not native_rubric_verified:
        gaps.append('missing_pinned_scene_v2_rubric')
    checks['native_rubric_verified'] = native_rubric_verified

    # 2. Case ID & canonical content_sha256 verification (matches case_import.load_case() verbatim).
    case_hash_verified = False
    expected_case_sha = None
    if not case_id:
        gaps.append('missing_case_id')
    elif not cases_path.is_file():
        gaps.append('missing_cases_catalog')
    else:
        cases = yaml.safe_load(cases_path.read_text(encoding='utf-8')) or {}
        reg_entry = cases.get(case_id)
        if not reg_entry:
            gaps.append(f'unknown_case_id:{case_id}')
        else:
            expected_case_sha = reg_entry.get('content_sha256')
            if case_entry is None:
                gaps.append('missing_case_entry_for_hash_verification')
            else:
                actual = _canonical_case_hash(case_entry)
                declared = case_entry.get('content_sha256')
                id_ok = case_entry.get('case_id', case_id) == case_id
                case_hash_verified = (
                    id_ok
                    and actual == expected_case_sha
                    and (declared is None or declared == actual)
                )
                if not case_hash_verified:
                    gaps.append(
                        f'case_hash_mismatch:actual={actual[:12]},expected={str(expected_case_sha)[:12]}'
                    )
    checks['case_hash_verified'] = case_hash_verified

    # 3. Deliverable reopened check + deliverable-to-case binding check.
    reopened_ok = False
    deliverable_case_bound = False
    actual_blend_sha: str | None = None
    if deliverable_dir is None:
        gaps.append('missing_deliverable_dir')
    else:
        d = Path(deliverable_dir).resolve()
        manifest_file = d / 'manifest.json'
        blend_file = d / 'scene.blend'
        manifest = None
        if manifest_file.is_file() and blend_file.is_file() and blend_file.stat().st_size > 0:
            manifest = read(manifest_file)
            stored_blend_sha = (manifest.get('hashes') or {}).get('scene.blend')
            actual_blend_sha = filehash(blend_file)
            reopened_ok = (
                manifest.get('status') == 'reopened'
                and manifest.get('backend') == 'blender'
                and bool(stored_blend_sha)
                and actual_blend_sha == stored_blend_sha
            )
        if not reopened_ok:
            gaps.append('deliverable_not_reopened_blender_scene')

        # Verify the run/deliverable actually was produced for this exact case_id & content_sha256.
        # Deliverable must belong to effective_run (same parent run dir) OR manifest itself must bind case_sha256.
        effective_run = Path(run_dir).resolve() if run_dir is not None else d.parent
        same_run = d.parent == effective_run
        manifest_case_ok = bool(
            isinstance(manifest, dict)
            and case_id
            and expected_case_sha
            and manifest.get('case_id') == case_id
            and manifest.get('case_sha256') == expected_case_sha
        )
        case_file = effective_run / 'case.json'
        if case_file.is_file() and case_id and expected_case_sha and (same_run or manifest_case_ok):
            bound = read(case_file)
            bound_sha = _canonical_case_hash(bound) if isinstance(bound, dict) else ''
            deliverable_case_bound = (
                manifest_case_ok
                and bound.get('case_id') == case_id
                and bound.get('content_sha256') == expected_case_sha
                and bound_sha == expected_case_sha
            )
        if not deliverable_case_bound:
            gaps.append('deliverable_case_mismatch')
    checks['reopened_scene_present'] = reopened_ok
    checks['deliverable_case_bound'] = deliverable_case_bound

    # 4. Native Scene v2 score record recomputation, full mandatory findings, official defect check & binding.
    native_score_bound = False
    if score_record is not None and isinstance(score_record, dict):
        scores_dict = score_record.get('scores')
        if (isinstance(scores_dict, dict) and type(score_record.get('overall')) in (float, int)
                and isinstance(score_record.get('passed'), bool)):
            ok_s, _, _ = verify_scene_v2_scores(scores_dict)
            raw_defects = score_record.get('defects_present')
            ok_d, d_errs = verify_scene_v2_defects(raw_defects, coworld_root=root, require_complete=False)
            complete, missing = verify_scene_v2_defects(raw_defects, coworld_root=root, require_complete=True)
            if not complete:
                gaps.append(f'incomplete_scene_v2_defects:{missing}')
            if not ok_d:
                gaps.append(f'invalid_scene_v2_defects:{d_errs}')
            if ok_s and ok_d and native_rubric_verified:
                findings = score_record.get('findings')
                expected_must = len((case_entry or {}).get('must_have') or []) or 1
                findings_complete = False
                acc_res = None
                if isinstance(findings, list) and findings:
                    indices = [r.get('index') for r in findings if isinstance(r, dict) and type(r.get('index')) is int]
                    valid_rows = all(
                        isinstance(r, dict)
                        and type(r.get('index')) is int
                        and isinstance(r.get('passed'), bool)
                        and isinstance(r.get('evidence'), str)
                        and bool(r.get('evidence', '').strip())
                        and isinstance(r.get('views'), list)
                        and bool(r['views'])
                        and all(isinstance(view, str) and view in (verified_view_ids or set()) for view in r['views'])
                        for r in findings
                    )
                    acc_res = {
                        f'item_{r["index"]}': bool(r.get('passed'))
                        for r in findings
                        if isinstance(r, dict) and 'index' in r
                    }
                    if sorted(indices) != list(range(expected_must)):
                        gaps.append(f'incomplete_mandatory_acceptance_findings:{len(set(indices))}/{expected_must}')
                    elif not valid_rows:
                        gaps.append('invalid_mandatory_acceptance_findings_evidence')
                    else:
                        findings_complete = True
                else:
                    gaps.append('missing_mandatory_acceptance_findings')

                recomputed = score_with_native_scene_v2(
                    coworld_root=root,
                    scores=scores_dict,
                    defects_present=raw_defects,
                    acceptance_results=acc_res,
                )
                overall_ok = abs(float(score_record['overall']) - recomputed.overall) <= 1e-4
                passed_ok = bool(score_record['passed']) == bool(recomputed.passed)
                if not (overall_ok and passed_ok):
                    gaps.append(
                        f'native_score_recompute_mismatch:reported=({score_record["overall"]},{score_record["passed"]}),recomputed=({recomputed.overall},{recomputed.passed})'
                    )
                else:
                    blend_bound = (
                        actual_blend_sha is None
                        or score_record.get('deliverable_blend_sha256') == actual_blend_sha
                    )
                    case_bound = (
                        expected_case_sha is None
                        or score_record.get('case_sha256') == expected_case_sha
                    )
                    if not (blend_bound and case_bound):
                        gaps.append('score_deliverable_unbound')
                    elif findings_complete and complete:
                        native_score_bound = True
    if not native_score_bound and not any(
        g.startswith('native_score_recompute_mismatch')
        or g.startswith('incomplete_mandatory_acceptance_findings')
        or g.startswith('invalid_scene_v2_defects')
        or g
        in (
            'score_deliverable_unbound',
            'missing_mandatory_acceptance_findings',
            'invalid_mandatory_acceptance_findings_evidence',
        )
        for g in gaps
    ):
        gaps.append('missing_native_scene_v2_score_record')
    checks['native_score_bound'] = native_score_bound

    checks['has_camera_evidence'] = has_camera_evidence
    checks['has_temporal_evidence'] = has_temporal_evidence
    checks['independent_judge_isolated'] = independent_judge_isolated
    if not has_camera_evidence:
        gaps.append('missing_camera_evidence')
    if not has_temporal_evidence:
        gaps.append('missing_temporal_evidence')
    if not independent_judge_isolated:
        gaps.append('independent_judge_not_verified_isolated')

    if not locks_match or ('deliverable_case_mismatch' in gaps and deliverable_dir is not None and case_id is not None):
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
        deliverable_case_bound=deliverable_case_bound,
        reopened_scene_present=reopened_ok,
        native_rubric_verified=native_rubric_verified,
        native_score_bound=native_score_bound,
        weights_sum=round(sum(SCENE_V2_WEIGHTS.values()), 6),
        checks=checks,
        gaps=gaps,
    )
