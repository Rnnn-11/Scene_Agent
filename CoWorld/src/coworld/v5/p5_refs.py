"""P5 reference modes (concept / redesign / appearance), quality audit, and target-matched video first frames."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from ..contracts import Strict
from ..workspace import filehash, write

ReferenceMode = Literal['concept', 'redesign', 'appearance']

SPATIAL_LOCK_FORBIDDEN = (
    'modify_spatial_constraints',
    'change_footprint',
    'change_count',
    'move_objects',
)


class RefAudit(Strict):
    approved: bool
    craft_score: float = Field(ge=0.0, le=1.0)
    missing_objects: list[str] = Field(default_factory=list, max_length=12)
    fabricated_objects: list[str] = Field(default_factory=list, max_length=12)
    placeholder_remnants: list[str] = Field(default_factory=list, max_length=12)
    retry_hint: str = Field(default='', max_length=500)
    reason: str = Field(min_length=1, max_length=600)


def choose_reference_mode(
    *,
    scope: str,
    target_id: str,
    families: dict[str, dict] | None = None,
    issues: list[str] | tuple[str, ...] = (),
    placeholder_targets: set[str] | None = None,
) -> ReferenceMode:
    """Select redesign vs appearance freedom from observed placeholder/craft evidence."""
    if scope == 'concept':
        return 'concept'
    if placeholder_targets and target_id in placeholder_targets:
        return 'redesign'
    fam = (families or {}).get(target_id)
    if fam and fam.get('mode') == 'parametric' and fam.get('grade') in ('S', 'A'):
        return 'redesign'
    if scope == 'global_anchor' and placeholder_targets:
        return 'redesign'
    text = ' '.join(str(x).lower() for x in (issues or ()))
    if any(tok in text for tok in ('placeholder', 'blocky', 'box', 'slab', 'crude', 'silhouette', 'foliage', 'canopy')):
        return 'redesign'
    return 'appearance'


def spatial_permission_guards(
    *,
    allowed_uses: list[str],
    forbidden_uses: list[str],
    geometric_verified: bool,
) -> tuple[list[str], list[str]]:
    """Ensure references lacking geometric evidence never gain permission to alter spatial constraints."""
    allowed = list(dict.fromkeys(allowed_uses))
    forbidden = list(dict.fromkeys(forbidden_uses))
    if not geometric_verified:
        for rule in SPATIAL_LOCK_FORBIDDEN:
            if rule not in forbidden:
                forbidden.append(rule)
        allowed = [u for u in allowed if 'spatial' not in u.lower() and 'layout' not in u.lower()]
    return allowed, forbidden


def audit_reference(
    source_path: str | Path,
    target_path: str | Path,
    *,
    mode: ReferenceMode,
    scope: str,
    target_id: str,
    brief: dict[str, Any] | None = None,
    call=None,
    out_dir: Path | None = None,
    wm0_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Compare source render and edited reference to detect missing/fabricated objects or placeholder remnants."""
    if call is None:
        return None
    src, tgt = Path(source_path), Path(target_path)
    if not src.is_file() or not tgt.is_file():
        return None
    images = [str(src), str(tgt)]
    roles = ['real_render', 'edited_reference']
    if wm0_path and Path(wm0_path).is_file():
        images.append(str(wm0_path))
        roles.append('concept_reference')
    payload = {
        'mode': mode,
        'scope': scope,
        'target_id': target_id,
        'attachments': roles,
        'brief': {k: brief[k] for k in ('prompt', 'must_have') if brief and k in brief},
    }
    verdict = RefAudit.model_validate(call('p5_ref_audit', payload, RefAudit, images, once=True))
    result = verdict.model_dump()
    result['mode'] = mode
    result['source_sha256'] = filehash(src)
    result['target_sha256'] = filehash(tgt)
    if out_dir is not None:
        write(Path(out_dir) / 'p5-ref-audit.json', result)
    return result


def preferred_first_frame(
    router,
    target_id: str,
    *,
    fallback: Path | None = None,
) -> Path | None:
    """Prefer an already-admitted image reference for the same target before falling back to global anchor."""
    if router is not None and target_id:
        for rec in reversed(getattr(router, 'receipts', ())):
            if (
                rec.requested_modality != 'image'
                or not rec.allowed
                or rec.outcome not in ('adopted', 'partially_adopted')
            ):
                continue
            matches_target = (
                getattr(rec, 'task', None) == target_id
                or rec.request_id.endswith(f'-{target_id}')
                or f'-{target_id}-' in rec.request_id
            )
            if not matches_target:
                continue
            candidates = list(reversed(rec.artifact_paths or ())) + [
                p for p in reversed(list((rec.artifact_hashes or {}).keys())) if p.lower().endswith('.png')
            ]
            for ap in candidates:
                cand = Path(ap)
                png = cand if cand.suffix.lower() == '.png' else cand / 'target.png'
                if png.is_file():
                    expected = (rec.artifact_hashes or {}).get(str(png))
                    if expected is None or filehash(png) == expected:
                        return png
    return fallback
