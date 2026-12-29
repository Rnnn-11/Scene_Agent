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


class PaletteAudit(RefAudit):
    # Old cached verdicts have no differential verdict and must pass the full review.
    palette_safe: bool | None = None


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
    palette_only: bool = False,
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
    schema = PaletteAudit if palette_only else RefAudit
    if palette_only:
        payload['palette_check'] = (
            'Also judge palette_safe independently from the absolute craft score. This image '
            'conditions a video. Set true only if all source subjects, positions, counts, '
            'framing and silhouettes remain identifiable and unchanged, every placeholder is '
            'inherited unchanged from the source, and colour, exposure and contrast are usable '
            'without clipping or new visual defects. False for any doubt or newly lost detail.'
        )
    verdict = schema.model_validate(call('p5_ref_audit', payload, schema, images, once=True))
    result = verdict.model_dump()
    result['mode'] = mode
    result['source_sha256'] = filehash(src)
    result['target_sha256'] = filehash(tgt)
    if out_dir is not None:
        write(Path(out_dir) / 'p5-ref-audit.json', result)
    return result


def preferred_first_frame(
    router, target_id: str, *, fallback: Path | None = None,
    revision: str | None = None, scope: str = 'hero_prototype',
) -> Path | None:
    """Only a checksum-bound, admitted bundle for this target can seed a live video."""
    from .pipeline import _selected_reference

    for rec in reversed(getattr(router, 'receipts', ())):
        if (rec.requested_modality != 'image' or not rec.allowed
                or rec.outcome not in ('adopted', 'partially_adopted', 'reused')
                or (revision is not None and rec.world_revision != revision)
                or not rec.artifact_hashes):
            continue
        if not rec.artifact_paths or (revision is None and len(rec.artifact_hashes) == 1):
            # Standalone historical diagnostics (never eligible for live conditioning).
            if revision is None and rec.request_id == f'rq-wm2-sched-{target_id}' and len(rec.artifact_hashes) == 1:
                path, sha = next(iter(rec.artifact_hashes.items()))
                if Path(path).is_file() and filehash(path) == sha:
                    return Path(path)
            continue
        result, _ = _selected_reference(rec)
        if (result and result.admission.admitted and result.scope == result.prompt.scope == scope
                and result.target_id == result.prompt.target_id == target_id):
            return Path(result.bundle_dir) / 'target.png'
    return fallback


class AnchorDetailReview(RefAudit):
    """A separate decision on whether the sole difference is sub-resolution detail."""

    only_unresolved_details: bool
    unresolved_details: list[str] = Field(max_length=12)


class RelativeAnchorReview(AnchorDetailReview):
    material_safe: bool = False


def review_anchor_details(source, target, audit, *, call, brief, relative=False):
    """One bounded comparison of the actual source and edit. Never infer severity from names."""
    images = [str(source), str(target)]
    payload = {
        'scope': 'global_anchor',
        'mode': 'appearance',
        'attachments': ['real_render', 'edited_reference'],
        'brief': {k: brief[k] for k in ('prompt', 'must_have') if k in brief},
        'disputed_details': audit.get('missing_objects', []),
        'original_concern': audit['reason'],
        'review_instruction': (
            'Re-examine each reported loss in both images at the original framing. '
            'Set only_unresolved_details and approved true together only when every affected '
            'object remains in place with the same identifiable silhouette and count, and only '
            'fine surface or internal detail is too small to resolve. List these fine details '
            'in unresolved_details. Reject missing, merged, replaced, fabricated or displaced '
            'objects, unverifiable presence, changed framing or layout, and remaining placeholders. '
            'Do not use the brief to assume something is present.'
        ),
    }
    schema = RelativeAnchorReview if relative else AnchorDetailReview
    if relative:
        payload['material_check'] = (
            'Separate from approved, material_safe permits only pre-existing distant crude '
            'surfaces or unresolved internal details. Require preserved layout, counts, framing, '
            'identifiable subjects, geometry, and openings. Reject new or dominant placeholders, '
            'missing or invented elements, changed silhouettes, or uncertainty.'
        )
    review = schema.model_validate(call('p5_ref_audit', payload, schema, images, once=True))
    return review.model_dump() | {'source_sha256': filehash(source), 'target_sha256': filehash(target)}
