"""Scene-agnostic 4-slot prompt builder and Render-to-Edit multimodal guidance orchestrator."""
import shutil
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import Field

from ..contracts import Strict
from ..workspace import Failure, canonical, digest, filehash, read, write
from ..world.style import StyleBible
from .reference_validator import (
    AdmissionDecision,
    ReferenceValidationReport,
    SemanticReviewInput,
    archive_reference_bundle,
    validate_reference,
)


GuidanceScope = Literal['global_anchor', 'hero_prototype', 'region']


class PromptSpec(Strict):
    """Structured 4-slot universal image-edit prompt (zero scene/domain hardcoding)."""
    scope: GuidanceScope
    target_id: str = Field(min_length=1)
    slot1_structure_lock: str = Field(min_length=1)
    slot2_style_anchor: str = Field(min_length=1)
    slot3_visible_context: str = Field(min_length=1)
    slot4_refinement_focus: str = Field(min_length=1)
    rendered_prompt: str = Field(min_length=1)


class GuidanceResult(Strict):
    """Complete result of one Render-to-Edit call, ready for Stage 3/4/5 consumption."""
    scope: GuidanceScope
    target_id: str
    bundle_dir: str
    admitted: bool
    tier: str
    fallback_mode: Literal['none', 'code_only']
    prompt: PromptSpec
    validation: ReferenceValidationReport
    admission: AdmissionDecision
    generation_metrics: dict = Field(default_factory=dict)


def build_four_slot_prompt(
    *,
    scope: GuidanceScope,
    target_id: str,
    style_bible: StyleBible | None,
    visible_context: str,
    refinement_focus: str,
    style_fallback: str = '',
    reference_mode: Literal['concept', 'redesign', 'appearance'] = 'appearance',
) -> PromptSpec:
    """Build a deterministic 4-slot edit prompt locking layout/camera while enriching visual detail."""
    if reference_mode == 'redesign':
        slot1 = (
            'Refine this 3D scene render while strictly preserving the exact camera viewpoint, '
            'framing, object count, footprints, building storey counts, spatial topology, and physical contacts. '
            'Replace crude placeholder or blocky secondary silhouettes (such as foliage crowns, fixture trim, '
            'furniture craft, window details, roof ornaments, and surface micro-dressing) with realistic, well-crafted forms.'
        )
    elif reference_mode == 'concept':
        slot1 = (
            'Explore high-craft architectural and environmental visual design inspired by this framing '
            'while keeping the core zone layout, lighting mood, and required subjects recognizable.'
        )
    else:
        slot1 = (
            'Edit this 3D scene render in place while strictly preserving the exact camera viewpoint, '
            'framing, perspective, object count, spatial layout, footprints, and major silhouettes. '
            'Do not add or remove major structures, do not change building floor counts, and do not move objects.'
        )
    if style_bible is not None:
        forbidden = (
            f" Avoid: {', '.join(style_bible.forbidden_features)}."
            if style_bible.forbidden_features
            else ''
        )
        slot2 = (
            f"Style ({style_bible.version}{', locked' if style_bible.locked else ''}): "
            f"{style_bible.architecture_language}; "
            f"geometry: {', '.join(style_bible.geometry_vocabulary)}; "
            f"materials: {', '.join(style_bible.material_palette)}; "
            f"colors: {', '.join(style_bible.color_palette)}; "
            f"lighting: {style_bible.lighting}; weather: {style_bible.weather}; "
            f"detail density: {style_bible.detail_density}; "
            f"weathering: {style_bible.age_and_weathering}; "
            f"vegetation: {style_bible.vegetation}.{forbidden}"
        )
    else:
        slot2 = f"Maintain coherent visual style, material realism, and lighting: {style_fallback or 'natural PBR lighting'}."

    slot3 = f"Visible scene and neighbor context: {visible_context.strip()}"
    slot4 = f"Refinement target ({scope} / {target_id}): {refinement_focus.strip()}"
    rendered = '\n'.join([slot1, slot2, slot3, slot4])
    return PromptSpec(
        scope=scope,
        target_id=target_id,
        slot1_structure_lock=slot1,
        slot2_style_anchor=slot2,
        slot3_visible_context=slot3,
        slot4_refinement_focus=slot4,
        rendered_prompt=rendered,
    )


def check_cross_view_consistency(view_a_path: Path | str, view_b_path: Path | str) -> dict:
    """RGB color-palette & exposure consistency check across two Qwen reference views of the same Hero."""
    with Image.open(view_a_path) as ia:
        a = np.asarray(ia.convert('RGB').resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    with Image.open(view_b_path) as ib:
        b = np.asarray(ib.convert('RGB').resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    mean_diff = float(np.linalg.norm(a.mean(axis=(0, 1)) - b.mean(axis=(0, 1))) / np.sqrt(3.0))
    std_diff = float(np.linalg.norm(a.std(axis=(0, 1)) - b.std(axis=(0, 1))) / np.sqrt(3.0))
    score = round(max(0.0, min(1.0, 1.0 - (1.4 * mean_diff + 1.0 * std_diff))), 4)
    return {
        'status': 'verified',
        'consistency_score': score,
        'mean_color_delta': round(mean_diff, 4),
        'contrast_delta': round(std_diff, 4),
        'consistent': score >= 0.65,
    }


def run_visual_guidance(
    daemon,
    *,
    dest_dir,
    seed=0,
    max_repairs=0,
    reference_mode: Literal['concept', 'redesign', 'appearance'] = 'appearance',
    p5_audit_fn=None,
    review_anchor_fn=None,
    recover_palette=False,
    **kwargs,
):
    """Keep every rejected reference separate and reuse its receipt after interruption."""
    focus = kwargs['refinement_focus']
    dest = Path(dest_dir)
    kwargs['reference_mode'] = reference_mode
    result = _generate_reference(daemon, dest_dir=dest, seed=seed, p5_audit_fn=p5_audit_fn, **kwargs)
    total_execs = 0 if result.generation_metrics.get('cache_hit') else 1
    internal_retries = 0
    attempt_dirs = [str(dest)]

    def summary(item):
        return {
            'admitted': item.admitted,
            'tier': getattr(item.admission, 'tier', 'unknown'),
            'reference_mode': reference_mode,
            'rejection_codes': list(getattr(item.admission, 'rejection_codes', [])),
            'reasons': list(item.admission.reasons),
            'p5_audit': item.generation_metrics.get('p5_audit'),
        }

    corrections = {
        'collapsed': 'Keep the full subject visible with readable midtones and surface detail.',
        'aspect_ratio': 'Match the input crop and aspect ratio exactly.',
        'hallucination': 'Leave object identities and silhouettes unchanged.',
        'identity': 'Preserve each existing part, its outline, scale and attachment points.',
        'composition': 'Edit only surface finishes in place. Keep the background and camera fixed.',
        'exposure': 'Preserve input luminance, contrast, shadows and white balance.',
        'p5_ref_audit': 'Preserve every original visible object, avoid inventing unrequested heroes, and replace blocky placeholders with natural detailed geometry.',
    }
    attempts = [summary(result)]
    all_results = [result]
    for attempt in range(1, max_repairs + 1):
        if result.admitted:
            break
        retry_dir = dest.with_name(f'{dest.name}-repair-{attempt}')
        # Keep diagnostic scores and rejection messages in the audit trail.
        audit_hint = ((attempts[-1].get('p5_audit') or {}).get('retry_hint') or '').strip()
        advice = ' '.join(corrections[code] for code in attempts[-1]['rejection_codes'] if code in corrections)
        kwargs['refinement_focus'] = focus + ' ' + (audit_hint or advice or 'Preserve the original layout, framing and proportions.')
        result = _generate_reference(daemon, dest_dir=retry_dir, seed=seed + attempt, p5_audit_fn=p5_audit_fn, **kwargs)
        internal_retries = attempt
        if not result.generation_metrics.get('cache_hit'):
            total_execs += 1
        attempt_dirs.append(str(retry_dir))
        attempts.append(summary(result))
        all_results.append(result)
        result.generation_metrics['rejected_attempts'] = attempt
    if (not result.admitted and result.scope == 'global_anchor' and review_anchor_fn
            and reference_mode in ('appearance', 'redesign')):
        result = _review_anchor(
            all_results, dest, review_anchor_fn, reference_mode=reference_mode,
            palette_audit=p5_audit_fn if recover_palette else None, options=kwargs,
        ) or result
        if result.generation_metrics.get('palette_transfer'):
            attempt_dirs.append(result.bundle_dir)
            attempts.append(summary(result))
            result.generation_metrics['cache_hit'] = total_execs == 0
    result.generation_metrics['internal_retries'] = internal_retries
    result.generation_metrics['backend_executions'] = total_execs
    result.generation_metrics['attempt_dirs'] = attempt_dirs
    result.generation_metrics['admission_attempts'] = attempts
    result.generation_metrics['reference_mode'] = reference_mode
    if result.generation_metrics.get('material_fallback') or result.generation_metrics.get('palette_transfer'):
        result.generation_metrics['rejected_attempts'] = internal_retries
        write(Path(result.bundle_dir) / 'guidance-result.json', result.model_dump())
    return result


def _palette_anchor(best, dest, audit_fn, options, review):
    """Transfer only global colour statistics. No edited edges or pixels enter the source."""
    from ..v5.p5_refs import PaletteAudit, spatial_permission_guards

    donor = Path(best.bundle_dir)
    source, edited = donor / 'source.png', donor / 'target.png'
    folder = dest.with_name(dest.name + '-palette')
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / 'target.png'
    with Image.open(source) as original, Image.open(edited) as candidate:
        rgb = np.asarray(original.convert('RGB'), dtype=np.float32)
        palette = np.asarray(candidate.convert('RGB'), dtype=np.float32)
    # A single monotone curve per channel, with endpoints fixed and slope >= 0.5.
    # The result is invariant to any permutation of the donor pixels.
    shift = np.clip(palette.mean((0, 1), dtype=np.float64) - rgb.mean((0, 1), dtype=np.float64), -31, 31)
    graded = np.rint(rgb + shift * (4 * rgb * (255 - rgb) / 255**2)).astype(np.uint8)
    if np.array_equal(graded, rgb):
        return None
    meta = dict(method='global_rgb_curves_v1', source_sha256=filehash(source),
                donor_sha256=filehash(edited), shift=shift.tolist())
    if (review['source_sha256'] != meta['source_sha256'] or review['target_sha256'] != meta['donor_sha256']):
        raise Failure('stale_revision', 'anchor inputs changed after review')
    key = digest(canonical(meta))
    receipt = folder / 'generation.json'
    if receipt.exists():
        previous = read(receipt)
        if previous['key'] != key or not target.is_file() or previous['target'] != filehash(target):
            raise Failure('stale_revision', 'palette anchor changed')
    else:
        Image.fromarray(graded).save(target)
        write(receipt, dict(key=key, target=filehash(target), metrics=meta))
    if (dest / 'image-camera-plan.json').is_file():
        shutil.copyfile(dest / 'image-camera-plan.json', folder / 'image-camera-plan.json')
    mask, depth = options.get('source_mask'), options.get('source_depth')
    validation, decision = validate_reference(
        source, target, source_mask_path=mask, source_depth_path=depth,
        lookdev_frozen=options.get('lookdev_frozen', False),
    )
    raw = audit_fn(source, target, 'palette', folder)
    if (not raw or filehash(source) != meta['source_sha256'] or raw.get('source_sha256') != meta['source_sha256']
            or raw.get('target_sha256') != filehash(target) or filehash(target) != read(receipt)['target']):
        raise Failure('stale_revision', 'palette audit does not match the new anchor')
    verdict = PaletteAudit.model_validate({k: raw[k] for k in PaletteAudit.model_fields if k in raw})
    palette_safe = verdict.palette_safe
    if palette_safe is None:
        palette_safe = verdict.approved and verdict.craft_score >= .65 and not verdict.placeholder_remnants
    admitted = (decision.admitted and decision.tier in ('Geometry + Appearance', 'Appearance Only', 'Material Only')
                and palette_safe and not verdict.missing_objects and not verdict.fabricated_objects)
    allowed, forbidden = spatial_permission_guards(
        allowed_uses=['color_palette'] if admitted else [],
        forbidden_uses=[*decision.forbidden_uses, 'geometry', 'silhouette', 'layout',
                        'changing_object_count', 'changing_camera'], geometric_verified=False,
    )
    reason = ('Source geometry retained. Global palette cues only.' if admitted else
              f'Palette candidate rejected ({decision.tier}, craft={verdict.craft_score}): {verdict.reason}')
    admission = AdmissionDecision(
        admitted=admitted, tier='Material Only' if admitted else 'Rejected', geometry_authorized=False,
        allowed_uses=allowed, forbidden_uses=forbidden, reasons=[reason],
        fallback_mode='none' if admitted else 'code_only',
        rejection_codes=[] if admitted else (decision.rejection_codes or ['p5_ref_audit']),
    )
    metrics = dict(palette_transfer=meta, p5_audit=raw, pre_audit_tier=decision.tier,
                   donor_bundle=str(donor), donor_review=review)
    archive_reference_bundle(
        folder, source_path=source, target_path=target, source_mask_path=mask, source_depth_path=depth,
        prompt_payload={**best.prompt.model_dump(), 'generation_metrics': metrics},
        validation=validation, admission=admission,
    )
    return best.model_copy(update=dict(bundle_dir=str(folder), admitted=admitted, tier=admission.tier,
        admission=admission, validation=validation, fallback_mode=admission.fallback_mode,
        generation_metrics=metrics))


def _review_anchor(attempts, dest, review, *, reference_mode='appearance', palette_audit=None, options=None):
    """Recheck one high-quality global candidate. Preserve every rejected bundle."""
    from ..v5.p5_refs import AnchorDetailReview, RelativeAnchorReview, spatial_permission_guards

    def eligible(item):
        audit = item.generation_metrics.get('p5_audit') or {}
        # In appearance mode Qwen is forbidden from redesigning whitebox geometry, and when
        # palette_audit is enabled (_palette_anchor transfers only global RGB curves onto the
        # untouched source.png), distant whitebox placeholder_remnants in the donor must not
        # block material/palette recovery.
        remnants_ok = (
            reference_mode == 'appearance'
            or palette_audit is not None
            or audit.get('placeholder_remnants') == []
        )
        return (item.admission.rejection_codes == ['p5_ref_audit']
                and audit.get('approved') is False and audit.get('craft_score', 0) >= .65
                and audit.get('fabricated_objects') == []
                and remnants_ok
                and item.generation_metrics.get('pre_audit_tier') in (
                    'Geometry + Appearance', 'Appearance Only', 'Material Only'))

    best = max((item for item in attempts if eligible(item)), default=None,
               key=lambda item: (item.generation_metrics['p5_audit']['craft_score'],
                                 item.validation.composition_consistency.score))
    if best is None:
        return None
    original = Path(best.bundle_dir)
    source, target = original / 'source.png', original / 'target.png'
    audit = best.generation_metrics['p5_audit']
    hashes = {'source_sha256': filehash(source), 'target_sha256': filehash(target)}
    if any(audit.get(k, v) != v for k, v in hashes.items()):
        raise Failure('stale_revision', 'anchor audit image changed')
    raw = review(source, target, audit)
    if any(raw.get(k) != v for k, v in hashes.items()):
        raise Failure('stale_revision', 'anchor review image changed')
    schema = RelativeAnchorReview if palette_audit else AnchorDetailReview
    verdict = schema.model_validate({k: v for k, v in raw.items() if k not in hashes})
    write(dest / 'anchor-detail-review.json', raw)
    strict_pass = (
        verdict.approved and verdict.only_unresolved_details and bool(verdict.unresolved_details)
        and verdict.craft_score >= .65 and not verdict.missing_objects
        and not verdict.fabricated_objects and not verdict.placeholder_remnants
    )
    # In appearance mode, after retries are exhausted, a zero-hallucination high-craft
    # candidate that passed RGB composition validation can still safely serve as a
    # Material-Only style/first-frame reference (geometry remains strictly whitebox-locked).
    appearance_fallback = (
        reference_mode == 'appearance'
        and verdict.craft_score >= .65
        and not verdict.fabricated_objects
    )
    if palette_audit:
        appearance_fallback = (
            reference_mode in ('appearance', 'redesign')
            and verdict.craft_score >= .65
            and not verdict.fabricated_objects
            and verdict.material_safe
            and not verdict.missing_objects
        )
    if palette_audit and not (strict_pass or appearance_fallback):
        # The actual PNG conditions Solar. A metadata restriction cannot hide a deleted subject.
        if verdict.fabricated_objects or verdict.craft_score < .65:
            return None
        return _palette_anchor(best, dest, palette_audit, options, raw)
    if not (strict_pass or appearance_fallback):
        return None

    allowed, forbidden = spatial_permission_guards(
        allowed_uses=['material', 'texture_cues', 'color_palette'],
        forbidden_uses=[*best.admission.forbidden_uses, 'geometry', 'silhouette', 'layout',
                        'changing_object_count', 'changing_camera'],
        geometric_verified=False,
    )
    reason_text = (
        'Global review verified intact subjects with unresolved fine detail. Material cues only.'
        if strict_pass
        else 'Appearance-mode fallback to Material Only after retries exhausted '
             '(RGB composition passed, craft_score >= 0.65, zero fabricated objects; '
             'detail notes logged in anchor-detail-review.json).'
    )
    decision = AdmissionDecision(
        admitted=True, tier='Material Only', geometry_authorized=False,
        allowed_uses=allowed, forbidden_uses=forbidden,
        reasons=[reason_text],
    )
    # A selected derivative has its own checksums. Never rewrite a rejected receipt to promote it.
    selected = dest.with_name(dest.name + '-material')
    selected.mkdir(parents=True, exist_ok=True)
    for name in ('source.png', 'target.png', 'instance_mask.png', 'depth.png', 'generation.json',
                 'prompt.json', 'validation.json', 'p5-ref-audit.json'):
        if (original / name).is_file():
            shutil.copyfile(original / name, selected / name)
    if (dest / 'image-camera-plan.json').is_file():
        shutil.copyfile(dest / 'image-camera-plan.json', selected / 'image-camera-plan.json')
    write(selected / 'admission.json', decision.model_dump())
    metrics = dict(best.generation_metrics, material_fallback={
        'original_bundle': str(original), 'review': raw,
    })
    return best.model_copy(update=dict(bundle_dir=str(selected), admitted=True, tier=decision.tier,
                                       admission=decision, fallback_mode='none', generation_metrics=metrics))


def _generate_reference(
    daemon,
    *,
    dest_dir: Path | str,
    scope: GuidanceScope,
    target_id: str,
    source_image: Path | str,
    visible_context: str,
    refinement_focus: str,
    style_bible: StyleBible | None = None,
    style_fallback: str = '',
    source_mask: Path | str | None = None,
    source_depth: Path | str | None = None,
    target_mask: Path | str | None = None,
    target_depth: Path | str | None = None,
    semantic_review: SemanticReviewInput | dict | None = None,
    steps: int | None = None,
    seed: int = 0,
    extra_images: list[Path | str] | tuple[Path | str, ...] = (),
    lookdev_frozen: bool = False,
    reference_mode: Literal['concept', 'redesign', 'appearance'] = 'appearance',
    p5_audit_fn=None,
) -> GuidanceResult:
    """Run one context-aware Render-to-Edit cycle: 4-slot prompt -> Qwen daemon -> honest validation -> archive."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    prompt_spec = build_four_slot_prompt(
        scope=scope,
        target_id=target_id,
        style_bible=style_bible,
        visible_context=visible_context,
        refinement_focus=refinement_focus,
        style_fallback=style_fallback,
        reference_mode=reference_mode,
    )
    target_out = dest / 'target.png'
    # Blender PNG timestamps change on recapture. Bind guidance to actual pixel content.
    def image_hash(path):
        with Image.open(path) as image:
            return [image.size,digest(image.convert('RGB').tobytes())]

    inputs = [source_image,*extra_images]
    key = digest(canonical([prompt_spec.model_dump(),seed,steps or getattr(daemon,'default_steps',None),
                            str(getattr(daemon,'weights',None)),getattr(daemon,'mock',None),
                            [image_hash(path) for path in inputs]]))
    receipt = dest/'generation.json'
    if receipt.exists():
        previous=read(receipt)
        if previous['key']!=key or not target_out.is_file() or previous['target']!=filehash(target_out):
            raise Failure('stale_revision','visual guidance inputs or target changed')
        metrics=dict(previous['metrics'], cache_hit=True)
    else:
        metrics = daemon.edit(
            image=source_image,
            prompt=prompt_spec.rendered_prompt,
            out=target_out,
            steps=steps,
            seed=seed,
            extra_images=extra_images,
        )
        metrics = dict(metrics, cache_hit=False)
        write(receipt,dict(key=key,target=filehash(target_out),metrics=metrics))
    validation, admission = validate_reference(
        source_image,
        target_out,
        source_mask_path=source_mask,
        target_mask_path=target_mask,
        source_depth_path=source_depth,
        target_depth_path=target_depth,
        semantic_review=semantic_review,
        lookdev_frozen=lookdev_frozen,
    )
    if p5_audit_fn is not None:
        from ..v5.p5_refs import spatial_permission_guards

        audit_res = p5_audit_fn(source_image, target_out, reference_mode, dest)
        if isinstance(audit_res, dict):
            metrics = dict(metrics, p5_audit=audit_res, pre_audit_tier=admission.tier)
            if not audit_res.get('approved', True):
                rej_codes = list(admission.rejection_codes)
                if 'p5_ref_audit' not in rej_codes:
                    rej_codes.append('p5_ref_audit')
                reasons = list(admission.reasons) + [f"P5 audit rejected: {audit_res.get('reason', '')}"]
                admission = admission.model_copy(
                    update={
                        'admitted': False,
                        'tier': 'Rejected',
                        'geometry_authorized': False,
                        'fallback_mode': 'code_only',
                        'rejection_codes': rej_codes,
                        'reasons': reasons,
                    }
                )
        geom_verified = (
            validation.silhouette_consistency.status == 'verified'
            and validation.depth_order_consistency.status == 'verified'
            and bool(admission.geometry_authorized)
        )
        allowed_g, forbidden_g = spatial_permission_guards(
            allowed_uses=list(admission.allowed_uses),
            forbidden_uses=list(admission.forbidden_uses),
            geometric_verified=geom_verified,
        )
        admission = admission.model_copy(
            update={'allowed_uses': allowed_g, 'forbidden_uses': forbidden_g}
        )
    prompt_payload = {
        **prompt_spec.model_dump(),
        'seed': seed,
        'steps': metrics.get('steps', steps),
        'backend': metrics.get('backend'),
        'generation_metrics': metrics,
    }
    archive_reference_bundle(
        dest,
        source_path=source_image,
        target_path=target_out,
        prompt_payload=prompt_payload,
        validation=validation,
        admission=admission,
        source_mask_path=source_mask,
        source_depth_path=source_depth,
    )
    res = GuidanceResult(
        scope=scope,
        target_id=target_id,
        bundle_dir=str(dest),
        admitted=admission.admitted,
        tier=admission.tier,
        fallback_mode=admission.fallback_mode,
        prompt=prompt_spec,
        validation=validation,
        admission=admission,
        generation_metrics=metrics,
    )
    # A rejected receipt can already bind this exact file on resume.
    if not (scope == 'global_anchor' and metrics.get('cache_hit') and not res.admitted
            and (dest / 'guidance-result.json').is_file()):
        write(dest / 'guidance-result.json', res.model_dump())
    return res


def load_guidance_result(bundle_dir: Path | str) -> GuidanceResult | None:
    """Reload a persisted GuidanceResult bundle after crash/interruption without re-calling the image daemon."""
    dest = Path(bundle_dir)
    fp = dest / 'guidance-result.json'
    if not fp.is_file():
        return None
    res = GuidanceResult.model_validate(read(fp))
    target_png = Path(res.bundle_dir) / 'target.png'
    if not target_png.is_file():
        return None
    return res
