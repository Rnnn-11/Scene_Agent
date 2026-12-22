"""Scene-agnostic 4-slot prompt builder and Render-to-Edit multimodal guidance orchestrator."""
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
) -> PromptSpec:
    """Build a deterministic 4-slot edit prompt locking layout/camera while enriching visual detail."""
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


def run_visual_guidance(daemon, *, dest_dir, seed=0, max_repairs=0, **kwargs):
    """Keep every rejected reference separate and reuse its receipt after interruption."""
    focus = kwargs['refinement_focus']
    dest = Path(dest_dir)
    result = _generate_reference(daemon, dest_dir=dest, seed=seed, **kwargs)
    total_execs = 0 if result.generation_metrics.get('cache_hit') else 1
    internal_retries = 0
    attempt_dirs = [str(dest)]

    def summary(item):
        return {
            'admitted': item.admitted,
            'tier': getattr(item.admission, 'tier', 'unknown'),
            'rejection_codes': list(getattr(item.admission, 'rejection_codes', [])),
            'reasons': list(item.admission.reasons),
        }

    corrections = {
        'collapsed': 'Keep the full subject visible with readable midtones and surface detail.',
        'aspect_ratio': 'Match the input crop and aspect ratio exactly.',
        'hallucination': 'Leave object identities and silhouettes unchanged.',
        'identity': 'Preserve each existing part, its outline, scale and attachment points.',
        'composition': 'Edit only surface finishes in place. Keep the background and camera fixed.',
        'exposure': 'Preserve input luminance, contrast, shadows and white balance.',
    }
    attempts = [summary(result)]
    for attempt in range(1, max_repairs + 1):
        if result.admitted:
            break
        retry_dir = dest.with_name(f'{dest.name}-repair-{attempt}')
        # Keep diagnostic scores and rejection messages in the audit trail.
        advice = ' '.join(corrections[code] for code in attempts[-1]['rejection_codes'] if code in corrections)
        kwargs['refinement_focus'] = focus + ' ' + (advice or 'Preserve the original layout, framing and proportions.')
        result = _generate_reference(daemon, dest_dir=retry_dir, seed=seed + attempt, **kwargs)
        internal_retries = attempt
        if not result.generation_metrics.get('cache_hit'):
            total_execs += 1
        attempt_dirs.append(str(retry_dir))
        attempts.append(summary(result))
        result.generation_metrics['rejected_attempts'] = attempt
    result.generation_metrics['internal_retries'] = internal_retries
    result.generation_metrics['backend_executions'] = total_execs
    result.generation_metrics['attempt_dirs'] = attempt_dirs
    result.generation_metrics['admission_attempts'] = attempts
    return result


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
