"""Honest ReferenceValidator with strict anti-fabrication rules, 5-tier admission and full artifact archiving."""
import shutil
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import Field, model_validator

from ..contracts import Strict
from ..workspace import filehash, write

AdmissionTier = Literal[
    'Geometry + Appearance',
    'Appearance Only',
    'Material Only',
    'Lighting Only',
    'Rejected',
]


class CheckResult(Strict):
    """One validation dimension with strict separation between verified evidence and unverified gaps."""
    status: Literal['verified', 'unverified']
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_source: str = Field(min_length=1)
    detail: str = ''

    @model_validator(mode='after')
    def check_honesty(self):
        if self.status == 'unverified' and self.score is not None:
            raise ValueError('unverified check must have score=None')
        if self.status == 'verified' and self.score is None:
            raise ValueError('verified check requires a numeric score in [0, 1]')
        return self


class SemanticReviewInput(Strict):
    """Optional external VLM check (never fabricated when omitted)."""
    key_object_score: float = Field(ge=0.0, le=1.0)
    structural_hallucination: bool = False
    notes: list[str] = Field(default_factory=list)


class ReferenceValidationReport(Strict):
    schema_version: int = 1
    source_size: list[int] = Field(min_length=2, max_length=2)
    target_size: list[int] = Field(min_length=2, max_length=2)
    aspect_ratio_delta: float = Field(ge=0.0)
    target_collapsed: bool = False
    composition_consistency: CheckResult
    silhouette_consistency: CheckResult
    key_object_consistency: CheckResult
    depth_order_consistency: CheckResult
    style_consistency: CheckResult
    evidence_files: dict[str, str | None] = Field(default_factory=dict)
    evidence_sha256: dict[str, str | None] = Field(default_factory=dict)


class AdmissionDecision(Strict):
    schema_version: int = 1
    tier: AdmissionTier
    admitted: bool
    geometry_authorized: bool
    whitebox_has_priority: bool = True
    fallback_mode: Literal['none', 'code_only'] = 'none'
    allowed_uses: list[str] = Field(default_factory=list)
    forbidden_uses: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)

    @model_validator(mode='after')
    def enforce_invariants(self):
        if not self.whitebox_has_priority:
            raise ValueError('whitebox structural priority must always remain True')
        if self.tier == 'Rejected' and self.admitted:
            raise ValueError('Rejected tier cannot set admitted=True')
        if self.tier != 'Geometry + Appearance' and self.geometry_authorized:
            raise ValueError('only Geometry + Appearance may authorize geometric guidance')
        return self


def _load_rgb_array(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    with Image.open(path) as img:
        rgb = img.convert('RGB')
        if size is not None and rgb.size != size:
            rgb = rgb.resize(size, Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.float32)


def _load_gray_array(path: Path, size: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as img:
        g = img.convert('L')
        if g.size != size:
            g = g.resize(size, Image.Resampling.NEAREST)
        return np.asarray(g, dtype=np.float32)


def _sobel_magnitude(luma: np.ndarray) -> np.ndarray:
    """Fast 3x3 Sobel gradient magnitude on a 2D luminance array."""
    p = np.pad(luma, 1, mode='edge')
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    )
    return np.hypot(gx, gy)


def _composition_score(src_rgb: np.ndarray, tgt_rgb: np.ndarray, weight_mask: np.ndarray | None = None) -> tuple[float, str]:
    """Deterministic RGB structural edge correlation & top-edge IoU between source and edited target."""
    src_luma = 0.299 * src_rgb[..., 0] + 0.587 * src_rgb[..., 1] + 0.114 * src_rgb[..., 2]
    tgt_luma = 0.299 * tgt_rgb[..., 0] + 0.587 * tgt_rgb[..., 1] + 0.114 * tgt_rgb[..., 2]
    g_src = _sobel_magnitude(src_luma)
    g_tgt = _sobel_magnitude(tgt_luma)

    if weight_mask is not None and np.any(weight_mask > 0):
        # Emphasize foreground instance region while retaining background composition check.
        w = np.where(weight_mask > 0, 2.0, 0.5).astype(np.float32)
    else:
        w = np.ones_like(g_src, dtype=np.float32)

    ws = g_src * w
    wt = g_tgt * w
    denom = float(np.linalg.norm(ws) * np.linalg.norm(wt))
    if denom <= 1e-6:
        # Both images are flat/edgeless: fallback to normalized pixel correlation.
        diff = float(np.mean(np.abs(src_luma - tgt_luma)) / 255.0)
        score = round(max(0.0, 1.0 - diff), 4)
        return score, f'flat_luma_similarity={score}'

    cos_sim = float(np.sum(ws * wt) / denom)
    t_src = np.percentile(g_src, 75)
    t_tgt = np.percentile(g_tgt, 75)
    e_src = g_src > max(float(t_src), 12.0)
    e_tgt = g_tgt > max(float(t_tgt), 12.0)
    union = int(np.logical_or(e_src, e_tgt).sum())
    edge_iou = float(np.logical_and(e_src, e_tgt).sum() / union) if union > 0 else 1.0

    # Combine cosine gradient alignment (insensitive to uniform contrast/texture boost) and binary edge IoU.
    score = round(min(1.0, max(0.0, 0.65 * cos_sim + 0.35 * edge_iou)), 4)
    return score, f'grad_cosine={cos_sim:.3f}, edge_iou={edge_iou:.3f}'


def _style_score(src_rgb: np.ndarray, tgt_rgb: np.ndarray) -> tuple[float, bool, str]:
    """Check RGB exposure, clipping, dynamic range and chromatic coherence (flags collapsed/blank images)."""
    tgt_std = float(np.std(tgt_rgb))
    collapsed = tgt_std < 3.0
    if collapsed:
        return 0.0, True, f'collapsed_target_std={tgt_std:.2f}'

    src_mean = src_rgb.mean(axis=(0, 1)) / 255.0
    tgt_mean = tgt_rgb.mean(axis=(0, 1)) / 255.0
    color_shift = float(np.linalg.norm(tgt_mean - src_mean) / np.sqrt(3.0))

    clipped_white = float(np.mean(np.all(tgt_rgb >= 252.0, axis=-1)))
    clipped_black = float(np.mean(np.all(tgt_rgb <= 3.0, axis=-1)))
    clip_penalty = max(0.0, clipped_white - 0.15) + max(0.0, clipped_black - 0.15)

    # Moderate lighting/material enrichment shifts mean slightly (0.05-0.25); extreme shift (>0.5) is penalized.
    shift_score = max(0.0, 1.0 - max(0.0, color_shift - 0.12) * 1.8)
    clip_score = max(0.0, 1.0 - clip_penalty * 2.5)
    score = round(min(1.0, max(0.0, 0.65 * shift_score + 0.35 * clip_score)), 4)
    return score, False, f'color_shift={color_shift:.3f}, clip_hi={clipped_white:.3f}, clip_lo={clipped_black:.3f}'


def _mask_iou(src_mask: np.ndarray, tgt_mask: np.ndarray) -> tuple[float, str]:
    a = src_mask > 0
    b = tgt_mask > 0
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return 1.0, 'empty_masks'
    iou = float(np.logical_and(a, b).sum() / union)
    return round(iou, 4), f'mask_iou={iou:.3f}'


def _depth_order_score(src_depth: np.ndarray, tgt_depth: np.ndarray) -> tuple[float, str]:
    """Normalized rank/Pearson correlation on valid non-zero depth pixels."""
    valid = (src_depth > 0) & (tgt_depth > 0)
    if int(valid.sum()) < 16:
        return 0.0, 'insufficient_valid_depth_pixels'
    a = src_depth[valid]
    b = tgt_depth[valid]
    sa, sb = float(np.std(a)), float(np.std(b))
    if sa <= 1e-6 or sb <= 1e-6:
        return 0.0, 'degenerate_depth_map'
    corr = float(np.corrcoef(a, b)[0, 1])
    # Map correlation [-1, 1] -> [0, 1] clamping negative inversion to 0.
    score = round(max(0.0, min(1.0, corr)), 4)
    return score, f'depth_corr={corr:.3f}'


def validate_reference(
    source_path: Path | str,
    target_path: Path | str,
    *,
    source_mask_path: Path | str | None = None,
    target_mask_path: Path | str | None = None,
    source_depth_path: Path | str | None = None,
    target_depth_path: Path | str | None = None,
    semantic_review: SemanticReviewInput | dict | None = None,
) -> tuple[ReferenceValidationReport, AdmissionDecision]:
    """Validate a generated reference image honestly without fabricating missing geometric evidence."""
    src_p = Path(source_path)
    tgt_p = Path(target_path)
    with Image.open(src_p) as s_im:
        src_size = [s_im.width, s_im.height]
    with Image.open(tgt_p) as t_im:
        tgt_size = [t_im.width, t_im.height]

    ar_src = src_size[0] / max(1, src_size[1])
    ar_tgt = tgt_size[0] / max(1, tgt_size[1])
    aspect_delta = round(abs(ar_src - ar_tgt) / max(ar_src, 1e-6), 4)

    eval_size = (min(512, src_size[0]), min(512, src_size[1]))
    src_rgb = _load_rgb_array(src_p, eval_size)
    tgt_rgb = _load_rgb_array(tgt_p, eval_size)

    src_mask_arr = _load_gray_array(Path(source_mask_path), eval_size) if source_mask_path and Path(source_mask_path).is_file() else None
    tgt_mask_arr = _load_gray_array(Path(target_mask_path), eval_size) if target_mask_path and Path(target_mask_path).is_file() else None
    src_depth_arr = _load_gray_array(Path(source_depth_path), eval_size) if source_depth_path and Path(source_depth_path).is_file() else None
    tgt_depth_arr = _load_gray_array(Path(target_depth_path), eval_size) if target_depth_path and Path(target_depth_path).is_file() else None

    comp_val, comp_detail = _composition_score(src_rgb, tgt_rgb, weight_mask=src_mask_arr)
    composition = CheckResult(
        status='verified',
        score=comp_val,
        evidence_source='rgb_sobel_edges' + ('+source_mask_weight' if src_mask_arr is not None else ''),
        detail=comp_detail,
    )

    style_val, collapsed, style_detail = _style_score(src_rgb, tgt_rgb)
    style = CheckResult(
        status='verified',
        score=style_val,
        evidence_source='rgb_exposure_color',
        detail=style_detail,
    )

    # Strict anti-fabrication: silhouette & depth require genuine target geometric evidence.
    if src_mask_arr is not None and tgt_mask_arr is not None:
        sil_val, sil_detail = _mask_iou(src_mask_arr, tgt_mask_arr)
        silhouette = CheckResult(status='verified', score=sil_val, evidence_source='dual_instance_masks', detail=sil_detail)
    else:
        silhouette = CheckResult(
            status='unverified',
            score=None,
            evidence_source='unavailable',
            detail='target_mask_unavailable_rgb_only',
        )

    if src_depth_arr is not None and tgt_depth_arr is not None:
        dep_val, dep_detail = _depth_order_score(src_depth_arr, tgt_depth_arr)
        depth_order = CheckResult(status='verified', score=dep_val, evidence_source='dual_depth_maps', detail=dep_detail)
    else:
        depth_order = CheckResult(
            status='unverified',
            score=None,
            evidence_source='unavailable',
            detail='target_depth_unavailable_rgb_only',
        )

    sem_input = None
    if semantic_review is not None:
        sem_input = (
            semantic_review
            if isinstance(semantic_review, SemanticReviewInput)
            else SemanticReviewInput.model_validate(semantic_review)
        )
        key_objects = CheckResult(
            status='verified',
            score=round(sem_input.key_object_score, 4),
            evidence_source='semantic_vlm_review',
            detail='; '.join(sem_input.notes) if sem_input.notes else 'semantic check completed',
        )
    else:
        key_objects = CheckResult(
            status='unverified',
            score=None,
            evidence_source='unavailable',
            detail='semantic_review_not_run',
        )

    report = ReferenceValidationReport(
        source_size=src_size,
        target_size=tgt_size,
        aspect_ratio_delta=aspect_delta,
        target_collapsed=collapsed,
        composition_consistency=composition,
        silhouette_consistency=silhouette,
        key_object_consistency=key_objects,
        depth_order_consistency=depth_order,
        style_consistency=style,
    )
    decision = decide_admission(report, semantic_hallucination=bool(sem_input and sem_input.structural_hallucination))
    return report, decision


def decide_admission(
    report: ReferenceValidationReport,
    *,
    semantic_hallucination: bool = False,
) -> AdmissionDecision:
    """Map verified and unverified checks to one of the 5 admission tiers without over-claiming geometry."""
    reasons: list[str] = []
    comp = report.composition_consistency.score or 0.0
    style = report.style_consistency.score or 0.0
    key_obj = report.key_object_consistency.score

    # Hard rejection checks
    if report.target_collapsed:
        reasons.append('Target image collapsed or nearly blank.')
    if report.aspect_ratio_delta > 0.15:
        reasons.append(f'Aspect ratio drifted by {report.aspect_ratio_delta:.2f} (> 0.15).')
    if semantic_hallucination:
        reasons.append('Semantic reviewer flagged structural hallucination.')
    if key_obj is not None and key_obj < 0.50:
        reasons.append(f'Key object consistency failed ({key_obj:.2f} < 0.50).')
    if comp < 0.20:
        reasons.append(f'Composition consistency severely drifted ({comp:.2f} < 0.20).')
    if style < 0.40:
        reasons.append(f'Exposure/color sanity failed ({style:.2f} < 0.40).')

    if reasons:
        return AdmissionDecision(
            tier='Rejected',
            admitted=False,
            geometry_authorized=False,
            whitebox_has_priority=True,
            fallback_mode='code_only',
            allowed_uses=[],
            forbidden_uses=['geometry', 'layout', 'appearance', 'material', 'lighting'],
            reasons=reasons,
        )

    # Geometry + Appearance requires genuine verified silhouette AND depth evidence!
    has_verified_geometry = (
        report.silhouette_consistency.status == 'verified'
        and report.depth_order_consistency.status == 'verified'
        and (report.silhouette_consistency.score or 0.0) >= 0.70
        and (report.depth_order_consistency.score or 0.0) >= 0.70
        and comp >= 0.65
        and style >= 0.55
        and (key_obj is None or key_obj >= 0.75)
    )
    if has_verified_geometry:
        return AdmissionDecision(
            tier='Geometry + Appearance',
            admitted=True,
            geometry_authorized=True,
            whitebox_has_priority=True,
            fallback_mode='none',
            allowed_uses=['secondary_geometry_details', 'appearance', 'material', 'lighting'],
            forbidden_uses=['violating_whitebox_bounds', 'violating_void_clearance', 'violating_spatial_relations'],
            reasons=['Dual depth and mask evidence verified alongside strong RGB composition consistency.'],
        )

    # RGB-only default ceiling: Appearance Only (whitebox retains full structural authority).
    if comp >= 0.55 and style >= 0.50 and (key_obj is None or key_obj >= 0.65):
        note = (
            'RGB composition and style consistent; geometric depth/mask evidence unverified so '
            'structural bounds stay strictly locked to WorldIR whitebox.'
        )
        return AdmissionDecision(
            tier='Appearance Only',
            admitted=True,
            geometry_authorized=False,
            whitebox_has_priority=True,
            fallback_mode='none',
            allowed_uses=['surface_detail', 'appearance', 'material', 'color_palette', 'lighting'],
            forbidden_uses=['changing_object_count', 'changing_building_floors', 'moving_footprints', 'changing_camera'],
            reasons=[note],
        )

    if comp >= 0.35 and style >= 0.45:
        return AdmissionDecision(
            tier='Material Only',
            admitted=True,
            geometry_authorized=False,
            whitebox_has_priority=True,
            fallback_mode='none',
            allowed_uses=['material', 'texture_cues', 'color_palette'],
            forbidden_uses=['geometry', 'silhouette', 'layout', 'changing_object_count'],
            reasons=[f'Moderate composition drift ({comp:.2f}); downgraded to Material Only.'],
        )

    return AdmissionDecision(
        tier='Lighting Only',
        admitted=True,
        geometry_authorized=False,
        whitebox_has_priority=True,
        fallback_mode='none',
        allowed_uses=['lighting', 'atmosphere_mood'],
        forbidden_uses=['geometry', 'silhouette', 'layout', 'material_layout'],
        reasons=[f'Composition drift ({comp:.2f}); downgraded to Lighting Only.'],
    )


def archive_reference_bundle(
    dest_dir: Path | str,
    *,
    source_path: Path | str,
    target_path: Path | str,
    prompt_payload: dict,
    validation: ReferenceValidationReport,
    admission: AdmissionDecision,
    source_mask_path: Path | str | None = None,
    source_depth_path: Path | str | None = None,
) -> dict[str, Path | None]:
    """Persist complete auditable reference bundle without fabricating absent mask/depth files."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)

    src_out = dest / 'source.png'
    tgt_out = dest / 'target.png'
    if Path(source_path).resolve() != src_out.resolve():
        shutil.copyfile(source_path, src_out)
    if Path(target_path).resolve() != tgt_out.resolve():
        shutil.copyfile(target_path, tgt_out)

    mask_out: Path | None = None
    if source_mask_path is not None and Path(source_mask_path).is_file():
        mask_out = dest / 'instance_mask.png'
        if Path(source_mask_path).resolve() != mask_out.resolve():
            shutil.copyfile(source_mask_path, mask_out)

    depth_out: Path | None = None
    if source_depth_path is not None and Path(source_depth_path).is_file():
        depth_out = dest / 'depth.png'
        if Path(source_depth_path).resolve() != depth_out.resolve():
            shutil.copyfile(source_depth_path, depth_out)

    files_meta = {
        'source': src_out.name,
        'target': tgt_out.name,
        'instance_mask': mask_out.name if mask_out is not None else None,
        'depth': depth_out.name if depth_out is not None else None,
    }
    sha_meta = {
        'source': filehash(src_out),
        'target': filehash(tgt_out),
        'instance_mask': filehash(mask_out) if mask_out is not None else None,
        'depth': filehash(depth_out) if depth_out is not None else None,
    }
    enriched_validation = validation.model_copy(update={
        'evidence_files': files_meta,
        'evidence_sha256': sha_meta,
    })

    prompt_file = dest / 'prompt.json'
    val_file = dest / 'validation.json'
    adm_file = dest / 'admission.json'
    write(prompt_file, prompt_payload)
    write(val_file, enriched_validation.model_dump())
    write(adm_file, admission.model_dump())

    return {
        'dir': dest,
        'source': src_out,
        'target': tgt_out,
        'instance_mask': mask_out,
        'depth': depth_out,
        'prompt': prompt_file,
        'validation': val_file,
        'admission': adm_file,
    }
