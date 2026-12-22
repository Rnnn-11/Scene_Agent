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
    material_consistency: CheckResult | None = None
    lighting_consistency: CheckResult | None = None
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
    rejection_codes: list[str] = Field(default_factory=list)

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


def _sobel_xy(luma: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast 3x3 Sobel signed gradients (gx, gy) and magnitude on a 2D luminance array."""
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
    return gx, gy, np.hypot(gx, gy)


def _sobel_magnitude(luma: np.ndarray) -> np.ndarray:
    """Fast 3x3 Sobel gradient magnitude on a 2D luminance array."""
    return _sobel_xy(luma)[2]


def _box_blur_2d(arr: np.ndarray, radius: int) -> np.ndarray:
    """Fast separable 2D box blur using cumulative sums (zero external deps)."""
    if radius <= 0:
        return arr
    k = 2 * radius + 1
    # Horizontal pass
    ph = np.pad(arr, ((0, 0), (radius, radius)), mode='edge')
    ch = np.cumsum(np.pad(ph, ((0, 0), (1, 0)), mode='constant'), axis=1)
    tmp = (ch[:, k:] - ch[:, :-k]) / float(k)
    # Vertical pass
    pv = np.pad(tmp, ((radius, radius), (0, 0)), mode='edge')
    cv = np.cumsum(np.pad(pv, ((1, 0), (0, 0)), mode='constant'), axis=0)
    return (cv[k:, :] - cv[:-k, :]) / float(k)


def _lowpass_luma(luma: np.ndarray, radius: int = 2, passes: int = 2) -> np.ndarray:
    out = luma.astype(np.float32, copy=False)
    for _ in range(passes):
        out = _box_blur_2d(out, radius)
    return out


def _dilate_binary(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    h, w = mask.shape
    padded = np.pad(mask, radius, mode='constant', constant_values=False)
    out = np.zeros_like(mask, dtype=bool)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            out |= padded[dy : dy + h, dx : dx + w]
    return out


def _resize_gray(arr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if (arr.shape[1], arr.shape[0]) == size:
        return arr
    im = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode='L')
    return np.asarray(im.resize(size, Image.Resampling.BILINEAR), dtype=np.float32)


def _scale_dims(w: int, h: int, long_edge: int) -> tuple[int, int]:
    if max(w, h) <= long_edge:
        return max(16, w), max(16, h)
    if w >= h:
        return long_edge, max(16, int(round(h * long_edge / w)))
    return max(16, int(round(w * long_edge / h))), long_edge


def _composition_score(src_rgb: np.ndarray, tgt_rgb: np.ndarray, weight_mask: np.ndarray | None = None) -> tuple[float, str]:
    """Multi-scale low-pass structural cosine + bidirectional tolerant coarse-edge F1 + macro luma correlation.

    Smoothing before edge extraction prevents high-frequency surface texture added by image-edit
    models from masquerading as composition drift, while bidirectional F1 prevents noisy-edge gaming.
    """
    src_luma = 0.299 * src_rgb[..., 0] + 0.587 * src_rgb[..., 1] + 0.114 * src_rgb[..., 2]
    tgt_luma = 0.299 * tgt_rgb[..., 0] + 0.587 * tgt_rgb[..., 1] + 0.114 * tgt_rgb[..., 2]
    h0, w0 = src_luma.shape

    scales = (
        (_scale_dims(w0, h0, 160), 2, 1),  # (target_wh, blur_radius, edge_dilate_tol)
        (_scale_dims(w0, h0, 96), 1, 1),
    )
    cos_vals: list[float] = []
    f1_vals: list[float] = []
    macro_corr = 0.0

    for idx, (swh, blur_r, dil_tol) in enumerate(scales):
        sl = _lowpass_luma(_resize_gray(src_luma, swh), radius=blur_r, passes=2)
        tl = _lowpass_luma(_resize_gray(tgt_luma, swh), radius=blur_r, passes=2)
        gxs, gys, gs = _sobel_xy(sl)
        gxt, gyt, gt = _sobel_xy(tl)

        if weight_mask is not None and np.any(weight_mask > 0):
            wm = _resize_gray(weight_mask, swh)
            w = np.where(wm > 0.5, 2.0, 0.5).astype(np.float32)
        else:
            w = np.ones_like(gs, dtype=np.float32)

        w2 = w * w
        # Axis-balanced signed gradient cosine: catches pure horizontal or vertical object shifts
        # while smoothing away high-frequency interior textures added in place.
        nx_s, nx_t = float(np.sqrt(np.sum(w2 * gxs * gxs))), float(np.sqrt(np.sum(w2 * gxt * gxt)))
        ny_s, ny_t = float(np.sqrt(np.sum(w2 * gys * gys))), float(np.sqrt(np.sum(w2 * gyt * gyt)))
        axis_sims = []
        if nx_s * nx_t > 1e-6:
            axis_sims.append(max(0.0, min(1.0, float(np.sum(w2 * gxs * gxt)) / (nx_s * nx_t))))
        if ny_s * ny_t > 1e-6:
            axis_sims.append(max(0.0, min(1.0, float(np.sum(w2 * gys * gyt)) / (ny_s * ny_t))))
        if not axis_sims:
            diff = float(np.mean(np.abs(sl - tl)) / 255.0)
            c_sim = max(0.0, 1.0 - diff)
            e_f1 = c_sim
        else:
            # Penalize single-axis shift (e.g. horizontal object translation with static horizon).
            c_sim = 0.5 * (sum(axis_sims) / len(axis_sims)) + 0.5 * min(axis_sims)
            ts = max(float(np.percentile(gs, 84)), 10.0)
            tt = max(float(np.percentile(gt, 84)), 10.0)
            es = gs > ts
            et = gt > tt
            ns = int(es.sum())
            nt = int(et.sum())
            if ns == 0 and nt == 0:
                e_f1 = 1.0
            elif ns == 0 or nt == 0:
                e_f1 = 0.0
            else:
                recall = float((es & _dilate_binary(et, dil_tol)).sum() / ns)
                precision = float((et & _dilate_binary(es, dil_tol)).sum() / nt)
                e_f1 = (2.0 * recall * precision / (recall + precision)) if (recall + precision) > 0 else 0.0

        cos_vals.append(c_sim)
        f1_vals.append(max(0.0, min(1.0, e_f1)))

        if idx == len(scales) - 1:
            sa = sl - float(np.mean(sl))
            tb = tl - float(np.mean(tl))
            nd = float(np.linalg.norm(sa) * np.linalg.norm(tb))
            if nd <= 1e-6:
                macro_corr = max(0.0, 1.0 - float(np.mean(np.abs(sl - tl)) / 255.0))
            else:
                macro_corr = max(0.0, min(1.0, float(np.sum(sa * tb) / nd)))

    avg_cos = sum(cos_vals) / len(cos_vals)
    avg_f1 = sum(f1_vals) / len(f1_vals)
    score = round(min(1.0, max(0.0, 0.55 * avg_cos + 0.35 * avg_f1 + 0.10 * macro_corr)), 4)
    return (
        score,
        f'multiscale_cos={avg_cos:.3f}, bidir_edge_f1={avg_f1:.3f}, macro_luma_corr={macro_corr:.3f}',
    )


def _material_cue_score(src_rgb: np.ndarray, tgt_rgb: np.ndarray) -> tuple[float, str]:
    """Evaluate standalone material/surface cue quality (color coherence + texture contrast without collapse)."""
    tgt_std = float(np.std(tgt_rgb))
    if tgt_std < 3.0:
        return 0.0, f'collapsed_std={tgt_std:.2f}'
    tgt_luma = 0.299 * tgt_rgb[..., 0] + 0.587 * tgt_rgb[..., 1] + 0.114 * tgt_rgb[..., 2]
    high_freq = float(np.mean(np.abs(tgt_luma - _box_blur_2d(tgt_luma, 2))))
    # Healthy surface detail has noticeable but non-noisy high-frequency energy.
    detail_score = min(1.0, high_freq / 4.0) if high_freq <= 32.0 else max(0.0, 1.0 - (high_freq - 32.0) / 48.0)
    src_mean = src_rgb.mean(axis=(0, 1)) / 255.0
    tgt_mean = tgt_rgb.mean(axis=(0, 1)) / 255.0
    color_shift = float(np.linalg.norm(tgt_mean - src_mean) / np.sqrt(3.0))
    chroma_score = max(0.0, 1.0 - max(0.0, color_shift - 0.15) * 1.6)
    score = round(min(1.0, max(0.0, 0.55 * chroma_score + 0.45 * detail_score)), 4)
    return score, f'chroma_score={chroma_score:.3f}, detail_hf={high_freq:.2f}'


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
    lookdev_frozen: bool = False,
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
        evidence_source='rgb_multiscale_structure' + ('+source_mask_weight' if src_mask_arr is not None else ''),
        detail=comp_detail,
    )

    style_val, collapsed, style_detail = _style_score(src_rgb, tgt_rgb)
    style = CheckResult(
        status='verified',
        score=style_val,
        evidence_source='rgb_exposure_color',
        detail=style_detail,
    )
    mat_val, mat_detail = _material_cue_score(src_rgb, tgt_rgb)
    material_check = CheckResult(
        status='verified',
        score=mat_val,
        evidence_source='rgb_material_surface_cues',
        detail=mat_detail,
    )
    lighting_check = CheckResult(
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
        material_consistency=material_check,
        lighting_consistency=lighting_check,
    )
    decision = decide_admission(
        report,
        semantic_hallucination=bool(sem_input and sem_input.structural_hallucination),
        lookdev_frozen=lookdev_frozen,
    )
    return report, decision


def decide_admission(
    report: ReferenceValidationReport,
    *,
    semantic_hallucination: bool = False,
    lookdev_frozen: bool = False,
) -> AdmissionDecision:
    """Map verified and unverified checks to one of the 5 admission tiers without over-claiming geometry."""
    reasons: list[str] = []
    codes: list[str] = []
    comp = report.composition_consistency.score or 0.0
    style = report.style_consistency.score or 0.0
    key_obj = report.key_object_consistency.score

    # Hard rejection checks
    if report.target_collapsed:
        codes.append('collapsed')
        reasons.append('Target image collapsed or nearly blank.')
    if report.aspect_ratio_delta > 0.15:
        codes.append('aspect_ratio')
        reasons.append(f'Aspect ratio drifted by {report.aspect_ratio_delta:.2f} (> 0.15).')
    if semantic_hallucination:
        codes.append('hallucination')
        reasons.append('Semantic reviewer flagged structural hallucination.')
    if key_obj is not None and key_obj < 0.50:
        codes.append('identity')
        reasons.append(f'Key object consistency failed ({key_obj:.2f} < 0.50).')
    if comp < 0.20:
        codes.append('composition')
        reasons.append(f'Composition consistency severely drifted ({comp:.2f} < 0.20).')
    if style < 0.40:
        codes.append('exposure')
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
            rejection_codes=codes,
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

    mat_score = (
        report.material_consistency.score
        if (report.material_consistency is not None and report.material_consistency.status == 'verified')
        else style
    )
    if comp >= 0.32 and style >= 0.45:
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

    if lookdev_frozen and style >= 0.45 and (mat_score is None or mat_score >= 0.45):
        return AdmissionDecision(
            tier='Material Only',
            admitted=True,
            geometry_authorized=False,
            whitebox_has_priority=True,
            fallback_mode='none',
            allowed_uses=['material', 'texture_cues', 'color_palette'],
            forbidden_uses=['geometry', 'silhouette', 'layout', 'lighting', 'changing_object_count'],
            reasons=[
                f'Composition drift ({comp:.2f}) with S4 Lookdev frozen; routed to Material Only '
                f'(material_cues={mat_score:.2f}) to avoid Lighting Only deadlock.'
            ],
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
