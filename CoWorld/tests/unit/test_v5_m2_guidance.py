"""Unit tests for CoWorld V5 M2: persistent Qwen daemon, honest ReferenceValidator, VisualGuide and WorldModelGuide."""
import numpy as np
from PIL import Image, ImageDraw
import pytest
from pydantic import ValidationError

from coworld.guidance import (
    AdmissionDecision,
    CheckResult,
    NullWorldModelGuide,
    QwenDaemonClient,
    SemanticReviewInput,
    build_four_slot_prompt,
    check_cross_view_consistency,
    run_visual_guidance,
    validate_reference,
)
from coworld.workspace import read
from coworld.world.ir import TerrainProfile
from coworld.world.style import StyleBible


def _draw_scene_render(path, *, shift_x: int = 0, tint=(0, 0, 0), size=(256, 192)):
    """Create a deterministic synthetic architectural render with crisp geometric edges."""
    img = Image.new('RGB', size, (135 + tint[0], 175 + tint[1], 215 + tint[2]))
    draw = ImageDraw.Draw(img)
    w, h = size
    # Ground plane
    draw.rectangle([0, int(h * 0.58), w, h], fill=(95 + tint[0], 98 + tint[1], 102 + tint[2]))
    # Left & right building silhouettes + windows
    draw.rectangle([16 + shift_x, 36, 92 + shift_x, int(h * 0.62)], fill=(160 + tint[0], 92 + tint[1], 74 + tint[2]), outline=(40, 30, 28), width=2)
    draw.rectangle([156 + shift_x, 42, 238 + shift_x, int(h * 0.62)], fill=(182 + tint[0], 158 + tint[1], 122 + tint[2]), outline=(45, 40, 34), width=2)
    for wx in (28, 52, 72):
        draw.rectangle([wx + shift_x, 54, wx + 12 + shift_x, 76], fill=(42, 52, 68))
    # Central span / focal volume
    draw.rectangle([88 + shift_x, int(h * 0.48), 164 + shift_x, int(h * 0.58)], fill=(195, 185, 165), outline=(60, 56, 50), width=2)
    img.save(path)
    return path


def _draw_mask(path, *, box=(88, 92, 164, 120), size=(256, 192)):
    img = Image.new('L', size, 0)
    draw = ImageDraw.Draw(img)
    draw.rectangle(box, fill=255)
    img.save(path)
    return path


def _draw_depth(path, *, invert=False, size=(256, 192)):
    arr = np.tile(np.linspace(40, 220, size[1], dtype=np.uint8)[:, None], (1, size[0]))
    if invert:
        arr = 255 - arr
    Image.fromarray(arr, mode='L').save(path)
    return path


def _style_v0():
    return StyleBible(
        architecture_language='historic masonry and timber framing',
        geometry_vocabulary=['pitched roofs', 'deep window reveals', 'stone plinths'],
        material_palette=['red brick', 'lime plaster', 'cut limestone'],
        color_palette=['#a05c4a', '#c8b496', '#4a5c68'],
        lighting='warm late-afternoon directional sun with cool sky fill',
        weather='clear sky',
        detail_density='high',
        age_and_weathering='light mortar weathering and subtle damp plinths',
        vegetation='trimmed deciduous trees and window planters',
        forbidden_features=['neon signs', 'sci-fi glass towers'],
    )


def test_qwen_daemon_persistent_reuse_and_crash_recovery(tmp_path):
    src = _draw_scene_render(tmp_path / 'src.png')
    log_file = tmp_path / 'daemon.stderr.log'
    with QwenDaemonClient(mock=True, steps=4, log_path=log_file) as daemon:
        pid1 = daemon._proc.pid
        assert daemon.ready_info['class_name'] == 'MockQwenImageEditPipeline'
        for idx in range(3):
            out = tmp_path / f'out_{idx}.png'
            res = daemon.edit(image=src, prompt=f'refine pass {idx}', out=out, seed=idx)
            assert res['status'] == 'ok' and out.is_file()
            assert res['llm_tokens'] == 0 and res['geometry_eligible'] is False
        assert daemon._proc.pid == pid1
        assert daemon.telemetry['requests'] == 3 and daemon.telemetry['restarts'] == 0

        # Simulate worker crash mid-run -> client restarts cleanly once and succeeds.
        daemon._proc.kill()
        daemon._proc.wait(timeout=5)
        out4 = tmp_path / 'out_recovered.png'
        res4 = daemon.edit(image=src, prompt='after crash', out=out4, seed=9)
        assert res4['status'] == 'ok' and out4.is_file()
        assert daemon._proc.pid != pid1
        assert daemon.telemetry['restarts'] == 1 and daemon.telemetry['requests'] == 4


def test_reference_validator_never_fabricates_geometry_and_covers_tiers(tmp_path):
    # Contract checks: unverified cannot carry a score; non-Geometry+Appearance cannot authorize geometry.
    with pytest.raises(ValidationError):
        CheckResult(status='unverified', score=0.5, evidence_source='unavailable')
    with pytest.raises(ValidationError):
        AdmissionDecision(tier='Appearance Only', admitted=True, geometry_authorized=True, whitebox_has_priority=True)
    with pytest.raises(ValidationError):
        AdmissionDecision(tier='Rejected', admitted=True, geometry_authorized=False, whitebox_has_priority=True)

    src = _draw_scene_render(tmp_path / 'src.png')
    tgt_good = _draw_scene_render(tmp_path / 'tgt_good.png', tint=(8, 4, -4))

    # 1. RGB-only output: silhouette/depth MUST stay unverified; highest tier is Appearance Only!
    rep_rgb, adm_rgb = validate_reference(src, tgt_good)
    assert rep_rgb.composition_consistency.status == 'verified'
    assert rep_rgb.composition_consistency.score >= 0.80
    assert rep_rgb.silhouette_consistency.status == 'unverified' and rep_rgb.silhouette_consistency.score is None
    assert rep_rgb.depth_order_consistency.status == 'unverified' and rep_rgb.depth_order_consistency.score is None
    assert rep_rgb.key_object_consistency.status == 'unverified' and rep_rgb.key_object_consistency.score is None
    assert adm_rgb.tier == 'Appearance Only'
    assert adm_rgb.admitted is True and adm_rgb.geometry_authorized is False and adm_rgb.whitebox_has_priority is True

    # 2. Genuine dual mask + dual depth -> eligible for Geometry + Appearance (whitebox still has priority!).
    src_mask = _draw_mask(tmp_path / 'src_mask.png')
    tgt_mask = _draw_mask(tmp_path / 'tgt_mask.png')
    src_depth = _draw_depth(tmp_path / 'src_depth.png')
    tgt_depth = _draw_depth(tmp_path / 'tgt_depth.png')
    rep_geo, adm_geo = validate_reference(
        src, tgt_good,
        source_mask_path=src_mask, target_mask_path=tgt_mask,
        source_depth_path=src_depth, target_depth_path=tgt_depth,
    )
    assert rep_geo.silhouette_consistency.status == 'verified' and rep_geo.silhouette_consistency.score == 1.0
    assert rep_geo.depth_order_consistency.status == 'verified' and rep_geo.depth_order_consistency.score >= 0.99
    assert adm_geo.tier == 'Geometry + Appearance' and adm_geo.geometry_authorized is True and adm_geo.whitebox_has_priority is True

    # 3. Drifted composition -> downgraded to Material Only / Lighting Only / Rejected (never Appearance Only).
    tgt_shifted = _draw_scene_render(tmp_path / 'tgt_shifted.png', shift_x=18)
    _, adm_shift = validate_reference(src, tgt_shifted)
    assert adm_shift.tier in ('Material Only', 'Lighting Only', 'Rejected')
    assert adm_shift.geometry_authorized is False

    # 4. Collapsed blank image -> Rejected with code_only fallback.
    blank = tmp_path / 'blank.png'
    Image.new('RGB', (256, 192), (128, 128, 128)).save(blank)
    rep_blank, adm_blank = validate_reference(src, blank)
    assert rep_blank.target_collapsed is True
    assert adm_blank.tier == 'Rejected' and adm_blank.admitted is False and adm_blank.fallback_mode == 'code_only'

    # 5. Semantic reviewer catches structural hallucination (e.g. wrong arch count) -> Rejected!
    _, adm_hal = validate_reference(
        src, tgt_good,
        semantic_review=SemanticReviewInput(
            key_object_score=0.35,
            structural_hallucination=True,
            notes=['Single-arch bridge was altered into two arches.'],
        ),
    )
    assert adm_hal.tier == 'Rejected' and adm_hal.fallback_mode == 'code_only'


def test_visual_guide_end_to_end_archive_and_cross_view(tmp_path):
    src = _draw_scene_render(tmp_path / 'coarse_main.png')
    src_mask = _draw_mask(tmp_path / 'coarse_mask.png')
    v0 = _style_v0()

    with QwenDaemonClient(mock=True, steps=4) as daemon:
        # Stage 3 Global Style Anchor (with source mask, no depth -> depth stays null/absent, never faked).
        anchor_res = run_visual_guidance(
            daemon,
            dest_dir=tmp_path / 'reference/global-anchor',
            scope='global_anchor',
            target_id='scene_main',
            source_image=src,
            source_mask=src_mask,
            style_bible=v0,
            visible_context='Two-sided courtyard street with focal central span and flanking masonry facades.',
            refinement_focus='Unify warm sunset illumination, weathered masonry grain, and natural surface depth.',
            seed=7,
        )
        assert anchor_res.admitted is True
        assert anchor_res.tier == 'Appearance Only'
        bdir = tmp_path / 'reference/global-anchor'
        assert (bdir / 'source.png').is_file()
        assert (bdir / 'target.png').is_file()
        assert (bdir / 'instance_mask.png').is_file()
        assert not (bdir / 'depth.png').exists()  # Never fabricated!
        val = read(bdir / 'validation.json')
        assert val['evidence_files']['depth'] is None
        assert val['evidence_sha256']['source'] and val['evidence_sha256']['target']
        adm = read(bdir / 'admission.json')
        assert adm['whitebox_has_priority'] is True and adm['tier'] == 'Appearance Only'
        prompt_doc = read(bdir / 'prompt.json')
        assert 'Avoid: neon signs' in prompt_doc['slot2_style_anchor']

        # Lock StyleBible V1 from admitted anchor and run a Stage 4 Hero call.
        v1 = v0.promote_to_v1(str(bdir / 'target.png'))
        hero_res = run_visual_guidance(
            daemon,
            dest_dir=tmp_path / 'reference/hero-span',
            scope='hero_prototype',
            target_id='central_span',
            source_image=src,
            style_bible=v1,
            visible_context='Central span framed between left and right masonry terraces.',
            refinement_focus='Refine stone voussoirs, parapet capstones, and subtle damp moss near base.',
            seed=11,
        )
        assert hero_res.admitted is True and 'V1, locked' in hero_res.prompt.slot2_style_anchor

        # Cross-view consistency: similar exposure/palette passes, extreme tint shift fails.
        ok_cv = check_cross_view_consistency(bdir / 'target.png', tmp_path / 'reference/hero-span/target.png')
        assert ok_cv['consistent'] is True and ok_cv['consistency_score'] >= 0.90
        wild = _draw_scene_render(tmp_path / 'wild.png', tint=(-110, -110, -110))
        bad_cv = check_cross_view_consistency(bdir / 'target.png', wild)
        assert bad_cv['consistent'] is False


def test_null_world_model_guide_honestly_disabled(tmp_path):
    wm = NullWorldModelGuide()
    dummy = tmp_path / 'a.png'
    r1 = wm.explore_views(dummy, [[0, 2, 5, 0, 0, 0]], _style_v0(), tmp_path)
    r2 = wm.generate_motion_prior(dummy, 'gentle motion', 4.0, 12, tmp_path)
    r3 = wm.estimate_terrain_depth([dummy], TerrainProfile(), tmp_path)
    r4 = wm.diagnose_physics([dummy], [], tmp_path)
    assert [r.status for r in (r1, r2, r3, r4)] == ['disabled'] * 4
    assert all(r.frames == [] and r.terrain_suggestion is None for r in (r1, r2, r3, r4))
