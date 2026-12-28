"""Tests for direct LLM video/image camera direction, BVH repair loop, visual self-review & HD mask-free capture."""

from pathlib import Path

from PIL import Image

from coworld.backends import make_backend
from coworld.scene_records import Acceptance, Region, ScenePlan
from coworld.v5.media_camera import (
    StillCameraReview,
    StillCameraSpec,
    VideoTrajectoryReview,
    VideoTrajectorySpec,
    build_positive_render_prompt,
    compile_video_trajectory,
    plan_and_render_image_camera,
    plan_and_verify_video_trajectory,
)
from coworld.v5.pipeline import _render_and_encode_structure_video
from coworld.workspace import read
from coworld.world.ir import ParametricStyle, Prototype, RecursiveNode, WorldIR

SOLID_BLOCK_SRC = """
import bpy

def build(instance_spec, collection, root_origin):
    anchor = bpy.data.objects.new(instance_spec['id'], None)
    anchor.parent = root_origin
    anchor.location = tuple(instance_spec['base'])
    collection.objects.link(anchor)
    w, h, d = instance_spec['size']
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    obj = bpy.context.active_object
    obj.name = instance_spec['id'] + '_mesh'
    obj.parent = anchor
    obj.location = (0.0, h * 0.5, 0.0)
    obj.scale = (w, h, d)
    obj['coworld_id'] = instance_spec['id']
    mat = bpy.data.materials.new(instance_spec['id'] + '_mat')
    mat.use_nodes = True
    mat.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.55, 0.42, 0.32, 1.0)
    obj.data.materials.append(mat)
    for col in list(obj.users_collection):
        col.objects.unlink(obj)
    collection.objects.link(obj)
    return anchor
"""


def _scene_plan_and_ir() -> tuple[ScenePlan, WorldIR]:
    plan = ScenePlan(
        intent_sha256='0' * 64,
        regions=[
            Region(
                id='corridor',
                zone='outdoor',
                center=[0.0, 0.0, 0.0],
                extents=[24.0, 12.0, 24.0],
                editable_paths=[],
                neighbors=[],
                shared_resources=[],
            )
        ],
        spatial_relations=[],
        capabilities=['cycles_render'],
        edit_granularity='prototype',
        assumptions=[],
        acceptance=[
            Acceptance(
                id='acc_1',
                text='Carrier glides along corridor past stone facade',
                intent_ids=['i1'],
                method='native_reopen',
                hard=True,
                phase='both',
            )
        ],
    )
    ir = WorldIR(
        style='warm daylight plaza',
        interior=False,
        prototypes=[
            Prototype(
                id='facade_block',
                category='building',
                authoring_mode='hero_code',
                brief='Stone building block along the corridor',
                priority=90,
                checks=['grounded'],
            ),
            Prototype(
                id='moving_carrier',
                category='vessel',
                authoring_mode='motion_code',
                brief='Low open carrier moving smoothly along +Z',
                priority=85,
                checks=['moves'],
            ),
        ],
        nodes=[
            RecursiveNode(
                id='east_facade',
                parent='corridor',
                region='corridor',
                depth=1,
                layer='core',
                accessible=True,
                authoring_mode='hero_code',
                prototype_id='facade_block',
                base=[6.0, 0.0, 0.0],
                size=[4.0, 4.0, 8.0],
                support_y=0.0,
                brief='East facade structure',
                checks=['grounded'],
            ),
            RecursiveNode(
                id='carrier_01',
                parent='corridor',
                region='corridor',
                depth=1,
                layer='core',
                accessible=True,
                authoring_mode='motion_code',
                prototype_id='moving_carrier',
                base=[0.0, 0.0, -4.0],
                size=[1.4, 0.6, 2.8],
                support_y=0.0,
                brief='Moving carrier',
                checks=['moves'],
            ),
        ],
        motion_graph=[
            {
                'node_id': 'carrier_01',
                'points': [[0.0, 0.0, -4.0], [0.0, 0.0, 4.0]],
                'frames': [1, 49],
            }
        ],
    )
    return plan, ir


def _build_ws(tmp_path: Path):
    plan, ir = _scene_plan_and_ir()
    backend = make_backend('blender', {'samples': 2})
    ws = tmp_path / 'ws'
    backend.assemble(
        ir,
        plan,
        ws,
        custom_sources={'facade_block': SOLID_BLOCK_SRC, 'moving_carrier': SOLID_BLOCK_SRC},
    )
    return backend, ws, plan, ir


def test_attach_node_tracks_motion_and_right_handed_yaw():
    _, ir = _scene_plan_and_ir()
    spec = VideoTrajectorySpec(
        mode='attach_node',
        rationale='Ride aboard carrier_01 looking ahead and gently sweeping toward the east facade.',
        attach_node_id='carrier_01',
        offset_forward_m=0.2,
        offset_up_m=1.4,
        offset_right_m=0.0,
        look_mode='forward_sweep',
        yaw_start_deg=-15.0,
        yaw_end_deg=15.0,
        pitch_deg=-5.0,
        look_distance_m=10.0,
        ease='linear',
    )
    cams, subframes = compile_video_trajectory(ir, spec, num_frames=16)
    assert len(cams) == 16
    assert cams[0].position == [0.0, 1.4, -3.8]
    # Frame 16 of [1..49] moves carrier by 15/48 of 8.0m = 2.5m -> -4.0 + 2.5 + 0.2 = -1.3.
    assert cams[-1].position == [0.0, 1.4, -1.3]
    # Carrier moves +Z, so +15 deg right yaw points toward -X in right-handed +Y-up coordinates.
    assert cams[0].target[0] > 0.0
    assert cams[-1].target[0] < 0.0
    assert len(subframes) == 0  # 16 < 49 -> exact 1:1 frames without subframes

    # When num_frames > max_motion_frame (49), continuous subframes map motion across all frames!
    cams_long, subframes_long = compile_video_trajectory(ir, spec, num_frames=158)
    assert len(cams_long) == 158
    assert cams_long[0].position == [0.0, 1.4, -3.8]
    assert cams_long[-1].position == [0.0, 1.4, 4.2]
    assert len(subframes_long) > 100


def test_video_llm_bvh_repair_3frame_review_and_hd_mask_free_encode(tmp_path: Path):
    backend, ws, plan, ir = _build_ws(tmp_path)
    plan_calls = []
    review_calls = []

    def fake_plan_video(ctx, imgs):
        plan_calls.append(ctx)
        if len(plan_calls) == 1:
            # First attempt intentionally clips inside east_facade ([4..8, 0..4, -4..4]).
            return VideoTrajectorySpec(
                mode='world',
                rationale='Bad initial path through solid wall',
                position_keyframes=[[6.0, 1.6, -2.0], [6.0, 1.6, 2.0]],
                target_keyframes=[[0.0, 1.6, 0.0], [0.0, 1.6, 2.0]],
            )
        # Second attempt fixes collision with an embodied ride-along on carrier_01.
        return VideoTrajectorySpec(
            mode='attach_node',
            rationale='Embodied carrier ride looking toward the east facade.',
            attach_node_id='carrier_01',
            offset_forward_m=0.0,
            offset_up_m=1.6,
            offset_right_m=0.0,
            look_mode='forward_sweep',
            yaw_start_deg=-25.0,
            yaw_end_deg=-10.0,
            pitch_deg=-3.0,
            look_distance_m=10.0,
        )

    def fake_review_video(ctx, preview_imgs):
        review_calls.append((ctx, list(preview_imgs)))
        assert len(preview_imgs) == 3
        for p in preview_imgs:
            assert Path(p).is_file()
            with Image.open(p) as im:
                assert im.size == (336, 192)
        return VideoTrajectoryReview(
            approved=False,
            critique='Lift camera slightly by 0.2m for cleaner horizon perspective.',
            revised_spec=VideoTrajectorySpec(
                mode='attach_node',
                rationale='Slightly elevated carrier ride looking toward east facade.',
                render_prompt=(
                    'Smooth first-person ride along the stone corridor in warm low apricot sunlight, '
                    'revealing weathered limestone ashlar blocks, recessed mortar joints, and soft grounded shadows.'
                ),
                attach_node_id='carrier_01',
                offset_forward_m=0.0,
                offset_up_m=1.8,
                offset_right_m=0.0,
                look_mode='forward_sweep',
                yaw_start_deg=-22.0,
                yaw_end_deg=-8.0,
                pitch_deg=-4.0,
                look_distance_m=10.0,
            ),
        )

    out_dir = tmp_path / 'video_out'
    mp4_path, frame_paths, vid_meta = _render_and_encode_structure_video(
        backend=backend,
        ws=ws,
        ir=ir,
        out_dir=out_dir,
        purpose='WM1',
        prompt_text='warm daylight plaza with moving carrier',
        plan=plan,
        plan_fn=fake_plan_video,
        review_fn=fake_review_video,
        num_frames=4,
        fps=8,
        width=672,
        height=384,
        samples=4,
        denoise=True,
        crf=16,
    )

    assert len(plan_calls) == 2
    assert any('east_facade' in err for err in plan_calls[1]['bvh_verification_errors'])
    assert len(review_calls) == 1
    assert mp4_path.is_file()
    assert len(frame_paths) == 4
    assert vid_meta['width'] == 672
    assert vid_meta['height'] == 384
    assert vid_meta['nb_frames'] == 4
    assert vid_meta['denoise'] is True
    assert vid_meta['skip_masks'] is True
    assert vid_meta['crf'] == 16
    assert vid_meta['trajectory_source'] == 'llm_revised'
    assert vid_meta['trajectory_mode'] == 'attach_node'
    assert 'weathered limestone ashlar blocks' in (vid_meta.get('render_prompt') or '')
    assert 'Defects:' not in (vid_meta.get('render_prompt') or '')
    # Verify skip_masks truly skipped writing any mask PNGs!
    assert list((out_dir / 'structure-frames').rglob('*_mask.png')) == []


def test_positive_fallback_render_prompt_uses_lookdev_without_jargon():
    _, ir = _scene_plan_and_ir()
    ir_with_ld = ir.model_copy(
        update={
            'environment': {
                'lookdev': {
                    'lighting_intent': 'Low apricot sun grazes the carved limestone facades while cool skylight lifts shadows.'
                }
            }
        }
    )
    p = build_positive_render_prompt(
        ir_with_ld,
        purpose='WM2',
        target_node_id='east_facade',
        modality='video',
    )
    assert 'Low apricot sun grazes' in p
    assert 'Stone building block' in p
    for banned in ('Style: None', 'Defects:', 'region_score_below_target', 'polish:'):
        assert banned not in p


def test_parallel_multibatch_structure_video_render(tmp_path: Path):
    """Exercise concurrent ThreadPoolExecutor structure-frame batch rendering (num_frames=18 -> 2 batches)."""
    backend, ws, plan, ir = _build_ws(tmp_path)
    out_dir = tmp_path / 'parallel_vid'
    mp4_path, frame_paths, vid_meta = _render_and_encode_structure_video(
        backend=backend,
        ws=ws,
        ir=ir,
        out_dir=out_dir,
        purpose='WM1',
        prompt_text='warm daylight plaza',
        plan=plan,
        num_frames=18,
        fps=8,
        width=256,
        height=144,
        samples=2,
        denoise=True,
        crf=16,
    )
    assert mp4_path.is_file()
    assert len(frame_paths) == 18
    assert vid_meta['nb_frames'] == 18
    assert (out_dir / 'structure-frames/batch-000').is_dir()
    assert (out_dir / 'structure-frames/batch-016').is_dir()
    assert list((out_dir / 'structure-frames').rglob('*_mask.png')) == []


def test_image_llm_bvh_repair_1frame_review_hd_and_e3_lock(tmp_path: Path):
    backend, ws, plan, ir = _build_ws(tmp_path)
    img_calls = []
    rev_calls = []

    def fake_plan_image(ctx, imgs):
        img_calls.append(ctx)
        if len(img_calls) == 1:
            return StillCameraSpec(
                mode='world',
                rationale='Bad initial still inside solid block',
                position=[6.0, 1.6, 0.0],
                target=[0.0, 1.5, 0.0],
            )
        return StillCameraSpec(
            mode='world',
            rationale='Embodied eye-level establishing shot of corridor and east facade',
            position=[-2.0, 1.65, -7.0],
            target=[5.0, 2.0, 0.0],
            fov=50.0,
            frame=1,
        )

    def fake_review_image(ctx, preview_imgs):
        rev_calls.append((ctx, list(preview_imgs)))
        assert len(preview_imgs) == 1
        assert Path(preview_imgs[0]).is_file()
        return StillCameraReview(approved=True, critique='Clean eye-level framing with unobstructed foreground.')

    img_dir = tmp_path / 'img_out'
    rgb_p, mask_p, img_rcpt = plan_and_render_image_camera(
        backend=backend,
        ws=ws,
        ir=ir,
        out_dir=img_dir,
        purpose='WM1',
        prompt_text='warm daylight plaza with stone facade',
        plan=plan,
        width=896,
        height=512,
        samples=4,
        denoise=True,
        plan_fn=fake_plan_image,
        review_fn=fake_review_image,
    )

    assert len(img_calls) == 2
    assert any('east_facade' in err for err in img_calls[1]['bvh_verification_errors'])
    assert len(rev_calls) == 1
    assert rgb_p is not None and mask_p is not None
    with Image.open(rgb_p) as im_rgb, Image.open(mask_p) as im_mask:
        assert im_rgb.size == (896, 512)
        assert im_mask.size == (896, 512)
    saved = read(img_dir / 'image-camera-plan.json')
    assert saved['source'] == 'llm'
    locked_cam = saved['camera']

    # E3 locked_start_camera check: drifting start position is rejected by BVH check and repaired by LLM.
    e3_calls = []

    def fake_e3_video(ctx, imgs):
        e3_calls.append(ctx)
        assert ctx['locked_start_camera']['position'] == locked_cam['position']
        if len(e3_calls) == 1:
            return VideoTrajectorySpec(
                mode='world',
                rationale='Drifted start',
                position_keyframes=[[-4.0, 1.65, -7.0], [-4.0, 1.65, -1.0]],
                target_keyframes=[[5.0, 2.0, 0.0], [5.0, 2.0, 1.0]],
            )
        return VideoTrajectorySpec(
            mode='world',
            rationale='Starts at exact Qwen anchor pose and dollies forward smoothly',
            position_keyframes=[locked_cam['position'], [-1.8, 1.65, -2.5]],
            target_keyframes=[locked_cam['target'], [5.0, 2.0, 1.5]],
            fov=locked_cam['fov'],
        )

    cams, _, v_rcpt = plan_and_verify_video_trajectory(
        backend=backend,
        ws=ws,
        ir=ir,
        out_dir=tmp_path / 'e3_vid',
        purpose='WM1',
        locked_start_camera=locked_cam,
        plan=plan,
        num_frames=4,
        fps=8,
        plan_fn=fake_e3_video,
        review_fn=None,
    )
    assert len(e3_calls) == 2
    assert any('locked_start_camera' in err for err in e3_calls[1]['bvh_verification_errors'])
    assert v_rcpt['source'] == 'llm'
    assert cams[0].position == locked_cam['position']


def test_verify_trajectory_bvh_exempts_self_only_closeup_near_occlusion(tmp_path):
    """WM2 close-up still/video targeting a small hero must not fail when the only
    near-field occluder is the target node itself with >= 0.35 surface visibility."""
    from types import SimpleNamespace
    from coworld.backends.base import CameraSpec
    from coworld.v5.media_camera import verify_trajectory_bvh

    _, ir = _scene_plan_and_ir()
    cam = [CameraSpec(name='hero_still', frame=1, position=[0.0, 0.8, 1.0], target=[0.0, 0.4, 0.0], fov=45.0)]

    def _run(precheck_row):
        backend = SimpleNamespace(precheck_cameras=lambda *a, **kw: {'results': [precheck_row]})
        return verify_trajectory_bvh(
            backend=backend,
            ws=tmp_path,
            ir=ir,
            cams=cam,
            subframes={},
            out_dir=tmp_path / 'bvh',
            target_node_id='skiff_0',
        )

    # Target as primary near hit (even with ground/adjacent context in near_occluders) passes.
    ok = _run({
        'status': 'uncertain',
        'foreground_occlusion_warning': True,
        'near_occlusion_ratio': 0.8,
        'near_occluders': ['skiff_0', 'west_bank'],
        'visible_ratio': 0.65,
        'reasons': ['foreground_near_occlusion:skiff_0(0.80)'],
    })
    assert ok['passed'], ok['errors']

    # Foreign primary occluder is still rejected.
    bad_foreign = _run({
        'status': 'uncertain',
        'foreground_occlusion_warning': True,
        'near_occlusion_ratio': 0.8,
        'near_occluders': ['east_facade', 'skiff_0'],
        'visible_ratio': 0.65,
        'reasons': ['foreground_near_occlusion:east_facade(0.80)'],
    })
    assert not bad_foreign['passed']

    # Self-only with very low visibility (< 0.35) is still rejected.
    bad_vis = _run({
        'status': 'uncertain',
        'foreground_occlusion_warning': True,
        'near_occlusion_ratio': 0.9,
        'near_occluders': ['skiff_0'],
        'visible_ratio': 0.2,
        'reasons': ['foreground_near_occlusion:skiff_0(0.90)'],
    })
    assert not bad_vis['passed']

